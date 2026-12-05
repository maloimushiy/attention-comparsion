"""Issue #9: bounded KV cache during decoding of a trained softmax decoder (Pythia, RoPE).

Policies with the same cache of C tokens, the current token included:
- full: every previous token (unbounded cache), the quality reference;
- window: the last C tokens;
- sink: the first S tokens plus the last C - S (StreamingLLM). Positions are cache slots:
  keys are stored before rotation and re-rotated by their slot at every step, so the query sits
  at slot min(t, C - 1). For the recent tokens this equals the true distance, for the sinks the
  distance becomes C - 1 - i instead of t - i;
- sink_absolute: the same tokens with their original positions (ablation).

For the window the two position schemes coincide because RoPE depends only on the distance.
"""
import hashlib
import json
import math
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

MODEL = "EleutherAI/pythia-410m"
POLICIES = ("full", "window", "sink", "sink_absolute")
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg"


class NeoX:
    """GPT-NeoX forward over Hugging Face weights with a replaceable attention step."""

    def __init__(self, hf, cache=256, sinks=4):
        c = hf.config
        self.hf, self.cache, self.sinks = hf, cache, sinks
        self.layers = hf.gpt_neox.layers
        self.h = c.num_attention_heads
        self.d = c.hidden_size // self.h
        # transformers 5 keeps RoPE settings in rope_parameters, 4.x in flat attributes.
        rope = getattr(c, "rope_parameters", None) or {}
        pct = rope.get("partial_rotary_factor") or getattr(c, "partial_rotary_factor", None) or c.rotary_pct
        base = rope.get("rope_theta") or getattr(c, "rope_theta", None) or c.rotary_emb_base
        self.rot = int(self.d * pct)
        dev = hf.device
        self.inv = 1.0 / (base ** (torch.arange(0, self.rot, 2, device=dev).float() / self.rot))
        if not c.use_parallel_residual:
            raise ValueError("Only the parallel-residual Pythia layout is implemented")

    def rope(self, x, pos):
        """Rotate the first `rot` channels; pos is [t] or [n] matching x[..., t, :]."""
        ang = pos.float()[:, None] * self.inv
        cos, sin = (torch.cat((f, f), -1).to(x.dtype) for f in (ang.cos(), ang.sin()))
        r = self.rot
        xr, xp = x[..., :r], x[..., r:]
        half = torch.cat((-xr[..., r // 2:], xr[..., :r // 2]), -1)
        return torch.cat((xr * cos + half * sin, xp), -1)

    def qkv(self, layer, u):
        b, t, _ = u.shape
        z = layer.attention.query_key_value(u).view(b, t, self.h, 3 * self.d).transpose(1, 2)
        return z.chunk(3, dim=-1)

    def layer(self, layer, x, attend):
        q, k, v = self.qkv(layer, layer.input_layernorm(x))
        y = attend(q, k, v)
        b, h, t, d = y.shape
        y = layer.attention.dense(y.transpose(1, 2).reshape(b, t, h * d))
        return x + y + layer.mlp(layer.post_attention_layernorm(x))

    def head(self, x):
        # embed_out in transformers 4.x, lm_head in 5.x.
        return self.hf.get_output_embeddings()(self.hf.gpt_neox.final_layer_norm(x))

    # ---------- parallel evaluation with an explicit mask ----------

    def masked_attention(self, q, k, v, policy, chunk=512):
        """Each query reads exactly the keys its policy keeps in the cache at that step."""
        T = q.size(2)
        C, S = self.cache, self.sinks
        pos = torch.arange(T, device=q.device)
        # Scores in FP32: an FP16 product q·kᵀ overflows in Pythia before the 1/√d scale.
        q, k = q.float(), k.float()
        qr, kr = self.rope(q, pos), self.rope(k, pos)
        qs = self.rope(q, pos.clamp_max(C - 1)) if policy == "sink" else qr
        out = torch.empty_like(v)
        scale = 1 / math.sqrt(self.d)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            t = pos[s:e, None]
            parts = []
            if policy in ("sink", "sink_absolute"):
                j = pos[None, :S]
                parts.append(((qs[:, :, s:e] @ kr[:, :, :S].transpose(-2, -1)), j <= t, 0, S))
                lo = max(S, s - (C - S) + 1)
                keep = lambda j: (j <= t) & (t - j < C - S)
            elif policy == "window":
                lo = max(0, s - C + 1)
                keep = lambda j: (j <= t) & (t - j < C)
            elif policy == "full":
                lo = 0
                keep = lambda j: j <= t
            else:
                raise ValueError(policy)
            j = pos[None, lo:e]
            parts.append(((qr[:, :, s:e] @ kr[:, :, lo:e].transpose(-2, -1)), keep(j), lo, e))
            scores = torch.cat([sc.float().masked_fill(~m, float("-inf")) for sc, m, _, _ in parts], -1) * scale
            probs = scores.softmax(-1).to(v.dtype)
            y, start = 0, 0
            for _, _, a, b in parts:
                y = y + probs[..., start:start + b - a] @ v[:, :, a:b]
                start += b - a
            out[:, :, s:e] = y
        return out

    @torch.inference_mode()
    def hidden(self, ids, policy, chunk=512):
        x = self.hf.gpt_neox.embed_in(ids)
        for layer in self.layers:
            x = self.layer(layer, x, lambda q, k, v: self.masked_attention(q, k, v, policy, chunk))
        return x

    @torch.inference_mode()
    def nll(self, ids, policy, chunk=512):
        """Negative log-likelihood of token t+1 given the cache at step t, for every t."""
        x = self.hidden(ids, policy)
        out = []
        for s in range(0, ids.size(1) - 1, chunk):
            e = min(ids.size(1) - 1, s + chunk)
            logits = self.head(x[:, s:e]).float()
            out.append(F.cross_entropy(logits[0], ids[0, s + 1:e + 1], reduction="none"))
        return torch.cat(out)

    # ---------- sequential decoding with a ring cache ----------

    def new_cache(self, policy, capacity, dtype):
        size = capacity if policy == "full" else self.cache
        dev = self.hf.device
        shape = (len(self.layers), 1, self.h, size, self.d)
        return dict(policy=policy, k=torch.zeros(shape, dtype=dtype, device=dev),
                    v=torch.zeros(shape, dtype=dtype, device=dev),
                    token=torch.full((size,), -1, dtype=torch.long, device=dev), t=0)

    def slot(self, policy, t):
        C, S = self.cache, self.sinks
        if policy == "full" or t < C:
            return t
        if policy == "window":
            return t % C
        return S + (t - S) % (C - S)

    @torch.inference_mode()
    def step(self, token, cache):
        """Decode one token; returns logits [1, vocab]. Evicts by overwriting the ring slot."""
        policy, t = cache["policy"], cache["t"]
        n = min(t + 1, cache["k"].size(3))
        slot = self.slot(policy, t)
        cache["token"][slot] = t
        x = self.hf.gpt_neox.embed_in(token.view(1, 1))
        here = torch.tensor([t], device=x.device)
        if policy == "sink":
            # Slot positions: sinks keep 0..S-1, a recent token j sits at j - t + n - 1.
            tok = cache["token"][:n]
            where = torch.where(tok < self.sinks, tok, tok - t + n - 1)
            qpos = torch.tensor([n - 1], device=x.device)
        for li, layer in enumerate(self.layers):
            def attend(q, k, v):
                if policy == "sink":
                    cache["k"][li, :, :, slot] = k[:, :, 0]
                    keys = self.rope(cache["k"][li, :, :, :n], where)
                    q = self.rope(q, qpos)
                else:
                    cache["k"][li, :, :, slot] = self.rope(k, here)[:, :, 0]
                    keys = cache["k"][li, :, :, :n]
                    q = self.rope(q, here)
                cache["v"][li, :, :, slot] = v[:, :, 0]
                return F.scaled_dot_product_attention(q, keys, cache["v"][li, :, :, :n])
            x = self.layer(layer, x, attend)
        cache["t"] = t + 1
        return self.head(x)[:, -1]

    @staticmethod
    def cache_bytes(cache):
        return cache["k"].nbytes + cache["v"].nbytes


def pg19_books(tokenizer, count, tokens, log=print):
    """The first `count` PG-19 test books (sorted by file name) with at least `tokens` tokens."""
    listing = json.load(urllib.request.urlopen(
        "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o?prefix=test/&maxResults=1000"))
    names = sorted(item["name"] for item in listing["items"] if item["name"].endswith(".txt"))
    books = []
    for name in names:
        raw = urllib.request.urlopen(f"{BUCKET}/{name}").read()
        ids = tokenizer(raw.decode("utf-8")).input_ids
        if len(ids) >= tokens:
            books.append(dict(name=name, sha256=hashlib.sha256(raw).hexdigest(), book_tokens=len(ids),
                              ids=np.asarray(ids[:tokens], dtype=np.int64)))
            log(f"  {name}: {len(ids)} tokens")
        if len(books) == count:
            break
    return books


def depth_bins(length, start):
    edges = [start]
    while edges[-1] * 2 < length:
        edges.append(edges[-1] * 2)
    return list(zip(edges, edges[1:] + [length - 1]))
