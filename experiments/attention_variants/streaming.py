"""Streaming with a bounded KV cache during decoding of the repository 27M softmax decoder (RoPE).

The protocol model of results/scaling, its BPE and the 16 PG-19 test books of the manifest.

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
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, device, limit_resources, metadata, plt, timed, write_csv, write_json

POLICIES = ("full", "window", "sink", "sink_absolute")


class CachePolicies:
    """The four cache policies over a decoder. A subclass supplies embed, qkv, layer, head, rope,
    device and the attributes layers, h (heads), d (head size), cache and sinks."""

    # ---------- parallel evaluation with an explicit mask ----------

    def masked_attention(self, q, k, v, policy, chunk=128):
        """Each query reads exactly the keys its policy keeps in the cache at that step."""
        T = q.size(2)
        C, S = self.cache, self.sinks
        pos = torch.arange(T, device=q.device)
        # Scores in FP32, values in the model dtype.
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
            for sc, m, _, _ in parts:          # in place: one [chunk, keys] FP32 buffer per part
                sc.masked_fill_(~m, float("-inf"))
            scores = parts[0][0] if len(parts) == 1 else torch.cat([sc for sc, _, _, _ in parts], -1)
            probs = scores.mul_(scale).softmax(-1).to(v.dtype)
            del scores
            y, start = 0, 0
            for _, _, a, b in parts:
                y = y + probs[..., start:start + b - a] @ v[:, :, a:b]
                start += b - a
            out[:, :, s:e] = y
        return out

    @torch.inference_mode()
    def hidden(self, ids, policy, chunk=128):
        x = self.embed(ids)
        for layer in self.layers:
            x = self.layer(layer, x, lambda q, k, v: self.masked_attention(q, k, v, policy, chunk))
        return x

    @torch.inference_mode()
    def nll(self, ids, policy, chunk=128):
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
        dev = self.device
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
        x = self.embed(token.view(1, 1))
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


class Scratch(CachePolicies):
    """The repository scratch GPT (overnight/scratch_lm.py): pre-norm blocks, fused qkv, RoPE on
    adjacent channel pairs over the whole head with base 10000, output tied to the embedding."""

    def __init__(self, gpt, cache=256, sinks=4):
        if gpt.mode != "full":
            raise ValueError("only the full-attention scratch decoder is supported")
        self.gpt, self.cache, self.sinks = gpt, cache, sinks
        self.layers = gpt.blocks
        self.h = gpt.blocks[0].heads
        self.d = gpt.dim
        self.rot = self.d
        self.inv = 10000 ** (-torch.arange(0, self.d, 2, device=self.device).float() / self.d)

    def rope(self, x, pos):
        """scratch_lm.rotary: rotate pairs (2i, 2i + 1) by pos · θ_i."""
        ang = pos.float()[:, None] * self.inv
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)

    def qkv(self, layer, u):
        b, t, _ = u.shape
        return layer.qkv(u).reshape(b, t, 3, self.h, self.d).permute(2, 0, 3, 1, 4)

    def layer(self, layer, x, attend):
        q, k, v = self.qkv(layer, layer.ln1(x))
        y = attend(q, k, v)
        b, h, t, d = y.shape
        x = x + layer.out(y.transpose(1, 2).reshape(b, t, h * d))
        return x + layer.mlp(layer.ln2(x))

    def head(self, x):
        return F.linear(self.gpt.norm(x), self.gpt.embed.weight)

    def embed(self, ids):
        return self.gpt.embed(ids)

    @property
    def device(self):
        return self.gpt.embed.weight.device


def depth_bins(length, start):
    edges = [start]
    while edges[-1] * 2 < length:
        edges.append(edges[-1] * 2)
    return list(zip(edges, edges[1:] + [length - 1]))


# ---------------------------------------------------------------- experiment

PG19 = ROOT / "runs/overnight-scratch/pg19"                     # built by overnight/scratch_pg19.py
PG19_MANIFEST = ROOT / "results/overnight/scratch/pg19_manifest.json"
CHECKPOINT = ROOT / "runs/overnight-scaling/full-base-s723/step-006400.pt"


def manifest_books(tokens):
    """The 16 PG-19 test books of the repository manifest, first `tokens` ids of each, our BPE."""
    manifest = json.loads(PG19_MANIFEST.read_text(encoding="utf-8"))["splits"]["test"]
    ids = np.memmap(PG19 / "test.bin", dtype="<u2", mode="r")
    offsets = np.load(PG19 / "test.offsets.npy")
    if hashlib.sha256(ids.tobytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("runs/overnight-scratch/pg19/test.bin does not match the repository manifest")
    books = []
    for meta, start, end in zip(manifest["books"], offsets[:-1], offsets[1:]):
        if end - start < tokens:
            raise ValueError(f"{meta['name']} has {end - start} tokens, fewer than {tokens}")
        books.append(dict(name=meta["name"], sha256=meta["sha256"], book_tokens=int(end - start),
                          ids=np.asarray(ids[start:start + tokens], dtype=np.int64)))
    return books


def sequential_check(model, ids, cache):
    """Ring cache step by step against the explicit mask, every policy (call in FP32)."""
    out = {}
    for policy in POLICIES:
        with torch.inference_mode():
            parallel = model.head(model.hidden(ids, policy)).float()[0]
            c = model.new_cache(policy, ids.size(1), torch.float32)
            seq = torch.stack([model.step(ids[0, t], c)[0].float() for t in range(ids.size(1))])
        out[policy] = dict(steps=ids.size(1), logits_max_abs=float((seq - parallel).abs().max()),
                           after_eviction_max_abs=float((seq[cache:] - parallel[cache:]).abs().max()))
    return out


def evaluate_policies(model, corpus, out, cache, tokens, log=print):
    """NLL of every next token from step `cache` on, per book, policy and depth bin, plus the summary."""
    bins = depth_bins(tokens, cache)
    rows = []
    for book in corpus:
        ids = torch.as_tensor(book["ids"], device=model.device)[None]
        for policy in POLICIES:
            nll = model.nll(ids, policy).double().cpu().numpy()
            for lo, hi in bins:
                part = nll[lo:hi]
                rows.append(dict(book=book["name"], policy=policy, depth_from=lo, depth_to=hi,
                                 tokens=len(part), nll_sum=float(part.sum()), nll_mean=float(part.mean())))
        means = {p: np.mean([r["nll_mean"] for r in rows if r["book"] == book["name"] and r["policy"] == p])
                 for p in POLICIES}
        log(f"  {book['name']}: " + ", ".join(f"{p}={m:.3f}" for p, m in means.items()))
        write_csv(out / "nll-by-book.csv", rows)
    summary = []
    for policy in POLICIES:
        for lo, hi in bins:
            group = [r for r in rows if r["policy"] == policy and r["depth_from"] == lo]
            full = {r["book"]: r["nll_mean"] for r in rows if r["policy"] == "full" and r["depth_from"] == lo}
            diff = np.array([r["nll_mean"] - full[r["book"]] for r in group])
            boot = np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(1)
            nll = sum(r["nll_sum"] for r in group) / sum(r["tokens"] for r in group)
            summary.append(dict(policy=policy, depth_from=lo, depth_to=hi, books=len(group),
                                tokens=sum(r["tokens"] for r in group), nll=nll, ppl=float(np.exp(nll)),
                                minus_full_mean=float(diff.mean()), minus_full_ci_lo=float(np.percentile(boot, 2.5)),
                                minus_full_ci_hi=float(np.percentile(boot, 97.5))))
    write_csv(out / "summary.csv", summary)
    return rows, summary


def run_scratch(out, checkpoint=CHECKPOINT, tokens=32768, cache=256, sinks=4, dev=None, log=print,
                contexts=(1024, 2048, 4096, 8192, 16384, 32768)):
    """The protocol run: the repository 27M softmax decoder, its BPE and the 16 manifest test books."""
    import sys
    sys.path[:0] = [str(ROOT / "overnight"), str(ROOT)]
    from scratch_lm import load_gpt

    out, dev = Path(out), dev or device()
    out.mkdir(parents=True, exist_ok=True)
    corpus = manifest_books(tokens)
    write_json(out / "books.json", [{k: v for k, v in b.items() if k != "ids"} for b in corpus])
    weights = Path(checkpoint).resolve()
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()

    # Checks: our forward against GPT.forward (BF16, as the model runs), ring cache against the mask (FP32).
    gpt = load_gpt(weights, dev).bfloat16()
    model = Scratch(gpt, cache, sinks)
    ids = torch.as_tensor(corpus[0]["ids"][:2048], device=dev)[None]
    with torch.inference_mode():
        ref = gpt(ids).float()
        ours = model.head(model.hidden(ids, "full")).float()
    check = dict(reference="overnight/scratch_lm.GPT.forward, BF16",
                 logits_max_abs=float((ref - ours).abs().max()),
                 argmax_agreement=float((ref.argmax(-1) == ours.argmax(-1)).float().mean()))
    gpt.float()
    check["sequential_fp32"] = sequential_check(model, ids[:, :cache + 160], cache)
    write_json(out / "checks.json", check)
    log(f"checks: {check}")

    gpt.bfloat16()
    rows, summary = evaluate_policies(model, corpus, out, cache, tokens, log)
    write_csv(out / "decode.csv", decode_timings(model, dev, contexts, log, dtype=torch.bfloat16))
    name = str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights)
    write_json(out / "runs.json", dict(meta=metadata(), model="scratch 27M full (results/scaling)",
                                       checkpoint=name.replace("\\", "/"), checkpoint_sha256=digest, cache=cache,
                                       sinks=sinks, books=len(corpus), tokens_per_book=tokens,
                                       scored_tokens_per_policy=sum(r["tokens"] for r in rows if r["policy"] == "full"),
                                       first_scored_step=cache, dtype="bfloat16, attention scores in float32"))
    plot_streaming(summary, out / "nll.png", f"27M softmax decoder, cache {cache}, {len(corpus)} PG-19 books")
    return summary


def plot_streaming(summary, path, title):
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(7, 4))
    for policy in dict.fromkeys(r["policy"] for r in summary):
        s = [r for r in summary if r["policy"] == policy]
        ax.plot([f"{r['depth_from']}–{r['depth_to']}" for r in s], [float(r["nll"]) for r in s], marker="o",
                label=policy)
    ax.set(xlabel="Position of the predicting step in the book", ylabel="NLL, nats/token", title=title)
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def decode_timings(model, dev, contexts, log=print, dtype=torch.bfloat16):
    """One decode step at batch 1 (embedding, all layers, logits) with a ring already filled to `t`."""
    rows = []
    for policy in POLICIES:
        for t in contexts if policy == "full" else contexts[-1:]:
            c = model.new_cache(policy, t + 64, dtype)
            for j in range(t):
                c["token"][model.slot(policy, j)] = j
            c["k"].normal_()
            c["v"].normal_()
            c["t"] = t
            token = torch.tensor(1, device=dev)
            stats = timed(lambda: model.step(token, c), dev, reps=40, warmup=10)
            rows.append(dict(policy=policy, context=t, cache_tokens=min(t, c["k"].size(3)),
                             cache_bytes=CachePolicies.cache_bytes(c) if policy != "full" else
                             2 * c["k"][:, :, :, :t].nbytes, **stats))
            log(f"  decode {policy} @ {t}: {stats['median_ms']:.2f} ms")
            del c
    return rows


@torch.inference_mode()
def first_token_attention(model, corpus, queries=(2048, 4096), firsts=(1, 4)):
    """Share of attention that queries in [queries) give to the first tokens, per layer, full cache.

    The quantity StreamingLLM calls an attention sink. For reference, `uniform` is the share the
    first n tokens would get if every query spread its attention evenly over its prefix.
    """
    lo, hi = queries
    rows = []
    for book in corpus:
        ids = torch.as_tensor(book["ids"][:hi], device=model.device)[None]
        x = model.embed(ids)
        pos = torch.arange(hi, device=model.device)
        for li, layer in enumerate(model.layers):
            def attend(q, k, v):
                qr, kr = model.rope(q.float(), pos), model.rope(k.float(), pos)
                scores = (qr[:, :, lo:hi] @ kr.transpose(-2, -1)) / math.sqrt(model.d)
                scores.masked_fill_(pos[None, :] > pos[lo:hi, None], float("-inf"))
                probs = scores.softmax(-1)                                   # [1, heads, queries, hi]
                for n in firsts:
                    share = probs[..., :n].sum(-1)                           # [1, heads, queries]
                    rows.append(dict(book=book["name"], layer=li, first_tokens=n, queries_from=lo, queries_to=hi,
                                     mean_share=float(share.mean()), max_head_share=float(share.mean(-1).max()),
                                     uniform=float((n / (pos[lo:hi] + 1).float()).mean())))
                return F.scaled_dot_product_attention(qr.to(v.dtype), kr.to(v.dtype), v, is_causal=True)
            x = model.layer(layer, x, attend)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Streaming with a bounded KV cache: policies on PG-19 with the 27M decoder.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=ROOT / "results/streaming-cache")
    parser.add_argument("--tokens", type=int, default=32768, help="tokens per book")
    parser.add_argument("--cache", type=int, default=256)
    parser.add_argument("--sinks", type=int, default=4)
    parser.add_argument("--gpu-fraction", type=float, default=0.6, help="cap on this process's GPU memory")
    parser.add_argument("--sink-attention", action="store_true",
                        help="only measure the attention share of the first tokens (sink-attention.csv)")
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    if args.sink_attention:
        import sys
        sys.path[:0] = [str(ROOT / "overnight"), str(ROOT)]
        from scratch_lm import load_gpt
        model = Scratch(load_gpt(args.checkpoint, device()).bfloat16(), args.cache, args.sinks)
        write_csv(args.out / "sink-attention.csv", first_token_attention(model, manifest_books(4096)))
    else:
        run_scratch(args.out, args.checkpoint, args.tokens, args.cache, args.sinks)


if __name__ == "__main__":
    main()
