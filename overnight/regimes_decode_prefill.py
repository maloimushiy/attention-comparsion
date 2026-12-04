"""Share positive keys and per-block KᵀV between causal prefill and its returned cache."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from regimes_decode import STEPS, StaticBlock, block, clear, timing
from scratch_cache import Cache, LayerCache, prefill, qkv, residual, window_attention
from scratch_lm import load_gpt


def linear_and_state(q, k, v, chunk=64, avoid_empty_pad=False):
    batch, heads, length, dim = q.shape
    pad = (-length) % chunk

    def features(x):
        scores = F.normalize(x.float(), dim=-1) * (4 * dim**0.5)
        return scores.softmax(-1).to(v.dtype)

    def blocks(x):
        if pad or not avoid_empty_pad:
            x = F.pad(x, (0, 0, 0, pad))
        return x.reshape(batch, heads, -1, chunk, dim)

    keys = features(k)
    qb, kb, vb = blocks(features(q)), blocks(keys), blocks(v)
    local = (qb @ kb.transpose(-2, -1)).tril()
    writes = kb.transpose(-2, -1) @ vb
    prefix = F.pad(writes.float().cumsum(2)[:, :, :-1], (0, 0, 0, 0, 1, 0)).to(v.dtype)
    key_prefix = F.pad(kb.float().sum(-2).cumsum(2)[:, :, :-1], (0, 0, 1, 0)).to(
        v.dtype
    )
    numer = (local @ vb).float() + (qb @ prefix).float()
    denom = (
        local.float().sum(-1, keepdim=True) + (qb @ key_prefix.unsqueeze(-1)).float()
    )
    output = (numer / denom.clamp_min(1e-8)).to(v.dtype).reshape(batch, heads, -1, dim)
    state = torch.cat(
        (
            writes.sum(2, dtype=torch.float32),
            keys.sum(2, dtype=torch.float32)[..., None],
        ),
        -1,
    ).contiguous()
    return output[:, :, :length], state


@torch.inference_mode()
def shared_prefill(model, ids, capacity, *, avoid_empty_pad=False, fused_window=False):
    if (
        model.mode != "hybrid"
        or model.training
        or not ids.is_cuda
        or not 1 <= ids.size(1) <= capacity
    ):
        raise ValueError(
            "Expected an eval hybrid LM and a CUDA batch fitting the requested cache"
        )
    batch, length = ids.shape
    x = model.embed(ids).bfloat16()
    d = model.dim
    freq = 10000 ** (-torch.arange(0, d, 2, device=ids.device).float() / d)
    angles = torch.outer(torch.arange(capacity, device=ids.device), freq)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    layers = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for layer in model.blocks:
            q, k, v = qkv(layer, x, cos[:length], sin[:length])
            h = layer.heads // 4
            linear, state = linear_and_state(
                q[:, h:], k[:, h:], v[:, h:], avoid_empty_pad=avoid_empty_pad
            )
            if layer.triton_window or fused_window:
                from scratch_kernel import window_prefill

                local = window_prefill(q[:, :h], k[:, :h], v[:, :h])
            else:
                local = window_attention(q[:, :h], k[:, :h], v[:, :h])
            keys = k.new_empty((batch, h, 64, d))
            values = torch.empty_like(keys)
            start = max(0, length - 64)
            slots = torch.arange(start, length, device=ids.device) % 64
            keys.index_copy_(2, slots, k[:, :h, start:])
            values.index_copy_(2, slots, v[:, :h, start:])
            layers.append(LayerCache(keys, values, state))
            x = residual(layer, x, torch.cat((local, linear), 1))
        scores = F.linear(model.norm(x[:, -1]), model.embed.weight)
    return scores, Cache(layers, length, capacity, cos, sin)


def parity(model, ids, fn=shared_prefill, strict=True):
    cap = ids.size(1) + STEPS
    base, ref = prefill(model, ids, cap)
    result, candidate = fn(model, ids, cap)
    delta = (base.float() - result.float()).abs()
    init_equal = int((base.argmax(-1) == result.argmax(-1)).sum())
    # Compare only visible ring locations on very short prompts.
    visible = min(64, ids.size(1))
    state_max = max(
        float((a.state - b.state).abs().max())
        for a, b in zip(ref.layers, candidate.layers)
    )
    ring_max = max(
        float((a.keys[:, :, :visible] - b.keys[:, :, :visible]).abs().max())
        for a, b in zip(ref.layers, candidate.layers)
    )
    ta, la = block(model, base.argmax(-1, keepdim=True), ref)
    tb, lb = block(model, result.argmax(-1, keepdim=True), candidate)
    diff = (la.float() - lb.float()).abs()
    row = {
        "prefill_tokens_equal": init_equal,
        "batch": ids.size(0),
        "prefill_mae": float(delta.mean()),
        "prefill_max": float(delta.max()),
        "recurrent_state_max": state_max,
        "ring_key_max": ring_max,
        "decode_tokens_equal": int((ta == tb).sum()),
        "decode_tokens": ta.numel(),
        "final_mae": float(diff.mean()),
        "final_max": float(diff.max()),
    }
    row["passed"] = (
        init_equal == ids.size(0)
        and row["decode_tokens_equal"] == ta.numel()
        and max(row["final_mae"], row["prefill_mae"]) <= 0.001
    )
    if strict and not row["passed"]:
        raise ValueError(f"prefill parity failure: {row}")
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = (
        load_gpt("runs/overnight-scaling/hybrid-base-s723/step-006400.pt", "cuda")
        .bfloat16()
        .eval()
    )
    started = time.perf_counter()
    seeds = [5198, 5199]
    result = {"seeds": seeds, "cases": [], "short_parity": []}
    generator = torch.Generator(device="cuda").manual_seed(seeds[0])
    for t in (1, 17, 63, 64, 65, 777):
        ids = torch.randint(0, 4096, (2, t), device="cuda", generator=generator)
        result["short_parity"].append(dict(context=t, **parity(model, ids)))
    for rep, seed in enumerate(seeds):
        shapes = [(b, t) for t in (1024, 10240) for b in (1, 4, 8)]
        if rep:
            shapes.reverse()
        for b, t in shapes:
            generator.manual_seed(seed + b + t)
            ids = torch.randint(0, 4096, (b, t), device="cuda", generator=generator)
            check = parity(model, ids)
            clear()
            row = {"repeat": rep + 1, "batch": b, "context": t, "parity": check}
            methods = [("canonical", prefill), ("reuse", shared_prefill)]
            if rep:
                methods.reverse()
            for name, fn in methods:
                fn(model, ids, t + STEPS)
                clear()
                row[name] = {"prefill": timing(partial(fn, model, ids, t + STEPS), 5)}
            static = StaticBlock(model, ids)
            for name, fn in methods:
                request = partial(static.request, ids, fn)

                request()
                row[name]["graph_request"] = timing(request, 5)
            result["cases"].append(row)
            del request, static
            clear()
            result["seconds"] = time.perf_counter() - started
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(args.output)
            print(
                "prefill",
                rep + 1,
                b,
                t,
                row["canonical"]["prefill"]["p50_ms"],
                row["reuse"]["prefill"]["p50_ms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
