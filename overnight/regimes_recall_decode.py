"""Eager, whole-model token decoding from trained MQAR full and pure linear models."""

import csv
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from regimes_recall import RESULT, features, folder_for, model_for, split_data


MODES = ("full", "sharp", "product")


def phi(x, mode):
    if mode == "product":
        return features(x, mode)
    return (4 * x.size(-1) ** 0.5 * F.normalize(x.float(), dim=-1)).softmax(-1)


def prefill(model, mode, tokens, capacity):
    x = model.embed(tokens)
    cache = []
    for layer in model.blocks:
        u, _, q, k, v = layer.project(x)
        prev = u[:, -1:].clone()
        if mode == "full":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            shape = (*k.shape[:2], capacity, k.shape[-1])
            kbuf, vbuf = k.new_empty(shape), v.new_empty(shape)
            kbuf[:, :, : tokens.size(1)].copy_(k)
            vbuf[:, :, : tokens.size(1)].copy_(v)
            cache.append((prev, kbuf, vbuf))
        else:
            y = layer.sharp_attention(q, k, v)
            kp = phi(k, mode)
            with torch.autocast("cuda", enabled=False):
                state = kp.transpose(-2, -1) @ v.float()
            cache.append((prev, state, kp.sum(2)))
        x = layer.finish(x, y)
    return cache


def decode(model, mode, token, cache, index):
    x = model.embed(token)
    for layer, (prev, a, b) in zip(model.blocks, cache):
        u, _, q, k, v = layer.project(x, previous=prev)
        prev.copy_(u)
        if mode == "full":
            a[:, :, index : index + 1].copy_(k)
            b[:, :, index : index + 1].copy_(v)
            y = F.scaled_dot_product_attention(
                q, a[:, :, : index + 1], b[:, :, : index + 1]
            )
        else:
            qp = phi(q[:, :, 0], mode)
            kp = phi(k[:, :, 0], mode)
            a.add_(kp.unsqueeze(-1) * v[:, :, 0].unsqueeze(-2))
            b.add_(kp)
            weights = qp.unsqueeze(-1)
            y = (weights * a).sum(-2) / (qp * b).sum(-1, keepdim=True).clamp_min(1e-6)
            y = y.unsqueeze(-2)
        x = layer.finish(x, y)
    return model.classifier(model.norm(x))[:, 0]


def check(model, mode, length, keys):
    (inputs, positions, targets), _ = split_data("test", length, keys, 8)
    x, p, y = [
        torch.as_tensor(z.astype(np.int64), device="cuda")
        for z in (inputs, positions, targets)
    ]
    start, steps = 2 * keys, 64
    selection = (p >= start) & (p < start + steps)
    baseline = model(x, p)[0][selection].float()
    cache = prefill(model, mode, x[:, :start], start + steps)
    logits = torch.stack(
        [
            decode(model, mode, x[:, j : j + 1], cache, j)
            for j in range(start, start + steps)
        ],
        1,
    )
    examples, queries = selection.nonzero(as_tuple=True)
    actual = logits[examples, p[examples, queries] - start].float()
    delta = (actual - baseline).abs()
    ref, got = baseline.argmax(-1), actual.argmax(-1)
    assert got.numel() >= 32 and torch.isfinite(delta).all()
    # BF16 batched reductions and the FP32 recurrent state round differently.
    # Require strong top-1 parity on known queries before any timing.
    if (got == ref).float().mean().item() < 0.98:
        raise ValueError(f"{mode}: incremental disagrees with batched MQAR readout")
    return dict(
        mode=mode,
        length=length,
        keys=keys,
        examples=8,
        queries=got.numel(),
        top1_matches=(got == ref).sum().item(),
        reference_correct=(ref == y[selection]).sum().item(),
        incremental_correct=(got == y[selection]).sum().item(),
        mean_logit_error=delta.mean().item(),
        max_logit_error=delta.max().item(),
    )


def cache_bytes(cache, mode, length):
    allocated = sum(t.numel() * t.element_size() for group in cache for t in group)
    prev = sum(group[0].nbytes for group in cache)
    active = allocated
    if mode == "full":
        active = prev + sum(
            t[:, :, :length].nbytes for group in cache for t in group[1:]
        )
    return prev, active, allocated


def benchmark(model, mode, bs, length):
    steps, repeats = 16, 7
    gen = torch.Generator(device="cuda").manual_seed(9711 + bs + length)
    x = torch.randint(0, 1024, (bs, length + steps), device="cuda", generator=gen)
    cache = prefill(model, mode, x[:, :length], length + steps)
    # Copy only recurrent state and previous activations between repeats. Full
    # KV prefixes are immutable and the same 16 append slots are overwritten.
    saved = [
        [t.clone() for t in (group[:1] if mode == "full" else group)] for group in cache
    ]
    prev, active, allocated = cache_bytes(cache, mode, length)
    times = []
    for rep in range(repeats + 2):
        for group, base in zip(cache, saved):
            for dest, source in zip(group, base):
                dest.copy_(source)
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for j in range(length, length + steps):
            decode(model, mode, x[:, j : j + 1], cache, j)
        end.record()
        end.synchronize()
        if rep >= 2:
            times.append(start.elapsed_time(end) / steps)
    return dict(
        mode=mode,
        batch=bs,
        prefix=length,
        decode_steps=steps,
        repeats=repeats,
        median_ms_per_step=statistics.median(times),
        q25_ms_per_step=np.quantile(times, 0.25),
        q75_ms_per_step=np.quantile(times, 0.75),
        previous_bytes=prev,
        active_cache_bytes=active,
        allocated_cache_bytes=allocated,
        active_bytes_per_sequence=active // bs,
    )


def save_rows(name, rows):
    with (RESULT / name).open("w") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(73)
    models = {mode: model_for(mode, 73).eval() for mode in MODES}
    for mode, model in models.items():
        w = torch.load(
            folder_for(mode, 73) / "final.pt", weights_only=True, map_location="cpu"
        )
        model.load_state_dict(w)
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        checks = [
            check(models[m], m, length, keys)
            for length, keys in ((512, 32), (1024, 128))
            for m in MODES
        ]
        save_rows("decode-parity.csv", checks)
        print(
            "parity",
            [(r["mode"], r["queries"], r["top1_matches"]) for r in checks],
            flush=True,
        )
        times = []
        for bs in (1, 4):
            for length in (128, 512, 2048, 8192):
                for i in np.random.default_rng(4113 + bs + length).permutation(3):
                    mode = MODES[i]
                    row = benchmark(models[mode], mode, bs, length)
                    times.append(row)
                    print(
                        bs,
                        length,
                        mode,
                        round(row["median_ms_per_step"], 4),
                        flush=True,
                    )
        save_rows("decode-timing.csv", times)
    (RESULT / "decode-runtime.json").write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                seed=73,
                total_seconds=time.monotonic() - start,
                implementation="PyTorch eager, BF16 autocast, persistent FP32 linear state, preallocated BF16 dense KV",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
