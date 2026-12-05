"""Full attention: time and memory of every SDPA backend and the explicit softmax, prefill and decode.

BF16, causal prefill (forward, and forward + backward) and decode (one query per sequence over a
cache of t tokens), lengths 512 to 32 768, the MQAR head layout (4 × 32) and a language-model one
(16 × 64), MHA and GQA with 2 kv heads. Unsupported combinations and allocations over the memory cap
are recorded, not skipped silently. Medians of CUDA-event timings with the L2 cache flushed.

    python experiments/full_attention/bench.py     # results/full-attention/bench.csv
"""
import argparse
import csv
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from check import OUT, auto_choice, explicit, limit_resources, why

BACKENDS = {"auto": None, "efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION,
            "math": SDPBackend.MATH, "explicit": "explicit"}
SHAPES = {"4×32": (4, 32), "16×64": (16, 64)}
PREFILL = ((512, 16), (2048, 4), (8192, 1), (32768, 1))
DECODE_BATCH = 16
_FLUSH = None


def timed(fn, budget_ms=300, min_reps=10, max_reps=100):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(64 * 2**20, dtype=torch.int32, device="cuda")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    reps = max_reps
    while len(times) < reps:
        _FLUSH.zero_()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        if len(times) == 1:
            reps = int(min(max_reps, max(min_reps, budget_ms / max(times[0], 1e-3))))
    return float(torch.tensor(times).median())


def attention(name, causal, gqa):
    if name == "explicit":
        return lambda q, k, v: explicit(q, k, v, causal)

    def call(q, k, v):
        if BACKENDS[name] is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
        with sdpa_kernel(BACKENDS[name]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
    return call


def measure(rows, base, make):
    """Run one case; record time and peak memory, or why it could not run."""
    row = dict(base)
    torch.cuda.empty_cache()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn = make()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            row["peak_extra_mib"] = (torch.cuda.max_memory_allocated() - before) / 2**20
            row["median_ms"] = timed(fn)
    except torch.OutOfMemoryError:
        row["status"] = "out of memory (cap)"
    except RuntimeError as e:
        row["status"] = why(caught, e)[:120]
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu-fraction", type=float, default=0.6)
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    dt = torch.bfloat16
    rows = []
    for shape, (h, d) in SHAPES.items():
        for kv in (h, 2):
            gqa = kv != h
            layout = "MHA" if not gqa else f"GQA {h}/{kv}"
            for t, b in PREFILL:
                q = torch.randn(b, h, t, d, device="cuda", dtype=dt)
                k, v = (torch.randn(b, kv, t, d, device="cuda", dtype=dt) for _ in range(2))
                picks = auto_choice(q, k, v, True)
                for name in BACKENDS:
                    fn = attention(name, True, gqa)
                    base = dict(shape=shape, layout=layout, length=t, batch=b, backend=name, auto_picks=picks)
                    measure(rows, dict(base, mode="prefill forward"),
                            lambda fn=fn: (lambda: fn(q, k, v)))
                    qg, kg, vg = (z.detach().clone().requires_grad_() for z in (q, k, v))

                    def fwd_bwd(fn=fn):
                        def step():
                            out = fn(qg, kg, vg)
                            out.backward(torch.ones_like(out))
                        return step
                    measure(rows, dict(base, mode="prefill forward + backward"), fwd_bwd)
                    del qg, kg, vg
                del q, k, v
                # Decode: one query per sequence over a cache of t tokens.
                q = torch.randn(DECODE_BATCH, h, 1, d, device="cuda", dtype=dt)
                k, v = (torch.randn(DECODE_BATCH, kv, t, d, device="cuda", dtype=dt) for _ in range(2))
                picks = auto_choice(q, k, v, False)
                for name in BACKENDS:
                    fn = attention(name, False, gqa)
                    measure(rows, dict(shape=shape, layout=layout, length=t, batch=DECODE_BATCH, backend=name,
                                       auto_picks=picks, mode="decode"), lambda fn=fn: (lambda: fn(q, k, v)))
                del q, k, v
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "bench.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    with torch.no_grad():
        pass
    main()
