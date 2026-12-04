"""Time the optional fused inference path on the matched hybrid checkpoint."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import scratch_lm
from scratch_eval import RESULT, gpu, predict
from scratch_kernel import window_prefill
from scratch_lm import load_gpt, corpus
from fast_prefill import sharp_prefill


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    if state["mode"] != "hybrid":
        raise ValueError("hybrid checkpoint required")
    model = load_gpt(state, "cuda")
    torch.manual_seed(893)
    parity = []
    eager_window, eager_prefix = (
        scratch_lm.window_attention,
        scratch_lm.prefix_attention,
    )
    for length in (1, 31, 32, 33, 63, 64, 65, 256, 777):
        q, k, v = [
            torch.randn(
                2, length, 8, 64, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2)[:, :2]
            for _ in range(3)
        ]
        ref = eager_window(q.float(), k.float(), v.float())
        got = window_prefill(q, k, v).float()
        torch.testing.assert_close(got, ref, rtol=0.02, atol=0.012)
        parity.append(dict(length=length, max_abs=(got - ref).abs().max().item()))
    test = corpus("test")
    rows = []
    for length in (1024, 2048, 4096, 10240):
        seqs = [
            gpu(test[j : j + length + 1])
            for j in np.linspace(0, len(test) - length - 1, 12, dtype=int)
        ]
        for backend in ("eager", "triton_window", "triton_window_features"):
            for block in model.blocks:
                block.triton_window = backend != "eager"
            scratch_lm.prefix_attention = (
                sharp_prefill if backend == "triton_window_features" else eager_prefix
            )
            x = seqs[0][:, :-1]
            for _ in range(5):
                predict(model, x, 1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(10):
                    predict(model, x, 1)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - start) / 10)
            peak = torch.cuda.max_memory_allocated() / 2**20
            losses = []
            for seq in seqs:
                pred = predict(model, seq[:, :-1], 128)[0]
                losses.append(F.cross_entropy(pred, seq[0, -128:]).item())
            rows.append(
                dict(
                    length=length,
                    backend=backend,
                    median_ms=statistics.median(times),
                    timing_ms=times,
                    mean_nll=statistics.mean(losses),
                    scored_tokens=128 * len(seqs),
                    peak_allocated_mib=peak,
                )
            )
    report = dict(
        parity=parity,
        models=rows,
        device=torch.cuda.get_device_name(),
        checkpoint=str(args.checkpoint),
    )
    folder = RESULT / args.checkpoint.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel_bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
