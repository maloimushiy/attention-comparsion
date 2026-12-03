"""Numerical, quality and latency tests of the fused causal top-k readout."""

import argparse

import numpy as np
import torch

from scale_bench import model_for
from scale_recall import load
from sparse_read import sparse_read
from text_lm import corpus, evaluate
from text_tasks import load_model, save


def select(model, backend):
    for block in model.blocks:
        block.sparse_backend = backend


def bench(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(64):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(
        p20_ms=np.percentile(samples, 20),
        p50_ms=np.median(samples),
        p80_ms=np.percentile(samples, 80),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


def verify():
    torch.manual_seed(73)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for t, d, r in ((1, 1, 1), (13, 31, 9), (33, 32, 16), (79, 64, 16)):
            q, k, v = [
                x.transpose(1, 2)
                for x in torch.randn(3, 2, t, 3, d, device="cuda", dtype=dtype)
            ]
            idx = (
                torch.randn(2, t, t, device="cuda")
                .tril()
                .masked_fill(
                    torch.ones(t, t, device="cuda", dtype=torch.bool).triu(1),
                    -float("inf"),
                )
                .topk(r)
                .indices
            )
            mask = (
                torch.zeros(2, t, t, device="cuda", dtype=torch.bool)
                .scatter(-1, idx, True)
                .tril()
            )
            scores = (q.double() @ k.double().transpose(-2, -1)) * d**-0.5
            expected = (
                scores.masked_fill(~mask[:, None], -float("inf")).softmax(-1)
                @ v.double()
            )
            actual = sparse_read(q, k, v, idx)
            tolerance = {
                torch.float32: 3e-6,
                torch.float16: 0.002,
                torch.bfloat16: 0.016,
            }[dtype]
            torch.testing.assert_close(
                actual.double(), expected, atol=tolerance, rtol=tolerance
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, choices=(1024, 2048), default=1024)
    ct = parser.parse_args().context
    suffix = "" if ct == 1024 else "-2048"
    verify()
    _, (_, _, test) = corpus()
    model = load_model("dsa", 256, context=ct)
    x = test[: 8 * ct].cuda().reshape(8, ct)
    rows = []
    quality = []
    for t in (ct // 2, ct):
        for b in (1, 8):
            inputs = x[:b, :t]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for backend in ("dense", "triton"):
                    select(model, backend)
                    rows.append(
                        dict(
                            workload="text",
                            width=256,
                            batch=b,
                            length=t,
                            backend=backend,
                            **bench(lambda: model(inputs)),
                        )
                    )
    for backend in ("dense", "triton"):
        select(model, backend)
        quality.append(
            dict(
                model="text",
                backend=backend,
                metric="test_bpc",
                value=evaluate(model, test.cuda(), ct, anchor=ct)["bpc"],
            )
        )
    del model
    model = model_for("dsa", "large")
    # Identical constructed long inputs to mqar1024.py, including all 512 test sequences.
    keys = 128
    x, pos, target = load(dict(file="long-768-128.npz"))
    g = torch.Generator().manual_seed(5191024 + keys)
    fill = torch.randint(0, 1024, (len(x), 256), generator=g)
    if ct == 2048:
        fill = torch.cat((fill, torch.randint(0, 1024, (len(x), 1024), generator=g)), 1)
    x = torch.cat((x[:, : 2 * keys], fill, x[:, 2 * keys :]), 1).cuda()
    pos = (pos + fill.size(1)).cuda()
    target = target.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for backend in ("dense", "triton"):
            select(model, backend)
            rows.append(
                dict(
                    workload="MQAR",
                    width=256,
                    batch=8,
                    length=ct,
                    backend=backend,
                    **bench(lambda: model(x[:8], pos[:8])),
                )
            )
            correct = 0
            for i in range(0, len(x), 8):
                pred = model(x[i : i + 8], pos[i : i + 8])[0].argmax(-1)
                correct += (pred == target[i : i + 8]).sum().item()
            quality.append(
                dict(
                    model="MQAR",
                    backend=backend,
                    metric="token_accuracy",
                    value=correct / target.numel(),
                )
            )
    save(f"sparse-bench{suffix}.csv", rows)
    save(f"sparse-quality{suffix}.csv", quality)
    print("FP64 oracle for 12 dtype/shape combinations passed")


if __name__ == "__main__":
    main()
