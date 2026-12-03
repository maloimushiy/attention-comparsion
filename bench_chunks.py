"""Numerical checks and paired latency for recurrent Triton kernels."""
import csv
import os
from pathlib import Path

import numpy as np
import torch

from linear_decode import torch_step, triton_chunk, triton_step


def repeated(q, k, v, state, decay, sharp, step=triton_step):
    outputs = []
    for i in range(len(q)):
        y, state = step(q[i], k[i], v[i], state, decay, sharp)
        outputs.append(y)
    return torch.stack(outputs), state


def verify():
    for sharp in (False, True):
        for d in (1, 31, 32, 64):
            for t, decay in ((1, 1.), (7, .99), (32, 1.)):
                q, k, v = torch.randn(3, t, 2, 3, d, device="cuda")
                q[0].zero_()
                state = torch.rand(2, 3, d, d+1, device="cuda")
                oracle = repeated(q.double(), k.double(), v.double(), state.double(), decay, sharp, torch_step)
                for fn in (repeated, triton_chunk):
                    actual = fn(q, k, v, state, decay, sharp)
                    for a, b in zip(actual, oracle):
                        torch.testing.assert_close(a, b.float(), rtol=3e-5, atol=2e-5)


def capture(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        held = fn()
    return graph, held


@torch.inference_mode()
def main():
    torch.manual_seed(73)
    verify()
    rows = []
    for b in (1, 16):
        for t in (1, 4, 16):
            for sharp in (False, True):
                h, d = 8, 32
                q, k, v = torch.randn(3, t, b, h, d, device="cuda")
                state = torch.rand(b, h, d, d+1, device="cuda")
                # For a single token both APIs already return the same contiguous storage.
                def baseline():
                    if t == 1:
                        return triton_step(q[0], k[0], v[0], state, 1., sharp)
                    return repeated(q, k, v, state, 1., sharp)
                def fused():
                    return triton_chunk(q, k, v, state, 1., sharp)
                graphs = [capture(f) for f in (baseline, fused)]
                samples = [[], []]
                for i in range(41):
                    for j in (i % 2, 1 - i % 2):
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        for _ in range(40):
                            graphs[j][0].replay()
                        end.record()
                        end.synchronize()
                        if i:
                            samples[j].append(1000 * begin.elapsed_time(end)/40)
                for name, times in zip(("single_steps", "chunk"), samples):
                    rows.append(dict(batch=b, tokens=t, heads=h, dim=d, features="sharp" if sharp else "elu",
                                     kernel=name, p20_us=np.percentile(times,20), p50_us=np.median(times),
                                     p80_us=np.percentile(times,80), gpu=torch.cuda.get_device_name(),
                                     cuda_device=os.environ.get("CUDA_VISIBLE_DEVICES")))
    path = Path("results/scale")
    path.mkdir(parents=True, exist_ok=True)
    with (path / "kernels.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
