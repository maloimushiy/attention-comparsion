"""Check both recurrent implementations against explicit causal attention and time decode."""

import csv
import sys
import torch
import torch.nn.functional as F
import triton

from linear_decode import torch_step, triton_step


def check(decay, dim):
    length, batch, heads = 17, 2, 4
    q, k, v = torch.randn(3, length, batch, heads, dim, device="cuda")
    positions = torch.arange(length, device="cuda")
    age = positions[:, None] - positions
    weights = torch.einsum("tbhd,sbhd->bhts", F.elu(q.double()) + 1, F.elu(k.double()) + 1)
    weights *= (decay ** age.clamp_min(0).double()) * (age >= 0)
    expected = torch.einsum("bhts,sbhd->tbhd", weights / weights.sum(-1, keepdim=True), v.double())
    state = torch.zeros(batch, heads, dim, dim + 1, device="cuda")
    reference = state
    for t in range(length):
        y, state = triton_step(q[t], k[t], v[t], state, decay)
        y_ref, reference = torch_step(q[t], k[t], v[t], reference, decay)
        torch.testing.assert_close(y, expected[t].float(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(y_ref, expected[t].float(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(state, reference, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    writer = csv.writer(sys.stdout)
    writer.writerow(["gpu", "torch", "triton", "dtype", "batch", "heads", "dim",
                     "decay", "backend", "p50_us", "p20_us", "p80_us"])
    for decay in (1.0, 0.99):
        for dim in (31, 32, 64):
            check(decay, dim)
        for batch in (1, 16):
            heads, dim = 4, 32
            q, k, v = torch.randn(3, batch, heads, dim, device="cuda")
            state = torch.rand(batch, heads, dim, dim + 1, device="cuda")
            for name, step in (("torch_eager", torch_step), ("triton", triton_step)):
                times_ms = triton.testing.do_bench(lambda: step(q, k, v, state, decay),
                                                    warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8])
                writer.writerow([torch.cuda.get_device_name(), torch.__version__, triton.__version__,
                                 "float32", batch, heads, dim, decay, name,
                                 *(round(t * 1000, 3) for t in times_ms)])


if __name__ == "__main__":
    main()
