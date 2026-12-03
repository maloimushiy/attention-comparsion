"""Sharp linear attention prefill: fused positive features and exclusive prefix states."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sharp_pair(
    Q,
    K,
    QF,
    KF,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    ROWS: tl.constexpr,
    BD: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    d = tl.arange(0, BD)
    t = rows % T
    h = (rows // T) % H
    b = rows // (T * H)
    mask = (rows[:, None] < N) & (d[None, :] < D)
    off_q = (b * QS[0] + h * QS[1] + t * QS[2])[:, None] + d[None, :] * QS[3]
    off_k = (b * KS[0] + h * KS[1] + t * KS[2])[:, None] + d[None, :] * KS[3]
    qo = tl.load(Q + off_q, mask, other=0).to(tl.float32)
    ko = tl.load(K + off_k, mask, other=0).to(tl.float32)
    qs = qo * (4 * D**0.5 / tl.maximum(tl.sqrt(tl.sum(qo * qo, 1)), 1.0e-12))[:, None]
    ks = ko * (4 * D**0.5 / tl.maximum(tl.sqrt(tl.sum(ko * ko, 1)), 1.0e-12))[:, None]
    qs = tl.where(d[None, :] < D, qs, -float("inf"))
    ks = tl.where(d[None, :] < D, ks, -float("inf"))
    qe = tl.exp(qs - tl.max(qs, 1)[:, None])
    ke = tl.exp(ks - tl.max(ks, 1)[:, None])
    off = rows[:, None] * D + d[None, :]
    tl.store(QF + off, qe / tl.sum(qe, 1)[:, None], mask)
    tl.store(KF + off, ke / tl.sum(ke, 1)[:, None], mask)


def sharp_prefill(q, k, v, chunk=32):
    """Inference, no decay. Right-pad a partial final block and discard its outputs."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Expected identical [batch, heads, time, dim] shapes")
    if not q.is_cuda or any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Expected matching CUDA tensors")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise ValueError("sharp_prefill is an inference backend")
    b, h, t, d = q.shape
    if not 1 <= d <= 128 or t < 1 or chunk < 1:
        raise ValueError("Invalid head dimension, length or chunk")
    qf, kf = [
        torch.empty((b, h, t, d), device=q.device, dtype=q.dtype) for _ in range(2)
    ]
    with torch.cuda.device(q.device):
        _sharp_pair[(triton.cdiv(b * h * t, 8),)](
            q,
            k,
            qf,
            kf,
            t,
            h,
            d,
            b * h * t,
            q.stride(),
            k.stride(),
            8,
            triton.next_power_of_2(d),
        )
    # Numerator uses aligned D x D products. The denominator only needs prefix sums of k.
    denom = (
        (qf.float() * kf.cumsum(2, dtype=torch.float32))
        .sum(-1, keepdim=True)
        .clamp_min_(1.0e-6)
    )
    pad = (-t) % chunk
    if pad:
        qf, kf, v = [F.pad(z, (0, 0, 0, pad)) for z in (qf, kf, v)]
    qf, kf, v = [z.reshape(b, h, -1, chunk, d) for z in (qf, kf, v)]
    local = (qf @ kf.transpose(-2, -1)).tril() @ v
    writes = kf.transpose(-2, -1) @ v
    previous = F.pad(
        writes[:, :, :-1].cumsum(2, dtype=torch.float32), (0, 0, 0, 0, 1, 0)
    ).to(qf.dtype)
    result = (local + qf @ previous).reshape(b, h, -1, d)[:, :, :t]
    return (result.float() / denom).to(q.dtype)
