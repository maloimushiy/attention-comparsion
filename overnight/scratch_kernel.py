"""One-tile causal sliding-window attention for inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _window(
    Q,
    K,
    V,
    OUT,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    W: tl.constexpr,
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    qs = tile * BQ + tl.arange(0, BQ)
    ks = tile * BQ - W + 1 + tl.arange(0, BK)
    ds = tl.arange(0, D)
    q = tl.load(
        Q + b * SQ[0] + h * SQ[1] + qs[:, None] * SQ[2] + ds[None, :] * SQ[3],
        qs[:, None] < T,
        0,
    )
    k = tl.load(
        K + b * SK[0] + h * SK[1] + ks[:, None] * SK[2] + ds[None, :] * SK[3],
        (ks[:, None] >= 0) & (ks[:, None] < T),
        0,
    )
    v = tl.load(
        V + b * SV[0] + h * SV[1] + ks[:, None] * SV[2] + ds[None, :] * SV[3],
        (ks[:, None] >= 0) & (ks[:, None] < T),
        0,
    )
    scores = tl.dot(q, tl.trans(k)) * (D**-0.5)
    valid = (
        (ks[None, :] >= 0)
        & (ks[None, :] < T)
        & (ks[None, :] <= qs[:, None])
        & (ks[None, :] > qs[:, None] - W)
    )
    scores = tl.where(valid, scores, -float("inf"))
    weights = tl.exp(scores - tl.max(scores, 1)[:, None])
    weights = weights / tl.sum(weights, 1)[:, None]
    output = tl.dot(weights.to(v.dtype), v)
    tl.store(OUT + bh * T * D + qs[:, None] * D + ds[None, :], output, qs[:, None] < T)


def window_prefill(q, k, v):
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise ValueError("inference kernel requires torch.no_grad()")
    b, h, t, d = q.shape
    if not q.is_cuda or any(
        x.shape != q.shape or x.device != q.device or x.dtype != q.dtype for x in (k, v)
    ):
        raise ValueError("need matching CUDA Q, K, V")
    if q.dtype not in (torch.float16, torch.bfloat16) or d not in (32, 64, 128):
        raise ValueError("supported head dimensions are 32, 64, 128 at FP16/BF16")
    out = torch.empty((b, h, t, d), device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _window[(triton.cdiv(t, 32), b * h)](
            q,
            k,
            v,
            out,
            h,
            t,
            d,
            q.stride(),
            k.stride(),
            v.stride(),
            BQ=32,
            BK=128,
            W=64,
            num_warps=4,
        )
    return out
