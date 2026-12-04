"""Inference-only sparse DSA readout after the causal top-k indexer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _read(
    Q,
    K,
    V,
    Idx,
    Out,
    Offset,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
):
    t = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    d = tl.arange(0, BD)
    r = tl.arange(0, BR)
    where = tl.load(Idx + (b * T + t) * R + r, mask=r < R, other=-1).to(tl.int32)
    used = (r < R) & (where >= 0) & (where <= t + Offset)
    mask = used[:, None] & (d[None, :] < D)
    query = tl.load(
        Q + b * QS[0] + h * QS[1] + t * QS[2] + d * QS[3], d < D, other=0
    ).to(tl.float32)
    key = tl.load(
        K + b * KS[0] + h * KS[1] + where[:, None] * KS[2] + d[None, :] * KS[3],
        mask,
        other=0,
    ).to(tl.float32)
    val = tl.load(
        V + b * VS[0] + h * VS[1] + where[:, None] * VS[2] + d[None, :] * VS[3],
        mask,
        other=0,
    ).to(tl.float32)
    scores = tl.sum(query[None, :] * key, axis=1) * D**-0.5
    scores = tl.where(used, scores, -float("inf"))
    maximum = tl.max(scores, axis=0)
    weights = tl.where(used, tl.exp(scores - tl.where(maximum == -float("inf"), 0., maximum)), 0.)
    weights = weights / tl.maximum(tl.sum(weights, axis=0), 1.e-20)
    out = tl.sum(weights[:, None] * val, axis=0)
    tl.store(Out + ((b * H + h) * T + t) * D + d, out, mask=d < D)


def sparse_read(q, k, v, indices):
    """Q/K/V [B,H,T,D], shared top-k indices [B,T,R] with at least one valid key per query."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or indices.ndim != 3:
        raise ValueError("Invalid attention shapes")
    b, h, t, d = q.shape
    r = indices.size(-1)
    if indices.shape[:2] != (b, t) or not 1 <= r <= 64 or not 1 <= d <= 128:
        raise ValueError("Expected 1..64 selected keys and 1..128 channels")
    if not q.is_cuda or any(x.device != q.device for x in (k, v, indices)):
        raise ValueError("Expected tensors on one GPU")
    if indices.dtype not in (torch.int32, torch.int64) or q.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError("Invalid index or activation dtype")
    if (
        k.dtype != q.dtype
        or v.dtype != q.dtype
        or (torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)))
    ):
        raise ValueError("Expected same-dtype inference tensors")
    output = torch.empty((b, h, t, d), device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _read[(t, b * h)](
            q,
            k,
            v,
            indices.contiguous(),
            output,
            0,
            t,
            h,
            d,
            r,
            triton.next_power_of_2(d),
            triton.next_power_of_2(r),
            q.stride(),
            k.stride(),
            v.stride(),
            num_warps=4,
        )
    return output


def sparse_cached_read(q, k, v, indices, position):
    """Use the prefill kernel's FP32 reduction for one query against an allocated KV cache."""
    b, h, one, d = q.shape
    if one != 1 or k.shape != v.shape or k.shape[:2] != (b, h) or k.shape[-1] != d:
        raise ValueError("Incompatible single-query/cache shapes")
    if indices.ndim != 2 or indices.size(0) != b or not 0 <= position < k.size(2):
        raise ValueError("Invalid cached indices or position")
    r = indices.size(1)
    if not 1 <= r <= 64 or not 1 <= d <= 128:
        raise ValueError("Unsupported sparse read width")
    output = q.new_empty((b, h, 1, d))
    with torch.cuda.device(q.device):
        _read[(1, b*h)](q,k,v,indices.contiguous(),output,position,1,h,d,r,
                        triton.next_power_of_2(d),triton.next_power_of_2(r),
                        q.stride(),k.stride(),v.stride(),num_warps=4)
    return output
