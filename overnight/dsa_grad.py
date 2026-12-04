"""Sparse attention backward for selected positions shared across query heads."""

import torch
import triton
import triton.language as tl

from sparse_read import sparse_read


@triton.jit
def _backward(
    Q,
    K,
    V,
    I,
    Grad,
    DQ,
    DK,
    DV,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SG: tl.constexpr,
):
    t, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    d, r = tl.arange(0, BD), tl.arange(0, BR)
    idx = tl.load(I + (b * T + t) * R + r, r < R, -1).to(tl.int32)
    used = (r < R) & (idx >= 0) & (idx <= t)
    mask = used[:, None] & (d[None, :] < D)
    q = tl.load(Q + b * SQ[0] + h * SQ[1] + t * SQ[2] + d * SQ[3], d < D, 0).to(
        tl.float32
    )
    grad = tl.load(Grad + b * SG[0] + h * SG[1] + t * SG[2] + d * SG[3], d < D, 0).to(
        tl.float32
    )
    k = tl.load(
        K + b * SK[0] + h * SK[1] + idx[:, None] * SK[2] + d[None, :] * SK[3], mask, 0
    ).to(tl.float32)
    v = tl.load(
        V + b * SV[0] + h * SV[1] + idx[:, None] * SV[2] + d[None, :] * SV[3], mask, 0
    ).to(tl.float32)
    logits = tl.where(used, tl.sum(q[None, :] * k, axis=1) * D**-0.5, -float("inf"))
    maximum = tl.max(logits, axis=0)
    weights = tl.where(used, tl.exp(logits - tl.where(maximum == -float("inf"), 0., maximum)), 0.)
    weights = weights / tl.maximum(tl.sum(weights, axis=0), 1.e-20)
    dv = weights[:, None] * grad[None, :]
    dprob = tl.sum(grad[None, :] * v, axis=1)
    ds = (dprob - tl.sum(weights * dprob, axis=0)) * weights * D**-0.5
    dq = tl.sum(ds[:, None] * k, axis=0)
    dk = ds[:, None] * q[None, :]
    tl.store(DQ + (bh * T + t) * D + d, dq, d < D)
    scatter = (bh * T + idx[:, None]) * D + d[None, :]
    tl.atomic_add(DK + scatter, dk, mask, sem="relaxed")
    tl.atomic_add(DV + scatter, dv, mask, sem="relaxed")


class SparseRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices):
        indices = indices.contiguous()
        ctx.save_for_backward(q, k, v, indices)
        return sparse_read(q, k, v, indices)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, idx = ctx.saved_tensors
        b, h, t, d = q.shape
        r = idx.shape[-1]
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
        with torch.cuda.device(q.device):
            _backward[(t, b * h)](
                q,
                k,
                v,
                idx,
                grad,
                dq,
                dk,
                dv,
                t,
                h,
                d,
                r,
                triton.next_power_of_2(d),
                triton.next_power_of_2(r),
                q.stride(),
                k.stride(),
                v.stride(),
                grad.stride(),
                num_warps=4,
            )
        return dq, dk.to(k.dtype), dv.to(v.dtype), None


def check():
    from overnight.dsa_long import selected_attention

    torch.manual_seed(51965)
    rows = []
    for typ in (torch.float32, torch.bfloat16):
        for t, d, r in [(1, 8, 1), (13, 32, 8), (33, 64, 16), (65, 63, 16)]:
            q, k, v = [
                torch.randn(2, t, 3, d, device="cuda", dtype=typ)
                .transpose(1, 2)
                .requires_grad_()
                for _ in range(3)
            ]
            p = torch.arange(t, device="cuda")
            scores = torch.rand(2, t, t, device="cuda").masked_fill(
                p[None, :] > p[:, None], -torch.inf
            )
            idx = scores.topk(r).indices
            idx = idx.masked_fill(idx > p[None, :, None], -1)
            ref, _ = selected_attention(q, k, v, idx)
            y = SparseRead.apply(q, k, v, idx)
            dy = torch.randn_like(y)
            a = torch.autograd.grad(y, (q, k, v), dy)
            # FP32 reference avoids BF16 accumulation error in the gather backward.
            qf, kf, vf = [e.detach().float().requires_grad_() for e in (q, k, v)]
            yf, _ = selected_attention(qf, kf, vf, idx)
            ar = torch.autograd.grad(yf, (qf, kf, vf), dy.float())
            err = []
            for src, target in zip((y, *a), (ref, *ar)):
                atol, rtol = (0.04, 0.008) if typ == torch.bfloat16 else (4e-6, 8e-6)
                torch.testing.assert_close(
                    src.float(), target.float(), atol=atol, rtol=rtol
                )
                err.append((src.float() - target.float()).abs().max().item())
            rows.append(
                dict(
                    dtype=str(typ),
                    t=t,
                    d=d,
                    k=r,
                    y_maxabs=err[0],
                    dq_maxabs=err[1],
                    dk_maxabs=err[2],
                    dv_maxabs=err[3],
                )
            )
    return rows
