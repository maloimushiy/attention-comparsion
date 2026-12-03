"""One causal linear-attention inference step. Last state column stores the normalizer."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def torch_step(q, k, v, state, decay=1.0):
    """Inputs [batch, heads, dim]; state [batch, heads, dim, dim + 1]."""
    q, k = F.elu(q) + 1, F.elu(k) + 1
    value_and_one = F.pad(v, (0, 1), value=1)
    updated = decay * state + k.unsqueeze(-1) * value_and_one.unsqueeze(-2)
    read = (q.unsqueeze(-1) * updated).sum(dim=-2)
    return read[..., :-1] / read[..., -1:].clamp_min(1e-6), updated


@triton.jit
def _decode(Q, K, V, State, Updated, Out, D: tl.constexpr, BLOCK: tl.constexpr,
            DECAY: tl.constexpr):
    head = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    offset = head * D + idx
    q = tl.load(Q + offset, idx < D, other=0.)
    k = tl.load(K + offset, idx < D, other=0.)
    q = tl.where(idx < D, tl.where(q >= 0, q + 1., tl.exp(tl.minimum(q, 0.))), 0.)
    k = tl.where(idx < D, tl.where(k >= 0, k + 1., tl.exp(tl.minimum(k, 0.))), 0.)
    v = tl.load(V + offset, idx < D, other=0.)

    row = (head * D + idx) * (D + 1)
    addr = row[:, None] + idx[None, :]
    valid = (idx[:, None] < D) & (idx[None, :] < D)
    s = DECAY * tl.load(State + addr, valid, other=0.) + k[:, None] * v[None, :]
    z = DECAY * tl.load(State + row + D, idx < D, other=0.) + k
    tl.store(Updated + addr, s, valid)
    tl.store(Updated + row + D, z, idx < D)
    y = tl.sum(q[:, None] * s, axis=0) / tl.maximum(tl.sum(q * z, axis=0), 1.e-6)
    tl.store(Out + offset, y, idx < D)


def triton_step(q, k, v, state, decay=1.0):
    """Out-of-place, FP32 inference on contiguous CUDA tensors, 1 <= dim <= 64."""
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k, v must have the same [batch, heads, dim] shape")
    batch, heads, dim = q.shape
    if min(q.shape) < 1 or dim > 64 or state.shape != (batch, heads, dim, dim + 1):
        raise ValueError("invalid input dimensions or state shape")
    if not q.is_cuda or not 0 < decay <= 1:
        raise ValueError("requires CUDA and 0 < decay <= 1")
    for tensor in (q, k, v, state):
        if tensor.device != q.device or tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("inputs must be contiguous FP32 tensors on the same GPU")
        if tensor.requires_grad and torch.is_grad_enabled():
            raise ValueError("use torch_step for training")
    output, updated = torch.empty_like(v), torch.empty_like(state)
    with torch.cuda.device(q.device):
        _decode[(batch * heads,)](q, k, v, state, updated, output, dim,
                                  triton.next_power_of_2(dim), decay)
    return output, updated
