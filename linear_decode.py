"""One causal linear-attention inference step. Last state column stores the normalizer."""

import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def torch_step(q, k, v, state, decay=1.0, sharp=False):
    """Inputs [batch, heads, dim]; state [batch, heads, dim, dim + 1]."""
    if sharp:
        scale = 4 * q.shape[-1]**0.5
        q, k = [(scale * F.normalize(x, dim=-1)).softmax(-1) for x in (q, k)]
    else:
        q, k = F.elu(q) + 1, F.elu(k) + 1
    value_and_one = F.pad(v, (0, 1), value=1)
    updated = decay * state + k.unsqueeze(-1) * value_and_one.unsqueeze(-2)
    read = (q.unsqueeze(-1) * updated).sum(dim=-2)
    return read[..., :-1] / read[..., -1:].clamp_min(1e-6), updated


if triton is not None:
    @triton.jit
    def _features(x, idx, D: tl.constexpr, SHARP: tl.constexpr):
        if SHARP:
            norm = tl.sqrt(tl.sum(x * x, axis=0))
            logits = x * (4 * D**0.5 / tl.maximum(norm, 1.e-12))
            logits = tl.where(idx < D, logits, -float("inf"))
            weights = tl.exp(logits - tl.max(logits, axis=0))
            return weights / tl.sum(weights, axis=0)
        return tl.where(idx < D, tl.where(x >= 0, x + 1., tl.exp(tl.minimum(x, 0.))), 0.)


    @triton.jit
    def _decode(Q, K, V, State, Updated, Out, D: tl.constexpr, BLOCK: tl.constexpr,
                DECAY: tl.constexpr, STEPS: tl.constexpr, HEADS_TOTAL: tl.constexpr, SHARP: tl.constexpr):
        head = tl.program_id(0)
        idx = tl.arange(0, BLOCK)
        row = (head * D + idx) * (D + 1)
        addr = row[:, None] + idx[None, :]
        valid = (idx[:, None] < D) & (idx[None, :] < D)
        state = tl.load(State + addr, valid, other=0.)
        z = tl.load(State + row + D, idx < D, other=0.)
        # One program retains this head's state for the whole known token block.
        for t in range(STEPS):
            offset = (t * HEADS_TOTAL + head) * D + idx
            q = _features(tl.load(Q + offset, idx < D, other=0.), idx, D, SHARP)
            k = _features(tl.load(K + offset, idx < D, other=0.), idx, D, SHARP)
            v = tl.load(V + offset, idx < D, other=0.)
            state = DECAY * state + k[:, None] * v[None, :]
            z = DECAY * z + k
            y = tl.sum(q[:, None] * state, axis=0) / tl.maximum(tl.sum(q * z, axis=0), 1.e-6)
            tl.store(Out + offset, y, idx < D)
        tl.store(Updated + addr, state, valid)
        tl.store(Updated + row + D, z, idx < D)


def _launch(q, k, v, state, decay, sharp, steps):
    if triton is None:
        raise RuntimeError("Triton is required for CUDA decode")
    batch, heads, dim = q.shape[-3:]
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must have identical shapes")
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
                                  triton.next_power_of_2(dim), decay, steps, batch * heads, sharp)
    return output, updated


def triton_step(q, k, v, state, decay=1.0, sharp=False):
    """Out-of-place single-token decode, q/k/v [batch, heads, dim]."""
    if q.ndim != 3:
        raise ValueError("expected [batch, heads, dim]")
    return _launch(q, k, v, state, decay, sharp, 1)


def triton_chunk(q, k, v, state, decay=1.0, sharp=False):
    """Known tokens [time, batch, heads, dim]; all outputs and final state."""
    if q.ndim != 4 or not 1 <= q.size(0) <= 32:
        raise ValueError("expected [1..32 tokens, batch, heads, dim]")
    return _launch(q, k, v, state, decay, sharp, q.size(0))
