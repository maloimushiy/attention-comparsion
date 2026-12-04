"""Shared top-16 attention and sampled dense supervision for the BPE decoders."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def select(q, k, gate):
    if q.is_cuda and q.dtype == torch.bfloat16:
        from overnight.dsa_selector import tiled_select

        return tiled_select(q, k, gate, recent=8)
    b, t, _, _ = q.shape
    pos = torch.arange(t, device=q.device)
    parts = []
    for queries in pos.split(64):
        scores = (q[:, queries].transpose(1, 2) @ k.transpose(-1, -2)[:, None]).relu()
        scores = (scores * gate[:, queries].transpose(1, 2)[..., None]).sum(1).float()
        lag = queries[:, None] - pos[None, :]
        scores = scores.masked_fill(lag < 0, -torch.inf).masked_fill(
            (lag >= 0) & (lag < 8), torch.inf
        )
        order = (t - 1 - scores.flip(-1).argsort(descending=True, stable=True))[
            ..., : min(t, 16)
        ]
        parts.append(order.masked_fill(order > queries[None, :, None], -1))
    return torch.cat(parts, dim=1).int()


def sparse(q, k, v, indices):
    if q.is_cuda:
        from overnight.dsa_grad import SparseRead

        if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
            return SparseRead.apply(q, k, v, indices)
        from sparse_read import sparse_read

        return sparse_read(q, k, v, indices)
    from overnight.dsa_long import selected_attention

    return selected_attention(q, k, v, indices)[0]


def attention(indexer, u, q, k, v, cos, sin, phase, offset):
    iq, ik, gate = indexer.project(u.detach(), cos, sin)
    aux = u.new_zeros((), dtype=torch.float32)
    if phase is not None:
        t = u.shape[1]
        stride = max(1, (t + 31) // 32)
        pos = torch.arange(t, device=u.device)
        rows = pos[offset % stride :: stride]
        invalid = pos[None, :] > rows[:, None]
        with torch.no_grad():
            logits = (q[:, :, rows] @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
            target = logits.float().masked_fill(invalid, -torch.inf).softmax(-1).mean(1)
        scores = (iq[:, rows].transpose(1, 2) @ ik.transpose(-2, -1)[:, None]).relu()
        scores = (scores * gate[:, rows].transpose(1, 2)[..., None]).sum(1).float()
        aux = (
            -(target * scores.masked_fill(invalid, -1e9).log_softmax(-1)).sum(-1).mean()
        )
    if phase == "dense":
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        indices = select(iq, ik, gate)
        y = sparse(q, k, v, indices)
    return y, aux
