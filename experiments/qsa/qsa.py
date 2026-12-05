"""Qwen Sparse Attention (QSA) in the repository MQAR model, next to the repository DSA.

QSA (arXiv 2608.30320, §2.1.2) scores micro-blocks of r keys with a lightweight MQA indexer:

    q_i^h = RMSNorm(W_Q^h x_i),   k̄_b = RMSNorm(mean(W_K x_{br}, ..., W_K x_{br+r-1}))
    I_ib  = Σ_h ReLU(<q_i^h, k̄_b>)   for fully observed blocks (br + r - 1 <= i)

The top-k blocks are expanded to their tokens; the tail of the query's own incomplete block
{r⌊(i+1)/r⌋, ..., i} is always read. One selection per query is shared by all heads.
The indexer learns by KL to the head-averaged attention, max-pooled within each block:
over all complete blocks while attention is dense, over the selected blocks afterwards.
"""
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from recall_model import VOCAB, Block  # noqa: E402

NEG = -1e9  # finite "minus infinity" for indexer scores: keeps log-softmax and its gradient finite


def eligible_blocks(t, r, device=None):
    """[t, nb] True where block b is fully observed by query i."""
    last = torch.arange(t // r, device=device) * r + r - 1
    return last[None] <= torch.arange(t, device=device)[:, None]


def tail_mask(t, r, device=None):
    """[t, t] True for keys of the query's own incomplete block."""
    i = torch.arange(t, device=device)[:, None]
    j = torch.arange(t, device=device)
    return (j >= (i + 1) // r * r) & (j <= i)


def select_blocks(scores, k):
    """Top-k blocks per query from [b, t, nb] scores; invalid where fewer than k are complete."""
    top = scores.topk(min(k, scores.size(-1)), dim=-1)
    return top.indices, top.values > NEG / 2


def block_keep(idx, valid, nb):
    keep = torch.zeros(*idx.shape[:-1], nb, dtype=torch.bool, device=idx.device)
    return keep.scatter_(-1, idx, valid)


def token_mask(idx, valid, t, r):
    """[b, t, t] keys read by each query: expanded selected blocks plus the tail."""
    nb = t // r
    tokens = block_keep(idx, valid, nb).repeat_interleave(r, -1)
    return F.pad(tokens, (0, t - nb * r), value=False) | tail_mask(t, r, idx.device)


def gather_index(idx, valid, t, r):
    """Key positions [b, t, k·r + r - 1] read by each query and their validity."""
    b = idx.size(0)
    tokens = (idx[..., None] * r + torch.arange(r, device=idx.device)).flatten(-2)
    ok = valid[..., None].expand(*valid.shape, r).flatten(-2)
    i = torch.arange(t, device=idx.device)[:, None]
    tail = (i + 1) // r * r + torch.arange(r - 1, device=idx.device)
    tokens = torch.cat((tokens, tail.clamp_max(t - 1).expand(b, -1, -1)), -1)
    return tokens, torch.cat((ok, (tail <= i).expand(b, -1, -1)), -1)


def gather_attention(q, k, v, tokens, ok):
    """Attention over gathered keys only, O(t · n) memory; softmax in at least FP32."""
    b, h, t, d = q.shape
    n = tokens.size(-1)
    flat = tokens.reshape(b, 1, t * n, 1).expand(b, h, t * n, d)
    kk = k.gather(2, flat).view(b, h, t, n, d)
    vv = v.gather(2, flat).view(b, h, t, n, d)
    scores = (q.unsqueeze(-2) @ kk.transpose(-1, -2)).squeeze(-2) * d ** -0.5
    probs = scores.to(torch.promote_types(scores.dtype, torch.float32))
    probs = probs.masked_fill(~ok[:, None], float("-inf")).softmax(-1).to(v.dtype)
    return (probs.unsqueeze(-2) @ vv).squeeze(-2)


def block_kl(target, index, r, selected=None):
    """Mean over queries of KL(pooled teacher ‖ softmax(indexer)) over complete (or selected) blocks.

    target: [b, t, t] head-averaged causal attention, detached. index: [b, t, nb] with NEG on
    blocks that are not complete.
    """
    b, t, nb = index.shape
    pooled = target[..., :nb * r].reshape(b, t, nb, r).amax(-1)
    allowed = eligible_blocks(t, r, index.device).expand(b, -1, -1)
    if selected is not None:
        allowed = allowed & block_keep(*selected, nb)
    p = pooled.masked_fill(~allowed, 0)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
    log_q = index.masked_fill(~allowed, NEG).log_softmax(-1)
    kl = (torch.xlogy(p, p) - p * log_q).sum(-1)
    rows = allowed.any(-1)
    return (kl * rows).sum() / rows.sum().clamp_min(1)


class QSABlock(Block):
    """recall_model.Block (shared address, one-token key shift) with QSA instead of full attention."""

    def __init__(self, width=128, heads=4, block=4, k=4, index_heads=4, index_dim=16, kl="selected"):
        super().__init__("qsa", width, heads)
        if kl not in {"selected", "full"}:
            raise ValueError(kl)
        self.r, self.k, self.index_heads, self.index_dim, self.kl = block, k, index_heads, index_dim, kl
        self.index_query = nn.Linear(width, index_heads * index_dim, bias=False)
        self.index_key = nn.Linear(width, index_dim, bias=False)
        self.query_norm = nn.RMSNorm(index_dim)
        self.key_norm = nn.RMSNorm(index_dim)
        with torch.no_grad():  # same start as the repository DSA: every query head copies the key map
            self.index_query.weight.copy_(self.index_key.weight.repeat(index_heads, 1))
        self.sparse_backend = "reference"
        self.selection = None  # (indices, valid) of the last forward, for diagnostics

    def index(self, u, prev):
        """Indexer scores [b, t, nb]; NEG on blocks that are not complete."""
        b, t, _ = u.shape
        r, nb = self.r, t // self.r
        q = self.query_norm(self.index_query(u).float().view(b, t, self.index_heads, self.index_dim))
        key = self.index_key(prev[:, :nb * r]).float().view(b, nb, r, self.index_dim).mean(2)
        key = self.key_norm(key)  # pooling and RMSNorm in FP32
        scores = (q.transpose(1, 2) @ key.transpose(-1, -2)[:, None]).relu().sum(1).float()
        return scores.masked_fill(~eligible_blocks(t, r, u.device), NEG)

    def forward(self, x, warm=False):
        b, t, _ = x.shape
        u, prev, q, k, v = self.project(x)
        index = self.index(u, prev)
        idx, valid = select_blocks(index, self.k)
        self.selection = (idx, valid)
        aux = x.new_zeros(())
        if not self.training and not warm and self.sparse_backend == "gather":
            y = gather_attention(q, k, v, *gather_index(idx, valid, t, self.r))
        else:
            scores = (q @ k.transpose(-2, -1)) * self.dim ** -0.5
            causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            if self.training:
                target = scores.detach().float().masked_fill(~causal, float("-inf")).softmax(-1).mean(1)
                sparse_kl = not warm and self.kl == "selected"
                aux = block_kl(target, index, self.r, (idx, valid) if sparse_kl else None)
            allowed = causal if warm else token_mask(idx, valid, t, self.r)[:, None]
            y = scores.masked_fill(~allowed, float("-inf")).softmax(-1).to(v.dtype) @ v
        return self.finish(x, y), aux


class SparseRecallModel(nn.Module):
    """recall_model.RecallModel with full, DSA or QSA blocks; same module order, same init."""

    def __init__(self, kind, width=128, heads=4, layers=2, block=4, k=4, kl="selected", index_dim=16):
        super().__init__()
        if kind not in {"full", "dsa", "qsa"}:
            raise ValueError(kind)
        self.kind = kind
        self.embed = nn.Embedding(VOCAB, width)
        if kind == "qsa":
            blocks = (QSABlock(width, heads, block, k, index_dim=index_dim, kl=kl) for _ in range(layers))
        else:
            blocks = (Block(kind, width, heads) for _ in range(layers))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, VOCAB, bias=False)

    def forward(self, tokens, positions, warm=False):
        x = self.embed(tokens)
        aux = x.new_zeros(())
        for block in self.blocks:
            x, loss = block(x, warm)
            aux = aux + loss
        row = torch.arange(x.size(0), device=x.device)[:, None]
        return self.classifier(self.norm(x[row, positions])), aux / len(self.blocks)


def dsa_selection(block, x, k=16):
    """Top-k token indices [b, t, k] the repository DSA block selects for input x (as in Block.forward)."""
    b, t, _ = x.shape
    u, prev, *_ = block.project(x)
    index_q = block.index_query(u).reshape(b, t, 2, 16).transpose(1, 2)
    scores = (index_q @ block.index_key(prev).transpose(-1, -2)[:, None]).relu()
    scores = (scores * block.gate(u).transpose(1, 2)[..., None]).sum(1)
    future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
    return scores.float().masked_fill(future, -1e9).topk(min(k, t), dim=-1).indices


@torch.no_grad()
def readable(model, tokens, positions, values, warm=False):
    """Per layer, whether the key at position `values` is in the set each query at `positions` reads.

    Returns a bool tensor [layers, b, queries]. Full attention reads everything.
    """
    x = model.embed(tokens)
    t = tokens.size(1)
    out = []
    for block in model.blocks:
        if model.kind == "full" or warm:
            hit = torch.ones_like(positions, dtype=torch.bool)
        elif model.kind == "dsa":
            idx = dsa_selection(block, x)
            hit = (idx.gather(1, positions[..., None].expand(-1, -1, idx.size(-1))) == values[..., None]).any(-1)
            hit &= values <= positions
        else:
            u, prev, *_ = block.project(x)
            idx, valid = select_blocks(block.index(u, prev), block.k)
            r = block.r
            keep = block_keep(idx, valid, t // r)                      # [b, t, nb]
            rows = keep.gather(1, positions[..., None].expand(-1, -1, keep.size(-1)))
            in_block = (values // r < t // r) & rows.gather(-1, (values // r).clamp_max(t // r - 1)[..., None]).squeeze(-1)
            in_tail = (values >= (positions + 1) // r * r) & (values <= positions)
            hit = in_block | in_tail
        out.append(hit)
        x, _ = block(x, warm)
    return torch.stack(out)
