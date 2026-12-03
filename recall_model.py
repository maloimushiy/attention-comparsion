"""Small causal MQAR models with a shared one-token key shift."""
import torch
from torch import nn
import torch.nn.functional as F

WIDTH, HEADS, LENGTH, VOCAB = 128, 4, 512, 1024
DIM = WIDTH // HEADS


def linear_attention(q, k, v, decay, chunk=32, sharp=False):
    """ELU+1 causal attention. Inter-chunk memory and intra-chunk dot products."""
    b, h, t, d = q.shape
    if t % chunk:
        raise ValueError("chunk size must divide sequence length")
    if sharp:
        # Positive normalized addresses; L2 normalization fixes the temperature scale.
        def features(x):
            unit = F.normalize(x.float(), dim=-1)
            return (4 * d**0.5 * unit).softmax(-1)
        q, k = features(q), features(k)
    else:
        q, k = F.elu(q.float()) + 1, F.elu(k.float()) + 1
    q, k, v = [x.reshape(b, h, t // chunk, chunk, d) for x in (q, k, v)]
    v = F.pad(v, (0, 1), value=1)
    pos = torch.arange(chunk, device=q.device)
    lag = pos[:, None] - pos
    within = ((decay ** lag.clamp_min(0).float()) * (lag >= 0)).to(q.dtype)
    weights = (q @ k.transpose(-2, -1)) * within
    local = weights @ v
    writes = (k * (decay ** (chunk - 1 - pos).float())[..., None]).transpose(-2, -1) @ v
    n = t // chunk
    gap = torch.arange(n, device=q.device)
    gap = gap[:, None] - gap - 1
    carry = ((decay ** (chunk * gap.clamp_min(0)).float()) * (gap >= 0)).to(writes.dtype)
    memory = torch.einsum("ij,bhjdf->bhidf", carry, writes)
    read = local + (q @ memory) * (decay ** (pos + 1).float())[..., None]
    return (read[..., :-1] / read[..., -1:].clamp_min(1e-6)).reshape(b, h, t, d)


class Block(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.norm = nn.LayerNorm(WIDTH)
        self.address = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 2),
                                nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))
        if mode == "dsa":
            self.index_key = nn.Linear(WIDTH, 16, bias=False)
            self.index_query = nn.Linear(WIDTH, 32, bias=False)
            self.gate = nn.Linear(WIDTH, 2)
            with torch.no_grad():
                self.index_query.weight.copy_(self.index_key.weight.repeat(2, 1))
                self.gate.weight.zero_()
                self.gate.bias.fill_(0.5)

    def forward(self, x, warm=False):
        b, t, _ = x.shape
        u = self.norm(x)
        prev = F.pad(u[:, :-1], (0, 0, 1, 0))
        def heads(y):
            return y.reshape(b, t, HEADS, DIM).transpose(1, 2)
        q, k, v = heads(self.address(u)), heads(self.address(prev)), heads(self.value(u))
        aux = x.new_zeros(())
        if self.mode == "dsa":
            # Shared learned top-k across the main attention heads.
            index_q = self.index_query(u).reshape(b, t, 2, 16).transpose(1, 2)
            index_scores = (index_q @ self.index_key(prev).transpose(-1, -2)[:, None]).relu()
            index_scores = (index_scores * self.gate(u).transpose(1, 2)[..., None]).sum(1)
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            index_scores = index_scores.float().masked_fill(future, -1e9)
            scores = (q @ k.transpose(-2, -1)) * DIM ** -0.5
            scores = scores.masked_fill(future, -1e4)
            if self.training:
                target = scores.detach().float().softmax(-1).mean(1)
                aux = -(target * index_scores.log_softmax(-1)).sum(-1).mean()
            if not warm:
                idx = index_scores.topk(min(16, t), dim=-1).indices
                keep = torch.zeros_like(index_scores, dtype=torch.bool).scatter_(-1, idx, True)
                scores = scores.masked_fill(~keep[:, None] | future, -1e4)
            y = scores.softmax(-1) @ v
        else:
            y = linear_attention(q, k, v, 0.99 if self.mode == "decay" else 1.0,
                                 sharp=self.mode == "sharp")
        x = x + self.out(y.transpose(1, 2).reshape(b, t, WIDTH).to(x.dtype))
        return x + self.ff(x), aux


class RecallModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.blocks = nn.ModuleList(Block(mode) for _ in range(2))
        self.norm = nn.LayerNorm(WIDTH)
        self.classifier = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, tokens, positions, warm=False):
        x = self.embed(tokens)
        aux = x.new_zeros(())
        for block in self.blocks:
            x, loss = block(x, warm)
            aux = aux + loss
        row = torch.arange(x.size(0), device=x.device)[:, None]
        return self.classifier(self.norm(x[row, positions])), aux / len(self.blocks)
