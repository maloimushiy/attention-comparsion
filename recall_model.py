"""Small causal MQAR models with a shared one-token key shift."""
import torch
from torch import nn
import torch.nn.functional as F

WIDTH, HEADS, LENGTH, VOCAB = 128, 4, 512, 1024
SIZES = {"base": (128, 4, 2), "large": (256, 8, 4), "xl": (384, 12, 6)}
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


def window_attention(q, k, v, window=64):
    """Causal sliding window; every query sees at most the last window tokens."""
    b, h, length, d = q.shape
    padding = (-length) % window
    blocks = (length + padding) // window
    queries = F.pad(q, (0, 0, 0, padding)).reshape(b, h, blocks, window, d)

    def halo(x):
        padded = F.pad(x, (0, 0, window - 1, padding))
        return padded.unfold(2, 2 * window - 1, window).transpose(-1, -2)

    i = torch.arange(window, device=q.device)[:, None]
    j = torch.arange(2 * window - 1, device=q.device)
    allowed = (j >= i) & (j < i + window)
    start = torch.arange(blocks, device=q.device)[:, None, None] * window
    allowed = allowed & (start + j >= window - 1)
    scores = (queries @ halo(k).transpose(-2, -1)) * d**-0.5
    output = scores.masked_fill(~allowed, float("-inf")).softmax(-1) @ halo(v)
    return output.reshape(b, h, blocks * window, d)[:, :, :length]


class Block(nn.Module):
    def __init__(self, mode, width=WIDTH, heads=HEADS):
        super().__init__()
        self.mode = mode
        self.sparse_backend = "dense"
        self.prefill_backend = "reference"
        self.heads = heads
        self.dim = width // heads
        self.norm = nn.LayerNorm(width)
        self.address = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                nn.GELU(), nn.Linear(width * 2, width))
        if mode == "dsa":
            self.index_key = nn.Linear(width, 16, bias=False)
            self.index_query = nn.Linear(width, 32, bias=False)
            self.gate = nn.Linear(width, 2)
            with torch.no_grad():
                self.index_query.weight.copy_(self.index_key.weight.repeat(2, 1))
                self.gate.weight.zero_()
                self.gate.bias.fill_(0.5)

    def project(self, x, previous=None):
        b, t, _ = x.shape
        u = self.norm(x)
        prev = (F.pad(u[:, :-1], (0, 0, 1, 0)) if previous is None
                else torch.cat((previous, u[:, :-1]), dim=1))
        def heads(y):
            return y.reshape(b, t, self.heads, self.dim).transpose(1, 2)
        return u, prev, heads(self.address(u)), heads(self.address(prev)), heads(self.value(u))

    def sharp_attention(self, q, k, v):
        if not self.training and self.prefill_backend == "prefix":
            from fast_prefill import sharp_prefill
            return sharp_prefill(q, k, v)
        return linear_attention(q, k, v, 1., sharp=True)

    def finish(self, x, y):
        x = x + self.out(y.transpose(1, 2).reshape_as(x).to(x.dtype))
        return x + self.ff(x)

    def forward(self, x, warm=False):
        b, t, _ = x.shape
        u, prev, q, k, v = self.project(x)
        aux = x.new_zeros(())
        if self.mode == "full":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "dsa":
            # Shared learned top-k across the main attention heads.
            index_q = self.index_query(u).reshape(b, t, 2, 16).transpose(1, 2)
            index_scores = (index_q @ self.index_key(prev).transpose(-1, -2)[:, None]).relu()
            index_scores = (index_scores * self.gate(u).transpose(1, 2)[..., None]).sum(1)
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            index_scores = index_scores.float().masked_fill(future, -1e9)
            if not self.training and not warm and self.sparse_backend == "triton":
                from sparse_read import sparse_read
                indices = index_scores.topk(min(16, t), dim=-1).indices
                y = sparse_read(q, k, v, indices)
            else:
                scores = (q @ k.transpose(-2, -1)) * self.dim ** -0.5
                scores = scores.masked_fill(future, -1e4)
                if self.training:
                    target = scores.detach().float().softmax(-1).mean(1)
                    aux = -(target * index_scores.log_softmax(-1)).sum(-1).mean()
                if not warm:
                    idx = index_scores.topk(min(16, t), dim=-1).indices
                    keep = torch.zeros_like(index_scores, dtype=torch.bool).scatter_(-1, idx, True)
                    scores = scores.masked_fill(~keep[:, None] | future, -1e4)
                y = scores.softmax(-1) @ v
        elif self.mode == "window":
            y = window_attention(q, k, v)
        elif self.mode == "hybrid":
            local = max(1, self.heads // 4)
            short = window_attention(q[:, :local], k[:, :local], v[:, :local])
            long = self.sharp_attention(q[:, local:], k[:, local:], v[:, local:])
            y = torch.cat((short, long), dim=1)
        elif self.mode == "sharp":
            y = self.sharp_attention(q, k, v)
        else:
            y = linear_attention(q, k, v, 0.99 if self.mode == "decay" else 1.0)
        return self.finish(x, y), aux


class RecallModel(nn.Module):
    def __init__(self, mode, width=WIDTH, heads=HEADS, layers=2):
        super().__init__()
        if heads < 1 or width < 1 or width % heads or layers < 1 or (mode == "hybrid" and heads < 2):
            raise ValueError("Invalid head count, width or depth")
        if mode not in {"linear", "decay", "dsa", "sharp", "window", "hybrid"}:
            raise ValueError(f"Unknown attention mode: {mode}")
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(mode, width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, VOCAB, bias=False)

    @torch.inference_mode()
    def decode(self, tokens, cache=None):
        """Decode 1..32 known tokens, returning all logits and reusable per-layer state."""
        from linear_decode import triton_chunk

        if self.training or self.blocks[0].mode not in {"linear", "decay", "sharp"}:
            raise ValueError("decode requires a linear-attention model in eval mode")
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= 32 or not tokens.is_cuda:
            raise ValueError("expected CUDA token IDs [batch, 1..32]")
        if cache is not None and len(cache) != len(self.blocks):
            raise ValueError("expected one cache entry per layer")
        x = self.embed(tokens)
        next_cache = []
        for i, block in enumerate(self.blocks):
            if cache is None:
                previous = None
                state = torch.zeros(x.size(0), block.heads, block.dim, block.dim + 1, device=x.device)
            else:
                previous, state = cache[i]
            u, _, q, k, v = block.project(x, previous)
            q, k, v = (z.permute(2, 0, 1, 3).float().contiguous() for z in (q, k, v))
            y, state = triton_chunk(q, k, v, state, decay=0.99 if block.mode == "decay" else 1.0,
                                    sharp=block.mode == "sharp")
            x = block.finish(x, y.permute(1, 2, 0, 3))
            next_cache.append((u[:, -1:].clone(), state))
        return self.classifier(self.norm(x)), next_cache

    def forward(self, tokens, positions, warm=False):
        x = self.embed(tokens)
        aux = x.new_zeros(())
        for block in self.blocks:
            x, loss = block(x, warm)
            aux = aux + loss
        row = torch.arange(x.size(0), device=x.device)[:, None]
        return self.classifier(self.norm(x[row, positions])), aux / len(self.blocks)
