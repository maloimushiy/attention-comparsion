"""One query per sequence using the same top-k reduction as DSA prefill."""
import torch
import triton
import triton.language as tl

try:
    from .dsa_selector import _merge, _top_tile
except ImportError:
    from dsa_selector import _merge, _top_tile


@triton.jit
def _last_tiles(Q, K, G, Partial, Pos, CAP: tl.constexpr, NT: tl.constexpr,
                SQ: tl.constexpr, SK: tl.constexpr, SG: tl.constexpr,
                BQ: tl.constexpr, BK: tl.constexpr, R: tl.constexpr,
                DEVICE_POSITION: tl.constexpr = False):
    tile, batch = tl.program_id(0), tl.program_id(1)
    if DEVICE_POSITION:
        Pos = tl.load(Pos).to(tl.int32)
    qi = tl.full((BQ,), Pos, tl.int32)
    ki = tile * BK + tl.arange(0, BK)
    if tile * BK <= Pos:
        winners = _top_tile(Q, K, G, batch, qi, ki, tl.arange(0, 16), CAP,
                            SQ, SK, SG, BQ, BK, R, 8)
    else:
        winners = tl.full((BQ, R), -2147483648, tl.int32)
    # The tensor-core dot repeats the single query in all rows.
    rows = tl.arange(0, BQ)
    cols = tl.arange(0, R)
    out = Partial + (batch * NT + tile) * R + (rows[:, None] * 0 + cols[None, :])
    tl.store(out, winners, mask=rows[:, None] == 0)


def select_last(query, keys, gate, position):
    """Select up to sixteen causal keys in an allocated [batch, capacity, 16] cache."""
    if not 0 <= position < keys.size(1):
        raise ValueError("Invalid cached position")
    return _select_last(query, keys, gate, position, False)


def _select_last(query, keys, gate, position, device_position):
    # For graph replay the caller checks each step against capacity on the host.
    b, cap, d = keys.shape
    if d != 16 or query.shape != (b, 1, 2, 16) or gate.shape != (b, 1, 2):
        raise ValueError("Invalid cached lightning-indexer shapes")
    if not 1 <= cap:
        raise ValueError("Invalid cached position or capacity")
    if not keys.is_cuda or any(x.device != keys.device or x.dtype != torch.bfloat16
                               for x in (keys, query, gate)):
        raise ValueError("Expected BF16 tensors on one CUDA device")
    if cap > 32768:
        # Вне диапазона 15-битной упаковки используем точный индексатор.
        # position может быть scalar CUDA Tensor (CUDA Graph); host sync не нужен.
        with torch.autocast(keys.device.type, enabled=False):
            raw=(torch.einsum('bqhd,bkd->bhqk', query.float(),keys.float()).relu()*gate.float().transpose(1,2).unsqueeze(-1)).sum(1)[:,0]
        j=torch.arange(cap,device=keys.device)
        allowed=j<=position
        ranked=raw.masked_fill(~allowed,-torch.inf).masked_fill(allowed & (j>position-8),torch.inf)
        threshold=ranked.topk(16,dim=-1).values[:,-1:]
        above=ranked>threshold; equal=(ranked==threshold)&allowed
        chosen=above | (equal & (equal.flip(-1).cumsum(-1).flip(-1)<=16-above.sum(-1,keepdim=True)))
        return j.expand_as(ranked).masked_fill(~chosen,-1).topk(16,dim=-1).values.int()
    nt = triton.cdiv(cap, 128)
    partial = torch.empty((b, nt, 16), device=keys.device, dtype=torch.int32)
    out = torch.empty((b, 16), device=keys.device, dtype=torch.int32)
    # Broadcast the single query along position, preserving the original head strides.
    sq = (query.stride(0), 0, query.stride(2), query.stride(3))
    sg = (gate.stride(0), 0, gate.stride(2))
    with torch.cuda.device(keys.device):
        _last_tiles[(nt, b)](query, keys, gate, partial, position, cap, nt, sq,
                             keys.stride(), sg, 16, 128, 16, device_position, num_warps=4)
        _merge[(b,)](partial, out, nt, 16, triton.next_power_of_2(nt * 16), num_warps=4)
    return out
