"""Inference-only tiled two-head lightning indexer for the project's DSA character models."""

import torch
import triton
import triton.language as tl


@triton.jit
def _top_tile(
    Q,
    K,
    G,
    b,
    qi,
    ki,
    d,
    T: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SG: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    RECENT: tl.constexpr,
):
    key = tl.load(
        K + b * SK[0] + ki[:, None] * SK[1] + d[None, :] * SK[2], ki[:, None] < T, 0
    )
    score = tl.full((BQ, BK), 0, tl.float32)
    for h in tl.static_range(2):
        query = tl.load(
            Q + b * SQ[0] + qi[:, None] * SQ[1] + h * SQ[2] + d[None, :] * SQ[3],
            qi[:, None] < T,
            0,
        )
        gate = tl.load(G + b * SG[0] + qi * SG[1] + h * SG[2], qi < T, 0).to(tl.float32)
        dot = tl.dot(query, tl.trans(key)).to(tl.bfloat16).to(tl.float32)
        score += (tl.maximum(dot, 0.0) * gate[:, None]).to(tl.bfloat16).to(tl.float32)
    # Pack ordered signed BF16 bits and a position into an int32.
    # Ties choose the most recent key. Score bits dominate all position bits.
    s = score.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    ordered = tl.where(s < 0, s ^ 32767, s)
    packed = (ordered << 15) | ki[None, :]
    if RECENT:
        recent = ki[None, :] > qi[:, None] - RECENT
        packed = tl.where(recent, (1 << 30) | ki[None, :], packed)
    packed = tl.where(
        (ki[None, :] <= qi[:, None]) & (ki[None, :] < T), packed, -2147483648
    )
    return tl.topk(packed, R)


@triton.jit
def _tile(
    Q,
    K,
    G,
    Partial,
    T: tl.constexpr,
    NT: tl.constexpr,
    QSTART: tl.constexpr,
    QCOUNT: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SG: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    RECENT: tl.constexpr,
):
    tile_q, tile_k, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    local_q = tile_q * BQ + tl.arange(0, BQ)
    qi = QSTART + local_q
    ki = tile_k * BK + tl.arange(0, BK)
    if tile_k * BK < QSTART + (tile_q + 1) * BQ:
        winners = _top_tile(
            Q, K, G, b, qi, ki, tl.arange(0, 16), T, SQ, SK, SG, BQ, BK, R, RECENT
        )
    else:
        winners = tl.full((BQ, R), -2147483648, tl.int32)
    ri = tl.arange(0, R)
    tl.store(
        Partial + ((b * QCOUNT + local_q[:, None]) * NT + tile_k) * R + ri[None, :],
        winners,
        local_q[:, None] < QCOUNT,
    )


@triton.jit
def _merge(Partial, Out, NT: tl.constexpr, R: tl.constexpr, SLOTS: tl.constexpr):
    q = tl.program_id(0)
    lane = tl.arange(0, SLOTS)
    candidates = tl.load(Partial + q * NT * R + lane, lane < NT * R, -2147483648)
    winners = tl.topk(candidates, R)
    idx = tl.where(winners == -2147483648, -1, winners & 32767)
    tl.store(Out + q * R + tl.arange(0, R), idx)


def tiled_select(q, k, gate, recent=0):
    """Select up to 16 causal entries. Inputs [B,T,2,16], [B,T,16], [B,T,2] in BF16."""
    if not 0 <= recent <= 16:
        raise ValueError("recent must be between zero and 16")
    if q.ndim != 4 or q.shape[2:] != (2, 16):
        raise ValueError("expected two indexer heads with 16 channels")
    b, t = q.shape[:2]
    if not b or not 1 <= t or k.shape != (b, t, 16) or gate.shape != (b, t, 2):
        raise ValueError("invalid indexer shape or sequence length")
    if not q.is_cuda or any(
        x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, gate)
    ):
        raise ValueError("expected BF16 activations on one CUDA device")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, gate)):
        raise ValueError("inference-only indexer")
    if t > 32768:
        # Не используем 15-битную упаковку индекса за пределами её диапазона.
        from attention_lab.sparse import select
        parts = []
        for start in range(0,t,64):
            end=min(t,start+64)
            idx,_,_=select(q[:,start:end],k[:,:end],gate[:,start:end],start,16,recent)
            parts.append(idx.int())
        return torch.cat(parts,dim=1)
    bq,bk,r=16,128,16
    parts=[]
    # Вместо B*T*NT*R выделяем не более B*256*NT*R за раз.
    with torch.cuda.device(q.device):
        for start in range(0,t,256):
            count=min(256,t-start)
            nt=triton.cdiv(start+count,bk)
            partial=torch.empty((b,count,nt,r),device=q.device,dtype=torch.int32)
            out=torch.empty((b,count,r),device=q.device,dtype=torch.int32)
            _tile[(triton.cdiv(count,bq),nt,b)](q,k,gate,partial,t,nt,start,count,q.stride(),k.stride(),gate.stride(),bq,bk,r,recent,num_warps=4)
            _merge[(b*count,)](partial,out,nt,r,triton.next_power_of_2(nt*r),num_warps=4)
            parts.append(out)
    return torch.cat(parts,dim=1)


def fast_forward(self, x, warm=False):
    from sparse_read import sparse_read

    if self.training or warm:
        raise ValueError("tiled DSA is for sparse inference")
    u, prev, q, k, v = self.project(x)
    b, t, _ = u.shape
    idx = tiled_select(
        self.index_query(u).reshape(b, t, 2, 16), self.index_key(prev), self.gate(u)
    )
    y = sparse_read(q, k, v, idx)
    return self.finish(x, y), x.new_zeros(())
