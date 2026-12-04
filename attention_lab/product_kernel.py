"""Fused Linear Product decode, без записи внешнего произведения признаков в VRAM.
FP32 state и accumulation; один CTA на (batch, head, value tile).
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _half_phi(x, D:tl.constexpr):
    z=x*(4.*D**.5/tl.maximum(tl.sqrt(tl.sum(x*x,0)),1.e-12))
    z=tl.exp(z-tl.max(z,0))
    return z/tl.sum(z,0)

@tr.jit
def _product(Q,K,V,S,O,U,D:tl.constexpr, HALF:tl.constexpr,F:tl.constexpr,BV:tl.constexpr):
    h=tl.program_id(0); tile=tl.program_id(1)
    i=tl.arange(0,HALF); j=tile*BV+tl.arange(0,BV); f=tl.arange(0,F)
    qa=_half_phi(tl.load(Q+h*D+i).to(tl.float32),HALF)
    qb=_half_phi(tl.load(Q+h*D+HALF+i).to(tl.float32),HALF)
    ka=_half_phi(tl.load(K+h*D+i).to(tl.float32),HALF)
    kb=_half_phi(tl.load(K+h*D+HALF+i).to(tl.float32),HALF)
    q=tl.reshape(qa[:,None]*qb[None,:],(F,)); k=tl.reshape(ka[:,None]*kb[None,:],(F,))
    row=(h*F+f)*(D+1)
    z=tl.load(S+row+D)+k
    v=tl.load(V+h*D+j,j<D,0).to(tl.float32)
    state=tl.load(S+row[:,None]+j[None,:],j[None,:]<D,0)+k[:,None]*v[None,:]
    y=tl.sum(q[:,None]*state,0)/tl.maximum(tl.sum(q*z,0),1.e-6)
    tl.store(O+h*D+j,y,j<D)
    tl.store(U+row[:,None]+j[None,:],state,j[None,:]<D)
    if tile==0:
        tl.store(U+row+D,z)


def product_step(q,k,v,state):
    """[B,H,D], state [B,H,(D/2)^2,D+1]; inference only."""
    if q.ndim!=3 or q.shape!=k.shape or q.shape!=v.shape or not q.is_cuda:
        raise ValueError('Expected matching CUDA [B,H,D] tensors')
    b,h,d=q.shape; f=(d//2)**2
    if d not in (16,32,64) or state.shape!=(b,h,f,d+1) or state.dtype!=torch.float32:
        raise ValueError('Unsupported product state geometry')
    if any(x.device!=q.device for x in (k,v,state)) or q.dtype!=k.dtype or q.dtype!=v.dtype:
        raise ValueError('Expected same device and QKV dtype')
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q,k,v,state)):
        raise ValueError('Inference only')
    q,k,v,state=[x.contiguous() for x in (q,k,v,state)]
    out=torch.empty_like(v); nxt=torch.empty_like(state)
    bv=8 if d==64 else 16
    with torch.cuda.device(q.device):
        _product[(b*h,tr.cdiv(d,bv))](q,k,v,state,out,nxt,d,d//2,f,bv,num_warps=4)
    return out,nxt
