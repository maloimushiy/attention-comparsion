"""Точный causal DSA top-k с ограниченной рабочей памятью.
Индексатор всё ещё O(T²) по вычислениям; не заявляем линейную сложность.
"""
import torch
from torch.utils.checkpoint import checkpoint


def select(iq, ik, gate, offset=0, topk=16, recent=0):
    # iq [B,Q,2,D], ik [B,K,D], gate [B,Q,2]
    with torch.autocast(iq.device.type, enabled=False):
        scores = (torch.einsum('bqhd,bkd->bhqk', iq.float(), ik.float()).relu()*gate.float().transpose(1,2).unsqueeze(-1)).sum(1)
    p = torch.arange(iq.shape[1],device=iq.device)+offset
    j = torch.arange(ik.shape[1],device=iq.device)
    allowed = j[None,:] <= p[:,None]
    ranked = scores.masked_fill(~allowed, -torch.inf)
    if recent:
        ranked = ranked.masked_fill(allowed & (j[None,:]>p[:,None]-recent), torch.inf)
    # У topk порядок равных элементов не гарантирован и зависит от длины KV.
    # Выбираем более поздние ключи при равенстве на пороге — как tiled selector.
    count=min(topk,ik.shape[1]); threshold=ranked.topk(count,dim=-1).values[...,-1:]
    above=ranked>threshold; equal=(ranked==threshold)&allowed
    remaining=count-above.sum(-1,keepdim=True)
    chosen=above | (equal & (equal.flip(-1).cumsum(-1).flip(-1)<=remaining))
    positions=j.expand_as(ranked).masked_fill(~chosen,-1)
    idx=positions.topk(count,dim=-1).values
    return idx, scores, allowed


def sparse_values(q,k,v,idx):
    # q [B,H,Q,D], k/v [B,H,K,D], idx [B,Q,R]
    b,h,t,d=q.shape
    safe=idx.clamp_min(0); batch=torch.arange(b,device=q.device)[:,None,None]
    keys=k.transpose(1,2)[batch,safe].permute(0,3,1,2,4)
    vals=v.transpose(1,2)[batch,safe].permute(0,3,1,2,4)
    logits=(q.float().unsqueeze(-2)*keys.float()).sum(-1)*d**-.5
    valid=idx[:,None]>=0
    logits=logits.masked_fill(~valid,-torch.inf)
    logits=torch.where(valid.any(-1,keepdim=True),logits,0.)
    w=logits.softmax(-1).masked_fill(~valid,0.)
    return (w.unsqueeze(-1)*vals.float()).sum(-2).to(v.dtype)


def dsa_attention(q,k,v,iq,ik,gate,topk=16,block=64,warm=False,training=False,offset=0,recent=0):
    if not 0<=recent<=topk or topk<1 or block<1 or offset<0 or offset+q.shape[2]>k.shape[2]:
        raise ValueError('Invalid DSA geometry')
    outputs=[]; losses=[]
    for start in range(0,q.shape[2],block):
        end=min(start+block,q.shape[2]); limit=offset+end
        def run(qb,kb,vb,ib,jb,gb, pos=offset+start):
            idx, raw, allowed=select(ib,jb,gb,pos,topk,recent)
            aux=qb.new_zeros((),dtype=torch.float32)
            if training or warm:
                dense=(qb.float()@kb.float().transpose(-1,-2))*qb.shape[-1]**-.5
                dense=dense.masked_fill(~allowed,-torch.inf)
                probs=dense.softmax(-1)
                if training:
                    logp=raw.masked_fill(~allowed,-torch.inf).log_softmax(-1).masked_fill(~allowed,0.)
                    aux=-(probs.detach().mean(1)*logp).sum()
                if warm:
                    return (probs@vb.float()).to(vb.dtype),aux
            return sparse_values(qb,kb,vb,idx),aux
        args=(q[:,:,start:end],k[:,:,:limit],v[:,:,:limit],iq[:,start:end],ik[:,:limit],gate[:,start:end])
        y,l=checkpoint(run,*args,use_reentrant=False) if training and torch.is_grad_enabled() else run(*args)
        outputs.append(y); losses.append(l)
    return torch.cat(outputs,2),sum(losses)/(q.shape[0]*q.shape[2])
