"""Общий интерфейс train / prefill / step с явно указанным backend."""
from dataclasses import dataclass
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F
from .linear import features, positive_attention
from .sparse import dsa_attention

ARCHITECTURES = ('full','gqa','mqa','window','linear','decay','sharp','product','dsa','gdn','gdn2','kda','mamba3')
OFFICIAL = ('gdn','gdn2','kda','mamba3')
POSITIVE = ('linear','decay','sharp','product')

@dataclass(frozen=True)
class Config:
    arch: str
    width: int = 128
    heads: int = 4
    layers: int = 2
    head_dim: int = 32
    kv_heads: int = 2
    window: int = 64
    state_dim: int = 32
    vocab: int = 1024
    mqar_hint: bool = False
    sdpa_backend: str = 'auto'
    product_backend: str = 'triton'
    mamba_backend: str = 'portable'
    def __post_init__(self):
        if self.arch not in ARCHITECTURES or min(self.width,self.heads,self.layers,self.head_dim,self.kv_heads,self.window,self.state_dim)<1 or self.head_dim%2:
            raise ValueError('Invalid model configuration')
        if self.arch=='gqa' and self.heads%self.kv_heads:
            raise ValueError('heads must be divisible by kv_heads')
        if self.mqar_hint and self.arch in OFFICIAL+('gqa','mqa'):
            raise ValueError('MQAR hint is not supported by this architecture; use no hint for fair comparisons')
        if self.mamba_backend not in ('portable','official'): raise ValueError('Unknown Mamba backend')
        if self.sdpa_backend not in ('auto','flash','math') or self.product_backend not in ('torch','triton'):
            raise ValueError('Unknown backend')


def state_bytes(obj):
    """Выделенные байты тензоров состояния, без двойного подсчёта общего storage."""
    seen=set()
    def walk(x):
        if isinstance(x,torch.Tensor):
            storage=x.untyped_storage(); ident=(str(x.device),storage.data_ptr())
            if ident in seen: return 0
            seen.add(ident); return storage.nbytes()
        if isinstance(x,dict): return sum(walk(v) for v in x.values())
        if isinstance(x,(tuple,list)): return sum(walk(v) for v in x)
        if hasattr(x,'key_value_memory_dict'): return walk(x.key_value_memory_dict)
        if hasattr(x,'to_legacy_cache'): return walk(x.to_legacy_cache())
        return 0
    return walk(obj)


def rope(x,offset):
    t,d=x.shape[-2:]; p=torch.arange(offset,offset+t,device=x.device,dtype=torch.float32)
    inv=10000**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    a=p[:,None]*inv; cos=a.cos().to(x.dtype); sin=a.sin().to(x.dtype)
    e,o=x[...,::2],x[...,1::2]
    return torch.stack((e*cos-o*sin,e*sin+o*cos),-1).flatten(-2)


def sdpa(q,k,v,backend='auto',causal=False,mask=None):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    ctx=nullcontext() if backend=='auto' else sdpa_kernel(SDPBackend.FLASH_ATTENTION if backend=='flash' else SDPBackend.MATH)
    with ctx:
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,enable_gqa=q.shape[1]!=k.shape[1])


class DotOrLinear(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; h,d=c.heads,c.head_dim
        self.kh=c.kv_heads if c.arch=='gqa' else 1 if c.arch=='mqa' else h
        self.q=nn.Linear(c.width,h*d,bias=False)
        self.k=None if c.mqar_hint else nn.Linear(c.width,self.kh*d,bias=False)
        self.v=nn.Linear(c.width,self.kh*d,bias=False)
        self.out=nn.Linear(h*d,c.width,bias=False)
        if c.arch=='dsa':
            self.iq=nn.Linear(c.width,32,bias=False); self.ik=nn.Linear(c.width,16,bias=False); self.gate=nn.Linear(c.width,2)
            nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias,.5)
    def project(self,x,cache,offset):
        c=self.c; b,t,_=x.shape
        prev=x
        if c.mqar_hint:
            previous=cache['prev'] if cache is not None and 'prev' in cache else x.new_zeros(b,1,c.width)
            prev=torch.cat((previous,x[:,:-1]),1)
        def split(z,h): return z.reshape(b,t,h,c.head_dim).transpose(1,2)
        q,k,v=split(self.q(x),c.heads),split(self.q(prev) if c.mqar_hint else self.k(x),self.kh),split(self.v(x),self.kh)
        if not c.mqar_hint and c.arch not in POSITIVE:
            q,k=rope(q,offset),rope(k,offset)
        return prev,q,k,v
    def forward(self,x,cache=None,use_cache=False,offset=0,capacity=None,warm=False):
        c=self.c; b,t,_=x.shape; prev,q,k,v=self.project(x,cache,offset); aux=x.new_zeros((),dtype=torch.float32)
        nxt={}
        if c.arch in POSITIVE:
            old=None if cache is None else cache['state']
            if c.arch=='product' and use_cache and t==1 and old is not None and q.is_cuda and c.product_backend=='triton' and c.head_dim in (16,32,64):
                from .product_kernel import product_step
                y,s=product_step(q[:,:,0],k[:,:,0],v[:,:,0],old); y=y.unsqueeze(2)
            else:
                y,s=positive_attention(features(q,c.arch),features(k,c.arch),v,.99 if c.arch=='decay' else 1.,initial=old,return_state=True)
            if use_cache: nxt['state']=s
        else:
            # Предварительно выделяем KV; на decode отсутствует копирование всей истории.
            if use_cache and c.arch!='window':
                if cache is None:
                    cap=capacity or t
                    if cap<t: raise ValueError('Cache capacity too small')
                    K=k.new_empty(b,self.kh,cap,c.head_dim); V=v.new_empty(b,self.kh,cap,c.head_dim)
                else: K,V=cache['k'],cache['v']
                if offset+t>K.shape[2]: raise ValueError('Cache capacity exceeded')
                K[:,:,offset:offset+t].copy_(k); V[:,:,offset:offset+t].copy_(v)
                k,v=K[:,:,:offset+t],V[:,:,:offset+t]; nxt.update(k=K,v=V)
            elif cache is not None:
                k,v=torch.cat((cache['k'],k),2),torch.cat((cache['v'],v),2)
            if c.arch=='dsa':
                iq=self.iq(x.detach()).reshape(b,t,2,16); ik=self.ik(prev.detach()); gate=self.gate(x.detach())
                if use_cache:
                    IK=ik.new_empty(b,capacity or t,16) if cache is None else cache['ik']
                    IK[:,offset:offset+t].copy_(ik); ik=IK[:,:offset+t]; nxt['ik']=IK
                y,aux=dsa_attention(q,k,v,iq,ik,gate,training=self.training,warm=warm,offset=offset)
            elif c.arch=='window':
                if cache is None and not use_cache:
                    from recall_model import window_attention
                    y=window_attention(q,k,v,c.window)
                else:
                    # Локальные блоки ограничивают память prefill; при decode берём последний W.
                    from recall_model import window_attention
                    if cache is None: y=window_attention(q,k,v,c.window)
                    elif t==1: y=sdpa(q,k[:,:,-c.window:],v[:,:,-c.window:],c.sdpa_backend)
                    else:
                        j=torch.arange(k.shape[2],device=x.device); p=j[-t:]
                        y=sdpa(q,k,v,'auto',mask=(j[None,:]<=p[:,None])&(j[None,:]>p[:,None]-c.window))
                if use_cache: nxt.update(k=k[:,:,-c.window:].clone(),v=v[:,:,-c.window:].clone())
            else:
                if cache is None: y=sdpa(q,k,v,c.sdpa_backend,causal=True)
                elif t==1: y=sdpa(q,k,v,c.sdpa_backend)
                else:
                    j=torch.arange(k.shape[2],device=x.device); p=torch.arange(offset,offset+t,device=x.device)
                    y=sdpa(q,k,v,'auto',mask=j[None,:]<=p[:,None])
        if c.mqar_hint and use_cache: nxt['prev']=x[:,-1:].clone()
        return self.out(y.transpose(1,2).reshape(b,t,-1).to(x.dtype)),nxt,aux


class OfficialMixer(nn.Module):
    """Не подменяем отсутствующий официальный backend другим алгоритмом."""
    def __init__(self,c):
        super().__init__(); self.c=c
        if c.arch=='mamba3':
            from mamba_ssm.modules.mamba3 import Mamba3
            self.layer=Mamba3(d_model=c.width,d_state=c.state_dim,headdim=c.head_dim,expand=2,layer_idx=0,is_mimo=False)
        else:
            if c.arch=='gdn': from fla.layers.gated_deltanet import GatedDeltaNet as Layer
            elif c.arch=='gdn2': from fla.layers.gdn2 import GatedDeltaNet2 as Layer
            else: from fla.layers.kda import KimiDeltaAttention as Layer
            self.layer=Layer(hidden_size=c.width,head_dim=c.head_dim,num_heads=c.heads,expand_v=c.state_dim/c.head_dim,layer_idx=0,mode='chunk')
    def forward(self,x,cache=None,use_cache=False,offset=0,capacity=None,warm=False):
        if self.c.arch=='mamba3':
            if use_cache:
                from mamba_ssm.utils.generation import InferenceParams
                if cache is None: cache=InferenceParams(max_seqlen=capacity or x.shape[1],max_batch_size=x.shape[0])
                cache.seqlen_offset=offset
                if offset and x.shape[1]!=1: raise ValueError('Mamba-3 step expects one token')
            y=self.layer(x,inference_params=cache if use_cache else None)
        else:
            if use_cache and cache is None:
                from fla.models.cache_utils import Cache
                cache=Cache()
            y,_,cache=self.layer(x,past_key_values=cache,use_cache=use_cache)
        return y,cache,x.new_zeros((),dtype=torch.float32)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.norm=nn.RMSNorm(c.width)
        if c.arch=='mamba3' and c.mamba_backend=='portable':
            from .mamba_portable import PortableMamba3
            self.mixer=PortableMamba3(c)
        else: self.mixer=OfficialMixer(c) if c.arch in OFFICIAL else DotOrLinear(c)
        self.ffnorm=nn.RMSNorm(c.width); self.ff=nn.Linear(c.width,4*c.width,bias=False); self.down=nn.Linear(2*c.width,c.width,bias=False)
    def forward(self,x,**kw):
        y,cache,aux=self.mixer(self.norm(x),**kw); x=x+y
        a,b=self.ff(self.ffnorm(x)).chunk(2,-1)
        return x+self.down(F.silu(a)*b),cache,aux


class Model(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c; self.embed=nn.Embedding(c.vocab,c.width); self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers)); self.norm=nn.RMSNorm(c.width); self.head=nn.Linear(c.width,c.vocab,bias=False); self.head.weight=self.embed.weight
    def _run(self,tokens,positions=None,caches=None,use_cache=False,offset=0,capacity=None,warm=False):
        x=self.embed(tokens); aux=x.new_zeros((),dtype=torch.float32); next_cache=[]
        for i,block in enumerate(self.blocks):
            x,cache,a=block(x,cache=None if caches is None else caches[i],use_cache=use_cache,offset=offset,capacity=capacity,warm=warm)
            aux=aux+a; next_cache.append(cache)
        if positions is not None: x=x.gather(1,positions.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        return self.head(self.norm(x)),aux/len(self.blocks),next_cache
    def forward(self,tokens,positions=None,warm=False): return self._run(tokens,positions,warm=warm)[:2]
    @torch.inference_mode()
    def prefill(self,tokens,capacity=None):
        if self.training: raise ValueError('Call eval() before inference')
        pos=torch.full((tokens.shape[0],1),tokens.shape[1]-1,device=tokens.device,dtype=torch.long)
        y,_,cache=self._run(tokens,pos,use_cache=True,capacity=capacity or tokens.shape[1]); return y,cache
    @torch.inference_mode()
    def step(self,token,cache,offset):
        if self.training or token.shape[1]!=1: raise ValueError('Expected eval mode and one token')
        y,_,cache=self._run(token,caches=cache,use_cache=True,offset=offset); return y,cache
