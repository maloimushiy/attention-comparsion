"""Mamba-3 SISO: переносимый PyTorch backend для SM80/86/89.
Трапецеидальная дискретизация, комплексная ротация B/C, нормализация и bias.
Официальный backend отдельно; не заявляется побитовая эквивалентность его kernels.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def rotate(x, angle):
    n=2*angle.shape[-1]
    a,b=x[...,:n:2],x[...,1:n:2]
    c,s=angle.cos(),angle.sin()
    return torch.cat((torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2),x[...,n:]),-1)


def siso_scan(q,k,v,log_a,beta,gamma,initial=None,chunk=32):
    # [B,H,T,S], [B,H,T,P]; FP32. Два источника записи: текущий и предыдущий.
    b,h,t,s=q.shape; p=v.shape[-1]
    if initial is None:
        state=q.new_zeros(b,h,s,p); pk=q.new_zeros(b,h,1,s); pv=v.new_zeros(b,h,1,p)
    else: state,pk,pv=initial
    kprev=torch.cat((pk,k[:,:,:-1]),2); vprev=torch.cat((pv,v[:,:,:-1]),2)
    outputs=[]
    for a in range(0,t,chunk):
        z=slice(a,a+chunk); Q,K,V=q[:,:,z],k[:,:,z],v[:,:,z]
        KP,VP=kprev[:,:,z],vprev[:,:,z]; l=log_a[:,:,z].cumsum(-1)
        G,B=gamma[:,:,z],beta[:,:,z]
        diff=l.unsqueeze(-1)-l.unsqueeze(-2)
        w=diff.clamp_max(0).exp().tril()
        out=(Q@state)*l.exp().unsqueeze(-1)
        out=out+((Q@K.transpose(-1,-2))*w*G.unsqueeze(-2))@V
        out=out+((Q@KP.transpose(-1,-2))*w*B.unsqueeze(-2))@VP
        outputs.append(out)
        e=(l[:,:,-1:]-l).exp()
        state=state*l[:,:,-1:].exp().unsqueeze(-1)+(K*(e*G).unsqueeze(-1)).transpose(-1,-2)@V+(KP*(e*B).unsqueeze(-1)).transpose(-1,-2)@VP
    return torch.cat(outputs,2),(state,k[:,:,-1:].clone(),v[:,:,-1:].clone())


class PortableMamba3(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; self.p=c.head_dim; self.s=c.state_dim; self.inner=2*c.width
        if self.inner%self.p or self.s%4: raise ValueError('Mamba-3 requires divisible inner dimension and state_dim multiple of 4')
        self.h=self.inner//self.p; self.r=self.s//4
        self.proj=nn.Linear(c.width,2*self.inner+2*self.s+3*self.h+self.r,bias=False)
        self.bn=nn.RMSNorm(self.s,eps=1e-5); self.cn=nn.RMSNorm(self.s,eps=1e-5)
        self.bb=nn.Parameter(torch.ones(self.h,self.s)); self.cb=nn.Parameter(torch.ones(self.h,self.s))
        dt=torch.exp(torch.empty(self.h).uniform_(math.log(.001),math.log(.1)))
        self.dt_bias=nn.Parameter(dt+torch.log(-torch.expm1(-dt))); self.D=nn.Parameter(torch.ones(self.h))
        self.out=nn.Linear(self.inner,c.width,bias=False)
    def forward(self,x,cache=None,use_cache=False,offset=0,capacity=None,warm=False):
        b,t,_=x.shape; h,p,s,r=self.h,self.p,self.s,self.r
        z,v,k,q,dt,A,trap,angles=self.proj(x).split((self.inner,self.inner,s,s,h,h,h,r),-1)
        with torch.autocast(x.device.type,enabled=False):
            v=v.float().reshape(b,t,h,p).transpose(1,2); z=z.float().reshape(b,t,h,p).transpose(1,2)
            dt=F.softplus(dt.float()+self.dt_bias).transpose(1,2)
            la=-F.softplus(A.float()).clamp_min(1e-4).transpose(1,2)*dt
            trap=trap.float().sigmoid().transpose(1,2); beta=(1-trap)*dt*la.exp(); gamma=trap*dt
            angle=(angles.float().tanh()[:,None]*math.pi*dt.unsqueeze(-1)).cumsum(2)
            if cache is not None: angle=angle+cache['angle']
            k=rotate(self.bn(k.float())[:,None]+self.bb[None,:,None],angle)
            q=rotate(self.cn(q.float())[:,None]+self.cb[None,:,None],angle)
            y,state=siso_scan(q,k,v,la,beta,gamma,None if cache is None else cache['state'])
            y=(y+v*self.D[None,:,None,None])*F.silu(z)
        nxt={'state':state,'angle':angle[:,:,-1:].remainder(2*math.pi).clone()} if use_cache else None
        return self.out(y.transpose(1,2).reshape(b,t,self.inner).to(x.dtype)),nxt,x.new_zeros((),dtype=torch.float32)
