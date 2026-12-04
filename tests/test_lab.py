import numpy as np
import pytest
import torch
from attention_lab.linear import positive_attention,features
from attention_lab.model import Config,Model,state_bytes
from attention_lab.sparse import select,sparse_values,dsa_attention
from attention_lab.mamba_portable import siso_scan
from attention_lab.tasks import generate,get_batch,archived_mqar,TASKS
from attention_lab.report import pareto

@pytest.mark.parametrize('kind',['linear','sharp','product'])
@pytest.mark.parametrize('decay',[1.,.99,.1])
@pytest.mark.parametrize('length',[7,33,65])
def test_linear_dense(kind,decay,length):
    torch.manual_seed(3); q,k,v=[torch.randn(1,2,length,8,requires_grad=True) for _ in range(3)]
    a,b=features(q,kind),features(k,kind);i=torch.arange(length);lag=i[:,None]-i[None,:]
    w=(a@b.transpose(-1,-2))*(decay**lag.clamp_min(0))*(lag>=0)
    ref=(w@v)/w.sum(-1,keepdim=True).clamp_min(1e-6)
    out,s=positive_attention(a,b,v,decay,return_state=True)
    torch.testing.assert_close(out,ref,rtol=3e-4,atol=4e-5)
    dy=torch.randn_like(out);g=torch.autograd.grad(out,(q,k,v),dy,retain_graph=True);g0=torch.autograd.grad(ref,(q,k,v),dy)
    for x,y in zip(g,g0):torch.testing.assert_close(x,y,rtol=2e-3,atol=2e-4)
    split=length//2;u,cache=positive_attention(a[:,:,:split],b[:,:,:split],v[:,:,:split],decay,return_state=True);z,last=positive_attention(a[:,:,split:],b[:,:,split:],v[:,:,split:],decay,initial=cache,return_state=True)
    torch.testing.assert_close(torch.cat((u,z),2),out,rtol=3e-4,atol=4e-5);torch.testing.assert_close(last,s,rtol=1e-4,atol=3e-5)


def test_linear_storage_and_long_decay():
    q,k,v=[torch.rand(1,1,4099,8) for _ in range(3)];a,s=positive_attention(q,k,v,.9,return_state=True)
    assert torch.isfinite(a).all();assert state_bytes(s)==8*9*4

@pytest.mark.parametrize('arch',['full','gqa','mqa','window','linear','decay','sharp','product','dsa','mamba3'])
def test_unified(arch):
    torch.manual_seed(2);c=Config(arch,width=32,heads=2,head_dim=16,kv_heads=1,state_dim=16,layers=1,window=8);m=Model(c);x=torch.randint(1024,(2,19));out,aux=m(x);(out.square().mean()+.1*aux).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval();ref,_=m(x);a,cache=m.prefill(x[:,:15],19);torch.testing.assert_close(a,ref[:,14:15],rtol=2e-4,atol=2e-5)
    for t in range(15,19):
        a,cache=m.step(x[:,t:t+1],cache,t);torch.testing.assert_close(a,ref[:,t:t+1],rtol=2e-4,atol=3e-5)
    changed=x.clone();changed[:,10:]=torch.randint(1024,changed[:,10:].shape);b,_=m(changed);torch.testing.assert_close(b[:,:10],ref[:,:10],atol=2e-5,rtol=2e-4)
    _,small=m.prefill(x[:,:9]);_,large=m.prefill(x)
    if arch in ('linear','decay','sharp','product','mamba3','window'):assert state_bytes(small)==state_bytes(large)
    else:assert state_bytes(small)<state_bytes(large)

@pytest.mark.parametrize('hint',[True,False])
def test_hint(hint):
    from recall_model import RecallModel
    m=RecallModel('full',width=32,heads=2,layers=1,mqar_hint=hint);block=m.blocks[0];u,prev,q,k,v=block.project(torch.randn(1,6,32));assert (hasattr(block,'key'))== (not hint)
    if hint:torch.testing.assert_close(k[:,:,1:],q[:,:,:-1]);assert torch.count_nonzero(k[:,:,0])==0
    else:assert not torch.allclose(k[:,:,1:],q[:,:,:-1])
    m=Model(Config('full',width=32,heads=2,head_dim=16,layers=1,mqar_hint=hint)).eval();x=torch.randint(1024,(1,11));ref,_=m(x);_,s=m.prefill(x[:,:10],11);z,s=m.step(x[:,10:],s,10);torch.testing.assert_close(z,ref[:,10:],atol=2e-5,rtol=2e-4)


def test_sparse():
    torch.manual_seed(19);b,h,t,d=2,2,71,8
    q,k,v=[torch.randn(b,h,t,d,requires_grad=True) for _ in range(3)];iq=torch.randn(b,t,2,16,requires_grad=True);ik=torch.randn(b,t,16,requires_grad=True);gate=torch.rand(b,t,2,requires_grad=True)
    idx,_,allowed=select(iq,ik,gate,topk=9);assert ((idx<=torch.arange(t)[None,:,None]) | (idx==-1)).all()
    raw=sparse_values(q,k,v,idx);out,aux=dsa_attention(q,k,v,iq,ik,gate,topk=9,block=17,training=True)
    # all ties are negligible for these random nonzero positive gates; early zero scores can tie.
    torch.testing.assert_close(out,raw,atol=1e-5,rtol=1e-4)
    (out.square().mean()+aux).backward();assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q,k,v,iq,ik,gate))
    invalid=torch.full((b,t,4),-1);assert sparse_values(q,k,v,invalid).count_nonzero()==0
    out,_=dsa_attention(q,k,v,iq,ik,gate,topk=t,block=17);ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True);torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-4)


def test_mamba_scan_oracle():
    torch.manual_seed(5);q,k,v=[torch.randn(2,2,35,8,requires_grad=True) for _ in range(3)];la=-torch.rand(2,2,35);beta,gamma=[torch.rand_like(la) for _ in range(2)];s=torch.zeros(2,2,8,8);pk=torch.zeros(2,2,8);pv=pk.clone();ys=[]
    for j in range(35):
        s=la[:,:,j,None,None].exp()*s+beta[:,:,j,None,None]*pk.unsqueeze(-1)*pv.unsqueeze(-2)+gamma[:,:,j,None,None]*k[:,:,j].unsqueeze(-1)*v[:,:,j].unsqueeze(-2);ys.append((q[:,:,j,None]@s).squeeze(-2));pk=k[:,:,j];pv=v[:,:,j]
    y,state=siso_scan(q,k,v,la,beta,gamma,chunk=7);ref=torch.stack(ys,2);torch.testing.assert_close(y,ref,atol=2e-5,rtol=2e-4);torch.testing.assert_close(state[0],s,atol=1e-5,rtol=1e-4)
    dy=torch.randn_like(y)
    for a,b in zip(torch.autograd.grad(y,(q,k,v),dy,retain_graph=True),torch.autograd.grad(ref,(q,k,v),dy)):torch.testing.assert_close(a,b,atol=4e-5,rtol=3e-4)

@pytest.mark.parametrize('task',TASKS)
def test_tasks(task):
    a=get_batch(task,'train',4,64,4,73,archive=False);b=get_batch(task,'train',4,64,4,73,archive=False);c=get_batch(task,'test',4,64,4,73,archive=False)
    assert all(np.array_equal(x,y) for x,y in zip(a,b));assert not np.array_equal(a[0],c[0]);x,p,y=a
    assert x.shape==(4,64) and p.shape==y.shape==(4,4)
    for row,pos,labels in zip(x,p,y):
        if task=='mqar': expected=[dict(zip(row[:8:2],row[1:8:2]))[k] for k in row[pos]]
        elif task=='kv_overwrite': expected=[dict(zip(row[:pos[0]:2],row[1:pos[0]:2]))[k] for k in row[pos]]
        elif task=='state_tracking':
            s=row[:4].copy()
            for i,j in zip(row[4:pos[0]:2],row[5:pos[0]:2]):s[i-64],s[j-80]=s[j-80],s[i-64]
            expected=s
        else:expected=[256+np.count_nonzero(row[:pos[0]]==k) for k in range(1,5)]
        np.testing.assert_array_equal(labels,expected)


def test_archive():
    data=archived_mqar();assert len(data)==12
    x,p,y=get_batch('mqar','test',8,512,128,73)
    assert x.shape==(8,512);assert y.shape==(8,128)
    for row,pos,target in zip(x,p,y):np.testing.assert_array_equal(target,[dict(zip(row[:256:2],row[1:256:2]))[k] for k in row[pos]])


def test_pareto():
    rows=[dict(accuracy=.9,state_bytes=10,decode_ms=3),dict(accuracy=.8,state_bytes=11,decode_ms=3),dict(accuracy=.95,state_bytes=12,decode_ms=4),dict(accuracy=.9,state_bytes=12,decode_ms=2)]
    assert pareto(rows)==[rows[0],rows[2],rows[3]]

@pytest.mark.parametrize('arch',['full','product','dsa'])
def test_archived_mqar_training(arch):
    from torch.nn import functional as F
    x,p,y=[torch.from_numpy(a) for a in get_batch('mqar','train',2,512,32,73)]
    m=Model(Config(arch,width=32,heads=2,head_dim=16,layers=1));opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    z,a=m(x,p,warm=True);loss=F.cross_entropy(z.flatten(0,1),y.flatten())+.1*a;loss.backward();opt.step()
    assert torch.isfinite(loss);assert all(torch.isfinite(p).all() for p in m.parameters())
