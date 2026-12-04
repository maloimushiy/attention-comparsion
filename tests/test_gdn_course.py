
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from attention_lab.gdn_course import conv_with_history, sequential_reference, make_model, CourseMixer
from attention_lab.gdn_experiment import TrainingData, parse, inference, to_device
from attention_lab.tasks import ROOT, archived_mqar
from attention_lab.model import state_bytes

HAS_COURSE = (ROOT/'upstream/models/gated_deltanet.py').is_file()


def test_reference_exact_write_and_decay():
    q = k = torch.tensor([[[[1.,0.]],[[1.,0.]],[[0.,1.]]]])
    v = torch.tensor([[[[2.]],[[3.]],[[5.]]]])
    g = torch.full((1,3,1),float(np.log(.5)))
    beta = torch.ones_like(g)
    y,s = sequential_reference(q,k,v,g,beta)
    torch.testing.assert_close(y.flatten(), torch.tensor([2.,3.,5.]))
    torch.testing.assert_close(s.flatten(), torch.tensor([1.5,5.]))


def test_reference_gradcheck_and_split():
    torch.manual_seed(4)
    q,k,v=[torch.randn(1,5,1,2,dtype=torch.double,requires_grad=True) for _ in range(3)]
    g=torch.full((1,5,1),-.2,dtype=torch.double,requires_grad=True)
    beta=torch.full_like(g,.3,requires_grad=True)
    h=torch.randn(1,1,2,2,dtype=torch.double,requires_grad=True)
    args=(q,k,v,g,beta)
    assert torch.autograd.gradcheck(sequential_reference,(*args,h))
    y,s=sequential_reference(*args,h)
    a,h1=sequential_reference(*(x[:,:2] for x in args),h)
    b,h2=sequential_reference(*(x[:,2:] for x in args),h1)
    torch.testing.assert_close(torch.cat((a,b),1),y)
    torch.testing.assert_close(h2,s)
    grad=torch.autograd.grad(y.sum()+s.sum(),(*args,h),retain_graph=True)
    split_grad=torch.autograd.grad(a.sum()+b.sum()+h2.sum(),(*args,h))
    for x,z in zip(grad,split_grad): torch.testing.assert_close(x,z)


@pytest.mark.parametrize('kernel',[1,4])
def test_conv_history(kernel):
    torch.manual_seed(9); conv=nn.Conv1d(8,8,kernel,groups=8,padding=kernel-1,bias=False)
    x=torch.randn(2,13,8)
    ref=F.silu(conv(x.transpose(1,2))[:,:,:13].transpose(1,2))
    y,h=conv_with_history(x[:,:2],conv)
    z,h=conv_with_history(x[:,2:12],conv,h)
    w,h=conv_with_history(x[:,12:],conv,h)
    torch.testing.assert_close(torch.cat((y,z,w),1),ref)
    assert h.shape==(2,kernel-1,8)
    assert state_bytes(h)==h.numel()*h.element_size()


def test_original_data_and_deterministic_stream():
    for keys in (8,32,128):
        x,p,y=archived_mqar()['test',512,keys]
        assert len(x)==512 and p.shape==y.shape==(512,keys)
        stored=x[:,:2*keys:2]; values=x[:,1:2*keys:2]
        query=np.take_along_axis(x,p,axis=1)
        found=(stored[:,None,:]==query[:,:,None])
        assert (found.sum(-1)==1).all()
        assert np.array_equal(np.take_along_axis(values,found.argmax(-1),axis=1),y)
    for seed in (73,101,137):
        a,b=TrainingData('archive',seed),TrainingData('archive',seed)
        for k in (8,32,128,8):
            assert all(np.array_equal(x,z) for x,z in zip(a.batch(k,8),b.batch(k,8)))


def test_protocol_defaults_and_batch():
    a=parse(['--batch-size','8'])
    assert (a.batch_size,a.steps,a.warmup,a.reps,a.eval_size)==(8,1200,20,100,512)
    assert a.architectures==['full','gdn'] and a.seeds==[73,101,137]


def test_mha_fixed_cache():
    dev=torch.device('cpu');m=make_model('full',dev,width=32,heads=1,layers=1);m.eval()
    a=parse(['--device','cpu','--batch-size','1','--warmup','0','--reps','1'])
    items=tuple(x[:1] for x in archived_mqar()['test',512,32])
    r=inference(m,a,dev,to_device(items,dev))
    assert r['state_bytes']==2*512*32*4
    assert r['cached_decode_max_abs']<.001


@pytest.mark.skipif(not HAS_COURSE,reason='Run setup_upstream.py to test pinned course layer')
def test_course_cpu_adapter():
    dev=torch.device('cpu');m=make_model('gdn',dev,width=32,heads=1,layers=1);m.eval()
    mixer=m.blocks[0].mixer
    x=torch.randn(2,17,32)
    with torch.no_grad():
        y,_,_=mixer(x)
        a,s,_=mixer(x[:,:5],use_cache=True)
        b,s,_=mixer(x[:,5:16],cache=s,use_cache=True,offset=5)
        old=s['state'].clone();c,s2,_=mixer(x[:,16:],cache=s,use_cache=True,offset=16)
        torch.testing.assert_close(torch.cat((a,b,c),1),y,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(s['state'],old,rtol=0,atol=0)
        assert state_bytes(s)==state_bytes(s2)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_fla_kernel_against_reference():
    from attention_lab.gdn_validation import check_fla
    check_fla(torch.device('cuda'))


@pytest.mark.skipif(not HAS_COURSE or not torch.cuda.is_available(),reason='CUDA and pinned upstream required')
def test_course_cuda_layer_gradients_and_cache():
    from attention_lab.gdn_validation import check_course_layer
    check_course_layer(torch.device('cuda'))


def test_cached_adapter_contract_with_independent_fixture():
    # Локальная test double: проверяем wiring adapter без подмены upstream в реальном запуске.
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__();self.nheads=2
            for name in ('q','k','v'):
                setattr(self,name+'_proj',nn.Linear(8,8,bias=False))
                setattr(self,name+'_conv',nn.Conv1d(8,8,4,groups=8,padding=3,bias=False))
            self.a_proj=nn.Linear(8,2);self.b_proj=nn.Linear(8,2);self.g_proj=nn.Linear(8,8)
            self.out=nn.Linear(8,8)
        def _gate_logits(self,x): return self.a_proj(x),self.b_proj(x)
        def _activate_gates(self,g,beta): return (-F.softplus(g)).exp(),beta.sigmoid()
        def _normalize_qk(self,q,k): return F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        def _finish(self,y,gate): return self.out(y.flatten(2)*F.silu(gate))
        def forward(self,x):
            z=[]
            for name in ('q','k','v'):
                raw=getattr(self,name+'_proj')(x)
                y=F.silu(getattr(self,name+'_conv')(raw.transpose(1,2))[...,:x.shape[1]].transpose(1,2))
                z.append(y.reshape(*x.shape[:2],2,4))
            q,k=self._normalize_qk(*z[:2]);g,b=self._activate_gates(*self._gate_logits(x))
            y,_=sequential_reference(q,k,z[2],g.log(),b)
            return self._finish(y,self.g_proj(x))
    def scan(q,k,v,decay,beta,initial_state=None):
        return sequential_reference(q,k,v,decay.log(),beta,initial_state)
    torch.manual_seed(73); m=CourseMixer(Fixture(),scan,'torch').eval(); x=torch.randn(2,19,8)
    with torch.inference_mode():
        ref,_,_=m(x);a,s,_=m(x[:,:2],use_cache=True)
        b,s,_=m(x[:,2:18],cache=s,use_cache=True,offset=2)
        saved=s['state'].clone(); c,s2,_=m(x[:,18:],cache=s,use_cache=True,offset=18)
        torch.testing.assert_close(torch.cat((a,b,c),1),ref,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(s['state'],saved,rtol=0,atol=0)
        assert state_bytes(s)==state_bytes(s2)==(2*2*4*4+3*2*3*8)*4
