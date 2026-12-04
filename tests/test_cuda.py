import pytest
import torch
from attention_lab.model import Config,Model,state_bytes
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')

@pytest.mark.parametrize('d',[16,32,64])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_product_kernel(d,dtype):
    from attention_lab.product_kernel import product_step
    from attention_lab.linear import features,positive_attention
    torch.manual_seed(5);q,k,v=[torch.randn(2,3,d,device='cuda',dtype=dtype) for _ in range(3)];s=torch.rand(2,3,(d//2)**2,d+1,device='cuda')
    a,b=product_step(q,k,v,s);ref,state=positive_attention(features(q[:,:,None],'product'),features(k[:,:,None],'product'),v[:,:,None],initial=s,return_state=True)
    torch.testing.assert_close(a,ref[:,:,0].to(dtype),rtol=.02 if dtype==torch.bfloat16 else 5e-4,atol=.006 if dtype==torch.bfloat16 else 2e-5);torch.testing.assert_close(b,state,atol=2e-5,rtol=5e-4)

@pytest.mark.parametrize('arch',['gdn','gdn2','kda','mamba3','full','gqa','mqa','product'])
def test_gpu_models(arch):
    torch.manual_seed(73);c=Config(arch,width=128,heads=4,head_dim=32,kv_heads=2,state_dim=32,layers=1,sdpa_backend='flash' if arch in ('full','gqa','mqa') else 'auto');m=Model(c).cuda();x=torch.randint(1024,(2,131),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):y,a=m(x);loss=y.float().square().mean()+a
    loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());m.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        ref,_=m(x);_,s=m.prefill(x[:,:128],131);assert state_bytes(s)>0
        for i in range(128,131):
            z,s=m.step(x[:,i:i+1],s,i);torch.testing.assert_close(z.float(),ref[:,i:i+1].float(),rtol=.08,atol=.2)


def test_dsa_tiled():
    from overnight.dsa_selector import tiled_select
    from attention_lab.sparse import select
    from sparse_read import sparse_read
    torch.manual_seed(13);t=301;iq=torch.randn(1,t,2,16,device='cuda',dtype=torch.bfloat16);ik=torch.randn(1,t,16,device='cuda',dtype=torch.bfloat16);gate=torch.rand(1,t,2,device='cuda',dtype=torch.bfloat16)
    idx=tiled_select(iq,ik,gate);assert idx.shape[:2]==(1,t);assert ((idx<=torch.arange(t,device='cuda')[None,:,None])|(idx<0)).all()
    # Top-k ties and score rounding may change indices; compare chosen scores, not index order.
    ref,scores,_=select(iq,ik,gate,topk=idx.shape[-1]);a=scores.gather(-1,idx.long().clamp_min(0)).masked_fill(idx<0,-torch.inf).sort(-1).values;b=scores.gather(-1,ref.clamp_min(0)).masked_fill(ref<0,-torch.inf).sort(-1).values
    torch.testing.assert_close(a,b,rtol=.03,atol=.08)
    q,k,v=[torch.randn(1,2,t,32,device='cuda',dtype=torch.bfloat16) for _ in range(3)];from attention_lab.sparse import sparse_values
    torch.testing.assert_close(sparse_read(q,k,v,idx),sparse_values(q,k,v,idx.long()),rtol=.04,atol=.03)

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_sparse_backward(dtype):
    from overnight.dsa_grad import SparseRead
    from attention_lab.sparse import sparse_values
    q,k,v=[torch.randn(1,2,33,32,device='cuda',dtype=dtype,requires_grad=True) for _ in range(3)]
    idx=torch.arange(16,device='cuda')[None,None,:].expand(1,33,-1).clone();idx=idx.masked_fill(idx>torch.arange(33,device='cuda')[None,:,None],-1);idx[:,0]=-1
    y=SparseRead.apply(q,k,v,idx);ref=sparse_values(q,k,v,idx);dy=torch.randn_like(y)
    torch.testing.assert_close(y,ref,rtol=.02,atol=.03)
    g=torch.autograd.grad(y,(q,k,v),dy);rg=torch.autograd.grad(ref,(q,k,v),dy)
    for a,b in zip(g,rg):torch.testing.assert_close(a,b,rtol=.03,atol=.06 if dtype==torch.bfloat16 else 5e-5)
