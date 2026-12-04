import pytest
import torch
from torch.nn import functional as F

from attention_lab.kv_heads import config, initialize, schedule, evaluate
from attention_lab.mla import build_model, check_cache
from attention_lab.mla_experiment import parse, decode_bench, verify_decode
from attention_lab.model import rope


def test_protocol():
    a = parse([])
    assert (a.ranks,a.lengths,a.steps,a.warmup,a.reps,a.batch_size) == ([32,64],[1024,2048],1200,20,100,16)
    assert parse(['--batch-size','8']).batch_size == 8
    for opts in (['--ranks','32,32'],['--ranks','0,32'],['--rope-dim','32'],['--ranks','32'],['--rope-dim','3']):
        with pytest.raises(SystemExit): parse(opts)


def test_shared_weights_and_schedule():
    c = config('full',65,32,2,'math')
    models = [build_model(c,r,16) for r in (None,32,64)]
    for m in models: initialize(m,73)
    ref = dict(models[0].named_parameters())
    for m in models[1:]:
        for name,p in m.named_parameters():
            if name in ref and p.shape == ref[name].shape:
                torch.testing.assert_close(p,ref[name],rtol=0,atol=0)
    counts = [sum(p.numel() for p in m.parameters()) for m in models]
    assert counts[1] < counts[2] < counts[0]
    a = schedule(100,16,4,8,7)
    assert torch.equal(a,schedule(100,16,4,8,7))
    assert not torch.equal(a,schedule(100,16,4,8,8))


@pytest.mark.parametrize('rank',[3,7])
def test_attention_reference_and_gradients(rank):
    c = config('full',65,8,1,'math')
    m = build_model(c,rank,4).blocks[0].mixer
    x = torch.randn(2,7,c.width,requires_grad=True)
    y,_,_ = m(x)
    # Независимый эталон через явные матрицы K/V, causal softmax.
    raw_q = m.q(x).reshape(2,7,8,8).transpose(1,2)
    q = torch.cat((raw_q[...,:4],rope(raw_q[...,4:],0)),-1)
    raw = m.kv_down(x)
    latent = m.kv_norm(raw[...,:rank])
    pe = rope(raw[...,rank:].unsqueeze(1),0)
    w = m.kv_up.weight.reshape(8,12,rank)
    kc = torch.einsum('btr,hdr->bhtd',latent,w[:,:4])
    v = torch.einsum('btr,hdr->bhtd',latent,w[:,4:])
    k = torch.cat((kc,pe.expand(-1,8,-1,-1)),-1)
    scores = (q @ k.transpose(-2,-1)) * 8**-.5
    scores = scores.masked_fill(torch.ones(7,7,dtype=torch.bool).triu(1),float('-inf'))
    ref = m.out((scores.softmax(-1) @ v).transpose(1,2).reshape(2,7,-1))
    torch.testing.assert_close(y,ref,rtol=1e-5,atol=1e-6)
    params = (x,*m.parameters())
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y,params,dy)
    ref_grads = torch.autograd.grad(ref,params,dy)
    for a,b in zip(grads,ref_grads):
        assert torch.isfinite(a).all() and a.abs().max()>0
        torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)


@pytest.mark.parametrize('rank',[None,3,7])
def test_cache_decode_and_causality(rank):
    c = config('full',65,8,2,'math')
    m = build_model(c,rank,4).eval()
    x = torch.randint(65,(2,17))
    with torch.inference_mode():
        y,_ = m(x)
        changed = x.clone(); changed[:,12:] = (changed[:,12:]+1)%65
        z,_ = m(changed)
        torch.testing.assert_close(y[:,:12],z[:,:12],atol=0,rtol=0)
        _,cache = m.prefill(x[:,:11],capacity=17)
        n = check_cache(cache,m,2,17,torch.float32)
        assert n == 2*2*17*(128 if rank is None else rank+4)*4
        # Сравниваем только ранее записанный префикс, не uninitialized tail.
        prefix = [{k:(v[:,:,:11] if rank is None else v[:,:11]).clone() for k,v in layer.items()} for layer in cache]
        ptr = [{k:v.data_ptr() for k,v in layer.items()} for layer in cache]
        for i in range(11,17):
            z,cache = m.step(x[:,i:i+1],cache,i)
            torch.testing.assert_close(z,y[:,i:i+1],atol=3e-5,rtol=2e-4)
        z,cache = m.step(x[:,-1:],cache,16)
        torch.testing.assert_close(z,y[:,-1:],atol=3e-5,rtol=2e-4)
        for i,layer in enumerate(cache):
            assert {k:v.data_ptr() for k,v in layer.items()} == ptr[i]
            for k,v in layer.items():
                torch.testing.assert_close(v[:,:,:11] if rank is None else v[:,:11],prefix[i][k],atol=0,rtol=0)
    # Декомпрессия вызывается на каждом шаге, включая замеряемые повторения.
    calls=[]
    if rank is not None:
        hook=m.blocks[0].mixer.kv_up.register_forward_pre_hook(lambda module,args: calls.append(args[0].shape[1]))
    r=decode_bench(m,x,16,torch.device('cpu'),torch.float32,1,2)
    if rank is not None:
        hook.remove()
        assert calls == [16,16,17,17,17,17,17]
    assert r['cache_bytes_per_token'] == 2*(128 if rank is None else rank+4)*4
    assert r['cache_bytes']==r['cache_bytes_per_token']*2*16
    assert r['allocated_cache_bytes']==r['cache_bytes_per_token']*2*17
    assert r['decode_mean_ms']>0


def test_evaluation_same_targets():
    c=config('full',65,8,1,'math')
    ids=torch.arange(97)%65
    for rank in (None,3,7):
        m=build_model(c,rank,4)
        a=evaluate(m,ids,16,32,8,3,torch.device('cpu'),torch.float32)
        b=evaluate(m,ids,32,32,8,3,torch.device('cpu'),torch.float32)
        assert a['test_targets']==b['test_targets']==72
        assert a['test_perplexity']>0 and b['test_perplexity']>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('rank',[None,32,64])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_flash_decode_and_backward(rank,dtype):
    if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unavailable')
    device=torch.device('cuda')
    m=build_model(config('full',65,32,2,'flash'),rank,16).to(device)
    initialize(m,73)
    x=torch.randint(65,(2,33),device=device)
    with torch.autocast('cuda',dtype=dtype):
        logits,_=m(x[:,:-1]); loss=F.cross_entropy(logits.flatten(0,1).float(),x[:,1:].flatten())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    verify_decode(m,device,dtype)
    r=decode_bench(m,x,32,device,dtype,1,2)
    assert r['cache_bytes_per_token']==2*(512 if rank is None else rank+16)*2
    assert r['decode_peak_extra_bytes']>=0
