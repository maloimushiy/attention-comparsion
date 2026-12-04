import pytest
import torch
from attention_lab.kv_heads import (VARIANTS,config,initialize,schedule,windows,check_repeat,
                                    check_cache,decode_bench,evaluate,parse)
from attention_lab.model import Model


def test_protocol_defaults():
    a=parse([])
    assert (a.lengths,a.warmup,a.reps,a.batch_size,a.steps)==([1024,2048],20,100,16,1200)
    assert parse(['--batch-size','8']).batch_size==8


def test_shared_weights_and_stream():
    models=[Model(config(arch,65,4,1,'math')) for arch in VARIANTS]
    for m in models: initialize(m,73)
    common=dict(models[0].named_parameters())
    for m in models[1:]:
        for n,p in m.named_parameters():
            if p.shape==common[n].shape:torch.testing.assert_close(p,common[n],rtol=0,atol=0)
    assert [m.blocks[0].mixer.kh for m in models]==[8,2,1]
    counts=[sum(p.numel() for p in m.parameters()) for m in models]
    assert counts[0]>counts[1]>counts[2]
    s=schedule(100,16,4,8,7);assert torch.equal(s,schedule(100,16,4,8,7))
    assert not torch.equal(s,schedule(100,16,4,8,8))
    x,y=windows(torch.arange(100),s[0],16);torch.testing.assert_close(y,x+1)


def test_repeat_cpu():
    assert set(check_repeat('cpu',torch.float32,'math'))=={'8','2','1'}


@pytest.mark.parametrize('arch',list(VARIANTS))
def test_cache_and_decode(arch):
    m=Model(config(arch,65,4,2,'math')).eval();x=torch.randint(65,(2,17))
    with torch.inference_mode():
        y,_=m(x);_,s=m.prefill(x[:,:16],17)
        check_cache(s,m,2,17,torch.float32)
        before=[(v['k'][:,:,:16].clone(),v['v'][:,:,:16].clone()) for v in s]
        ptr=[(v['k'].data_ptr(),v['v'].data_ptr()) for v in s]
        for _ in range(2):
            z,s=m.step(x[:,16:],s,16);torch.testing.assert_close(z,y[:,16:],atol=2e-5,rtol=2e-4)
        for i,v in enumerate(s):
            assert ptr[i]==(v['k'].data_ptr(),v['v'].data_ptr())
            torch.testing.assert_close(v['k'][:,:,:16],before[i][0],rtol=0,atol=0)
            torch.testing.assert_close(v['v'][:,:,:16],before[i][1],rtol=0,atol=0)
    r=decode_bench(m,x,16,torch.device('cpu'),torch.float32,1,2)
    assert r['cache_bytes']==2*2*2*VARIANTS[arch]*16*4*4
    assert r['decode_allocated_cache_bytes']==r['cache_bytes']//16*17
    assert r['decode_mean_ms']>0


def test_eval_targets():
    m=Model(config('gqa',65,4,1,'math'))
    ids=torch.arange(97)%65
    a=evaluate(m,ids,16,32,8,3,torch.device('cpu'),torch.float32)
    b=evaluate(m,ids,32,32,8,3,torch.device('cpu'),torch.float32)
    assert a['test_targets']==b['test_targets']==72
    assert a['test_perplexity']>0 and b['test_perplexity']>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_repeat_flash(dtype):
    check_repeat('cuda',dtype,'flash')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('arch',list(VARIANTS))
def test_cache_flash(arch):
    m=Model(config(arch,65,32,1,'flash')).cuda().eval();x=torch.randint(65,(2,33),device='cuda')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        y,_=m(x);_,s=m.prefill(x[:,:32],33);check_cache(s,m,2,33,torch.bfloat16)
        z,s=m.step(x[:,32:],s,32)
        torch.testing.assert_close(z,y[:,32:],atol=.2,rtol=.08)
    r=decode_bench(m,x,32,torch.device('cuda'),torch.bfloat16,1,2)
    assert r['cache_bytes']==2*2*VARIANTS[arch]*32*32*2
