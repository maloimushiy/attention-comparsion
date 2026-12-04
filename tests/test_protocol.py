"""Проверки компактного протокола и единого batch size без CUDA."""
import pytest
import torch
from attention_lab.bench import parse_args, config_grid, timed, inference, perf, quality
from attention_lab.model import ARCHITECTURES, Config, Model

@pytest.mark.parametrize('cli,expected', [([],16),(['--batch-size','8'],8),(['--batch','8'],8)])
def test_full_protocol(cli,expected):
    a=parse_args(['--device','cuda',*cli])
    assert a.architectures==list(ARCHITECTURES)
    assert a.tasks==['mqar'] and not a.state_sweep and not a.legacy and not a.long_eval
    assert a.batch==expected and a.batches==[expected] and a.lengths==[512]
    assert (a.reps,a.warmup,a.steps)==(100,20,1200)
    configs=list(config_grid(a,a.architectures))
    assert len(configs)==13 and len(configs)*len(a.tasks)*len(a.seeds)==39


def test_explicit_extended_and_overrides():
    a=parse_args(['--device','cuda','--profile','extended'])
    assert a.state_sweep and a.legacy and a.long_eval
    assert len(list(config_grid(a,a.architectures)))==45
    assert len(a.lengths)*len(a.batches)*len(a.architectures)==312
    a=parse_args(['--device','cuda','--profile','extended','--batch-size','8','--no-state-sweep','--no-legacy','--no-long-eval','--tasks','mqar'])
    assert a.batch==8 and a.batches==[8] and not a.state_sweep and not a.legacy and not a.long_eval
    a=parse_args(['--device','cuda','--batch-size','8','--batches','1,16','--reps','5','--warmup','0'])
    assert (a.batch,a.batches,a.reps,a.warmup)==(8,[1,16],5,0)

@pytest.mark.parametrize('flag,value',[('--batch-size','0'),('--reps','0'),('--warmup','-1'),('--steps','0')])
def test_invalid_protocol(flag,value):
    with pytest.raises(SystemExit):parse_args([flag,value])


def test_timed_repetitions():
    calls=[]
    timed(lambda:calls.append(1),torch.device('cpu'))
    assert len(calls)==120


def test_decode_capacity_and_batch():
    m=Model(Config('full',width=16,heads=1,head_dim=16,layers=1))
    r=inference(m,torch.zeros(8,16,dtype=torch.long),torch.device('cpu'),reps=4,warm=3)
    assert r['inference_batch']==8 and r['decode_context_start']==19 and r['decode_context_end']==22
    assert r['repetitions']==4 and r['warmup']==3 and r['state_bytes']>0


def test_performance_batch():
    c=Config('full',width=16,heads=1,head_dim=16,layers=1)
    r,=perf(c,16,8,torch.device('cpu'),reps=2,warm=1)
    assert r['length']==16 and r['batch']==r['inference_batch']==8
    assert r['repetitions']==2 and r['warmup']==1 and r['train_tokens_s']>0


def test_quality_batch_and_fixed_context(monkeypatch):
    import attention_lab.bench as bench
    import numpy as np
    # Сокращаем только число проверочных примеров, сохраняя реальные 512 токенов.
    original=bench.get_batch
    calls=[]
    def small_batch(task,split,batch,length,difficulty,seed,step=0):
        calls.append((split,batch,length))
        x,p,y=original(task,split,batch,length,difficulty,seed,step)
        return x,p[:,:1],y[:,:1]
    def fake_inference(m,x,dev,reps,warm):
        assert x.shape==(8,512)
        return dict(inference_batch=8,repetitions=reps,warmup=warm,state_bytes=1,decode_ms=1.)
    monkeypatch.setattr(bench,'get_batch',small_batch)
    monkeypatch.setattr(bench,'inference',fake_inference)
    c=Config('full',width=16,heads=1,head_dim=16,layers=1)
    rows=quality(c,'mqar',73,torch.device('cpu'),1,8,False,1,2,warm=1)
    assert len(rows)==4 and all(r['length']==512 and r['training_batch']==r['inference_batch']==8 for r in rows)
    assert all(b==8 and n==512 for _,b,n in calls)
    assert rows[0]['training_tokens']==4096
