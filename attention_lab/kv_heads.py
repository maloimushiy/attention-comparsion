"""Issue #5: одинаковый поток LM-токенов, компактный KV-cache и fixed-T decode."""
import argparse
import csv
import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import platform
import statistics
import sys
import time
import shlex

import torch
from torch import nn
from torch.nn import functional as F

from .model import Config, Model, sdpa, state_bytes

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'datasets/shakespeare/input.txt'
DIGEST = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
VARIANTS = {'full': 8, 'gqa': 2, 'mqa': 1}


def load_corpus():
    raw = CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Неверная контрольная сумма корпуса')
    text = raw.decode('utf-8')
    a, b = int(.9 * len(text)), int(.95 * len(text))
    alphabet = sorted(set(text[:a]))
    vocab = {c: i for i, c in enumerate(alphabet)}
    ids = torch.tensor([vocab[c] for c in text], dtype=torch.long)
    return len(alphabet), ids[:a], ids[b:]


def config(arch, vocab, dim=32, layers=2, backend='flash'):
    return Config(arch, width=8*dim, heads=8, head_dim=dim, layers=layers,
                  kv_heads=VARIANTS[arch], vocab=vocab, sdpa_backend=backend)


def initialize(model, seed):
    # Одинаковые общие веса даже при различном размере K/V.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.fill_(1.)
            else:
                key = hashlib.sha256(f'{seed}:{name}'.encode()).digest()
                g = torch.Generator(device='cpu').manual_seed(int.from_bytes(key[:8], 'little'))
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0., .02, generator=g))


def schedule(n, length, steps, batch, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randint(n-length, (steps, batch), generator=g)


def windows(ids, starts, length):
    idx = starts[:, None] + torch.arange(length, device=ids.device)
    return ids[idx], ids[idx+1]


def amp(device, dtype):
    return nullcontext() if dtype == torch.float32 else torch.autocast(device.type, dtype=dtype)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def check_repeat(device, dtype, backend):
    """Native GQA vs явное повторение K/V: causal forward, градиенты, cached decode."""
    device = torch.device(device)
    g = torch.Generator(device='cpu').manual_seed(101)
    results = {}
    for kh in (8, 2, 1):
        q, k, v = [torch.randn(2,h,17,32,generator=g).to(device=device,dtype=dtype).requires_grad_()
                   for h in (8,kh,kh)]
        ratio = 8//kh
        native = sdpa(q,k,v,backend,causal=True)
        ref = sdpa(q,k.repeat_interleave(ratio,1),v.repeat_interleave(ratio,1),backend,causal=True)
        tol = .025 if dtype == torch.bfloat16 else .008 if dtype == torch.float16 else .0001
        torch.testing.assert_close(native,ref,rtol=tol,atol=tol)
        dy = torch.randn(native.shape,generator=g).to(device=device,dtype=dtype)
        a = torch.autograd.grad(native,(q,k,v),dy)
        b = torch.autograd.grad(ref,(q,k,v),dy)
        # Суммирование градиентов общих голов имеет другой порядок округления.
        for x,y in zip(a,b):
            torch.testing.assert_close(x,y,rtol=tol*2,atol=tol*4)
        with torch.no_grad():
            z = sdpa(q[:,:,-1:],k,v,backend)
            r = sdpa(q[:,:,-1:],k.repeat_interleave(ratio,1),v.repeat_interleave(ratio,1),backend)
            torch.testing.assert_close(z,r,rtol=tol,atol=tol)
        results[str(kh)] = {'forward_max_abs': (native-ref).abs().max().item(),
                            'gradient_max_abs': max((x-y).abs().max().item() for x,y in zip(a,b)),
                            'decode_max_abs': (z-r).abs().max().item()}
    return results


def train(model, ids, starts, length, device, dtype, lr):
    model.train()
    opt = torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.95),weight_decay=.1,
                            fused=device.type=='cuda')
    scaler = torch.amp.GradScaler(device.type,enabled=dtype==torch.float16)
    sync(device); start = time.perf_counter()
    last = None
    for i, s in enumerate(starts.to(device)):
        x,y = windows(ids,s,length)
        opt.zero_grad(set_to_none=True)
        with amp(device,dtype):
            z,_ = model(x)
            loss = F.cross_entropy(z.flatten(0,1).float(),y.flatten())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(opt); scaler.update()
        last = loss.detach()
        if (i+1)%100==0 or i+1==len(starts):
            print(f'  шаг {i+1}/{len(starts)} loss={last.item():.4f}',flush=True)
    sync(device)
    if not torch.isfinite(last): raise RuntimeError('Неконечный training loss')
    return time.perf_counter()-start,last.item()


@torch.inference_mode()
def evaluate(model, ids, length, anchor, stride, batch, device, dtype):
    """Одинаковые неперекрывающиеся целевые позиции при всех T, без train/test leakage."""
    model.eval()
    ends = torch.arange(anchor,len(ids),stride,device=device)
    # Последнее окно всегда целиком входит в тестовый сплит.
    total = torch.zeros((),device=device,dtype=torch.float64)
    count = 0
    for e in ends.split(batch):
        x,y = windows(ids,e-length,length)
        pos = torch.arange(length-stride,length,device=device).expand(len(e),-1)
        with amp(device,dtype):
            z,_ = model(x,positions=pos)
        target = y[:,-stride:].flatten()
        total += F.cross_entropy(z.flatten(0,1).float(),target,reduction='sum').double()
        count += target.numel()
    nll = total.item()/count
    return {'test_nll':nll,'test_perplexity':math.exp(nll),'test_targets':count}


def check_cache(cache, model, batch, capacity, dtype):
    c = model.config
    kh = VARIANTS[c.arch]
    for layer in cache:
        assert set(layer)=={'k','v'}
        for tensor in layer.values():
            assert tensor.shape==(batch,kh,capacity,c.head_dim)
            assert tensor.dtype==dtype and tensor.is_contiguous()
    actual = state_bytes(cache)
    expected = 2*c.layers*batch*kh*capacity*c.head_dim*torch.empty((),dtype=dtype).element_size()
    assert actual==expected,(actual,expected)
    return actual


@torch.inference_mode()
def decode_bench(model, tokens, length, device, dtype, warmup, reps):
    """T — число уже закешированных токенов. Каждый замер перезаписывает один слот T.

    Отдельный prefill ровно T измеряет реальный storage. Для latency резервируем T+1;
    сам prefill и аллокации KV не входят в измерение. Никакого роста T между повторами.
    """
    model.eval(); batch = tokens.shape[0]
    with amp(device,dtype):
        _,exact = model.prefill(tokens[:,:length],capacity=length)
        bytes_t = check_cache(exact,model,batch,length,dtype)
        del exact
        _,cache = model.prefill(tokens[:,:length],capacity=length+1)
        allocated = check_cache(cache,model,batch,length+1,dtype)
        x = tokens[:,length:length+1].contiguous()
        def step():
            return model.step(x,cache,length)[0]
        # Сверка готового кеша с полным проходом на коротком входе — в unit tests.
        for _ in range(warmup): step()
        sync(device)
        if device.type=='cuda':
            events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
            for a,b in events:
                a.record(); step(); b.record()
            sync(device)
            ms=[a.elapsed_time(b) for a,b in events]
        else:
            ms=[]
            for _ in range(reps):
                start=time.perf_counter();step();ms.append((time.perf_counter()-start)*1000)
        check_cache(cache,model,batch,length+1,dtype)
    return dict(cache_bytes=bytes_t,cache_bytes_per_sequence=bytes_t//batch,
                decode_allocated_cache_bytes=allocated,decode_mean_ms=statistics.mean(ms),
                decode_p50_ms=statistics.median(ms),decode_p95_ms=sorted(ms)[math.ceil(.95*reps)-1],
                decode_tokens_per_s=batch*1000/statistics.mean(ms))


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--label',default='gpu')
    p.add_argument('--batch-size','--batch',type=int,default=16)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--seed',type=int,default=73)
    p.add_argument('--train-length',type=int,default=512)
    p.add_argument('--lengths',type=lambda s: [int(v) for v in s.split(',')],default=[1024,2048])
    p.add_argument('--eval-stride',type=int,default=128)
    p.add_argument('--head-dim',type=int,default=32)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--lr',type=float,default=8e-4)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--reps',type=int,default=100)
    p.add_argument('--dtype',choices=['bf16','fp16','fp32'],default=None)
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--test-limit',type=int,default=None,help='Только smoke: ограничить тестовый сплит')
    args=p.parse_args(argv)
    if min(args.batch_size,args.steps,args.train_length,args.eval_stride,args.head_dim,args.layers,args.reps,*args.lengths)<1 or args.head_dim%2 or args.warmup<0 or args.lr<=0 or args.eval_stride>min(args.lengths) or args.seed<0:
        p.error('Некорректные размеры/параметры')
    if len(set(args.lengths))!=len(args.lengths): p.error('Длины должны быть уникальными')
    if args.device=='cpu' and args.dtype not in (None,'fp32'):p.error('CPU-проверка использует FP32')
    if args.device=='cuda' and args.dtype=='fp32':p.error('Flash SDPA требует BF16/FP16')
    return args


def write_report(out, rows, command, metadata):
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Issue #5 — MHA / GQA / MQA','',f'Устройство: {metadata["device_name"]}; dtype: {metadata["dtype"]}.',
           '','Perplexity посимвольная, на одинаковых held-out targets. Latency — один шаг всей модели для батча при фиксированном готовом префиксе T.',
           '', '| Модель | Q | KV | Параметры | T | Test PPL | KV bytes (batch) | KV bytes (1 seq) | Decode mean, ms | P50, ms | P95, ms |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["architecture"]} | 8 | {r["kv_heads"]} | {r["parameters"]} | {r["context"]} | {r["test_perplexity"]:.4f} | {r["cache_bytes"]} | {r["cache_bytes_per_sequence"]} | {r["decode_mean_ms"]:.4f} | {r["decode_p50_ms"]:.4f} | {r["decode_p95_ms"]:.4f} |')
    lines.extend(['','Команда запуска:','','```bash',command,'```','', 'Кеш для замера шага резервирует дополнительный слот T+1; его фактические байты указаны отдельно в CSV.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main(argv=None):
    a=parse(argv); device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA недоступна')
    dtype_name=a.dtype or ('bf16' if a.device=='cuda' else 'fp32')
    dtype={'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[dtype_name]
    backend='flash' if a.device=='cuda' else 'math'
    if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 не поддерживается; используйте --dtype fp16')
    if a.device=='cpu':torch.set_num_threads(min(torch.get_num_threads(),4))
    vocab,train_ids,test_ids=load_corpus()
    if a.test_limit is not None:test_ids=test_ids[:a.test_limit]
    anchor=max(a.lengths)
    if len(test_ids)<=anchor or len(train_ids)<=a.train_length:raise ValueError('Слишком короткий корпус')
    starts=schedule(len(train_ids),a.train_length,a.steps,a.batch_size,a.seed+85273)
    digest=hashlib.sha256(starts.numpy().tobytes()).hexdigest()
    train_ids,test_ids=train_ids.to(device),test_ids.to(device)
    out=a.out_dir or ROOT/'results'/'kv_heads'/a.label/time.strftime('%Y%m%d-%H%M%S')
    if not out.is_absolute():out=ROOT/out
    out.mkdir(parents=True,exist_ok=False)
    command=shlex.join(['python','-u','run_kv_heads.py',*(sys.argv[1:] if argv is None else argv)])
    metadata=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  corpus_sha256=DIGEST,train_schedule_sha256=digest,torch=torch.__version__,cuda=torch.version.cuda,
                  device_name=torch.cuda.get_device_name(device) if a.device=='cuda' else platform.processor() or 'CPU',
                  capability=list(torch.cuda.get_device_capability(device)) if a.device=='cuda' else None,
                  dtype=dtype_name,backend=backend,command=command,
                  code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'attention_lab/model.py')})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Проверка native GQA/MQA против repeat_interleave...',flush=True)
    (out/'repeat_check.json').write_text(json.dumps(check_repeat(device,dtype,backend),indent=2),encoding='utf-8')
    rows=[]
    # Одинаковые реальные токены для decode всех моделей.
    dec_tokens=test_ids[:anchor+1].unsqueeze(0).expand(a.batch_size,-1).contiguous()
    for arch,kh in VARIANTS.items():
        c=config(arch,vocab,a.head_dim,a.layers,backend)
        model=Model(c);initialize(model,a.seed);model.to(device)
        parameters=sum(p.numel() for p in model.parameters());weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
        print(f'{arch}: Q=8 KV={kh}, params={parameters:,}',flush=True)
        elapsed,loss=train(model,train_ids,starts,a.train_length,device,dtype,a.lr)
        torch.save({'config':asdict(c),'model':{k:v.cpu() for k,v in model.state_dict().items()}},out/f'{arch}.pt')
        for length in a.lengths:
            print(f'  eval / decode T={length}',flush=True)
            r=dict(architecture=arch,query_heads=8,kv_heads=kh,parameters=parameters,weight_bytes_fp32=weight_bytes,
                   context=length,batch=a.batch_size,dtype=dtype_name,seed=a.seed,train_steps=a.steps,
                   train_tokens=a.steps*a.batch_size*a.train_length,train_seconds=elapsed,train_last_loss=loss,
                   warmup=a.warmup,reps=a.reps,train_schedule_sha256=digest)
            r.update(evaluate(model,test_ids,length,anchor,a.eval_stride,a.batch_size,device,dtype))
            r.update(decode_bench(model,dec_tokens,length,device,dtype,a.warmup,a.reps))
            rows.append(r)
            write_report(out,rows,command,metadata)
        del model
    print(f'Готово: {out}',flush=True)
    return out
