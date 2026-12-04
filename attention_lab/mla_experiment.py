"""Issue #6: одинаковые LM-токены, два ранга MLA, MHA и fixed-T decode."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
import platform
import shlex
import statistics
import sys
import time

import torch

# Общий протокол Issue #5; не дублируем обучение, данные, оценку perplexity.
from .kv_heads import (ROOT, DIGEST, load_corpus, config, initialize, schedule,
                       train, evaluate, amp, sync)
from .mla import build_model, check_cache


@torch.inference_mode()
def decode_bench(model, tokens, length, device, dtype, warmup, reps):
    """T готовых токенов + один перезаписываемый слот. В таймере весь step."""
    model.eval()
    batch = tokens.shape[0]
    with amp(device, dtype):
        _, exact = model.prefill(tokens[:, :length], capacity=length)
        bytes_t = check_cache(exact, model, batch, length, dtype)
        del exact
        _, cache = model.prefill(tokens[:, :length], capacity=length+1)
        allocated = check_cache(cache, model, batch, length+1, dtype)
        x = tokens[:, length:length+1].contiguous()

        def step():
            return model.step(x, cache, length)[0]

        # Сверка с полным пересчётом при фактическом T, вне таймера.
        positions = torch.full((batch,1), length, device=device, dtype=torch.long)
        full,_ = model(tokens[:, :length+1], positions=positions)
        cached = step()
        tol = .08 if dtype==torch.bfloat16 else .02 if dtype==torch.float16 else .0002
        torch.testing.assert_close(cached,full,rtol=tol,atol=tol)
        decode_check_error = (cached-full).abs().max().item()
        del full,cached,positions
        for _ in range(warmup):
            step()
        sync(device)
        if device.type == 'cuda':
            # Отдельный замер дополнительной peak VRAM включает декомпрессию.
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            step()
            sync(device)
            peak_extra = torch.cuda.max_memory_allocated(device) - base
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(reps)]
            for a, b in events:
                a.record()
                step()
                b.record()
            sync(device)
            ms = [a.elapsed_time(b) for a, b in events]
        else:
            peak_extra = None
            ms = []
            for _ in range(reps):
                start = time.perf_counter()
                step()
                ms.append((time.perf_counter()-start)*1000)
        check_cache(cache, model, batch, length+1, dtype)
    return dict(cache_bytes=bytes_t, cache_bytes_per_token=bytes_t//(batch*length),
                cache_bytes_per_sequence=bytes_t//batch, allocated_cache_bytes=allocated,
                decode_peak_extra_bytes=peak_extra, decode_check_at_context_max_abs=decode_check_error,
                decode_mean_ms=statistics.mean(ms),
                decode_p50_ms=statistics.median(ms), decode_p95_ms=sorted(ms)[math.ceil(.95*reps)-1],
                decode_tokens_per_s=batch*1000/statistics.mean(ms))


def ints(s):
    try:
        return [int(v) for v in s.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Ожидается список целых чисел') from exc


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--label', default='gpu')
    p.add_argument('--batch-size', '--batch', type=int, default=16)
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--seed', type=int, default=73)
    p.add_argument('--train-length', type=int, default=512)
    p.add_argument('--lengths', type=ints, default=[1024,2048])
    p.add_argument('--ranks', type=ints, default=[32,64])
    p.add_argument('--eval-stride', type=int, default=128)
    p.add_argument('--head-dim', type=int, default=32)
    p.add_argument('--rope-dim', type=int, default=16)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--lr', type=float, default=8e-4)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--reps', type=int, default=100)
    p.add_argument('--dtype', choices=['bf16','fp16','fp32'])
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--test-limit', type=int, help='Только smoke: ограничить held-out split')
    a = p.parse_args(argv)
    if (min(a.batch_size,a.steps,a.train_length,a.eval_stride,a.head_dim,a.layers,a.reps,*a.lengths,*a.ranks) < 1
            or a.head_dim%2 or a.rope_dim%2 or not 2 <= a.rope_dim < a.head_dim
            or a.warmup < 0 or not math.isfinite(a.lr) or a.lr <= 0 or a.seed < 0
            or a.eval_stride > min(a.lengths) or len(set(a.lengths)) != len(a.lengths)
            or len(a.ranks) != 2 or len(set(a.ranks)) != 2
            or max(a.ranks) + a.rope_dim >= 2*8*a.head_dim
            or max(a.ranks) > 8*a.head_dim or (a.test_limit is not None and a.test_limit <= max(a.lengths))):
        p.error('Некорректная конфигурация: нужны два разных сжимающих ранга и положительные размеры')
    if a.device == 'cpu' and a.dtype not in (None,'fp32'):
        p.error('CPU-проверка использует FP32')
    if a.device == 'cuda' and a.dtype == 'fp32':
        p.error('Flash SDPA требует BF16/FP16')
    if a.device == 'cuda' and (a.head_dim%8 or a.head_dim>256):
        p.error('Для Flash SDPA используйте head-dim кратный 8, не больше 256')
    return a


def write_report(out, rows, metadata):
    with (out/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['# Issue #6 — MLA / MHA', '',
             f'Устройство: {metadata["device_name"]}; dtype: {metadata["dtype"]}.',
             '', 'Perplexity посимвольная, на одинаковых held-out targets. KV bytes/token — физические байты постоянного кеша одного токена одной последовательности по всем слоям.',
             'Decode — один шаг всей модели для батча с готовым префиксом T, включая up-projection всей истории MLA. Prefill вне таймера. Peak extra — дополнительная CUDA-память шага, не постоянный кеш.',
             '', '| Модель | Rank | Params | T | Test PPL | KV bytes/token | KV bytes (batch) | Decode mean, ms | P50, ms | P95, ms | Peak extra, bytes |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["architecture"]} | {r["rank"] or "—"} | {r["parameters"]} | {r["context"]} | {r["test_perplexity"]:.4f} | {r["cache_bytes_per_token"]} | {r["cache_bytes"]} | {r["decode_mean_ms"]:.4f} | {r["decode_p50_ms"]:.4f} | {r["decode_p95_ms"]:.4f} | {r["decode_peak_extra_bytes"] if r["decode_peak_extra_bytes"] is not None else "—"} |')
    lines.extend(['', 'Команда запуска:', '', '```bash', metadata['command'], '```', '',
                  'MLA использует decoupled RoPE; query projection без дополнительной low-rank Q-компрессии. Сравнение reconstruct, не absorbed MLA.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


@torch.inference_mode()
def verify_decode(model, device, dtype):
    """Обязательная проверка каждой модели до обучения, включая несколько offsets."""
    model.eval()
    x = torch.arange(34, device=device).reshape(2,17) % model.config.vocab
    with amp(device,dtype):
        full,_ = model(x)
        _, cache = model.prefill(x[:,:11],capacity=17)
        check_cache(cache,model,2,17,dtype)
        max_error = 0.
        for i in range(11,17):
            y,cache = model.step(x[:,i:i+1],cache,i)
            tol = .08 if dtype==torch.bfloat16 else .02 if dtype==torch.float16 else .0002
            torch.testing.assert_close(y,full[:,i:i+1],rtol=tol,atol=tol)
            max_error = max(max_error,(y-full[:,i:i+1]).abs().max().item())
    return max_error


def main(argv=None):
    a = parse(argv)
    device = torch.device(a.device)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна')
    dtype_name = a.dtype or ('bf16' if a.device=='cuda' else 'fp32')
    dtype = {'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[dtype_name]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 не поддерживается; используйте --dtype fp16')
    if a.device == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(),4))
    backend = 'flash' if a.device=='cuda' else 'math'
    vocab,train_ids,test_ids = load_corpus()
    if a.test_limit is not None:
        test_ids = test_ids[:a.test_limit]
    anchor = max(a.lengths)
    if len(test_ids) <= anchor or len(train_ids) <= a.train_length:
        raise ValueError('Слишком короткий корпус')
    starts = schedule(len(train_ids),a.train_length,a.steps,a.batch_size,a.seed+85273)
    digest = hashlib.sha256(starts.numpy().tobytes()).hexdigest()
    train_ids,test_ids = train_ids.to(device),test_ids.to(device)
    out = a.out_dir or ROOT/'results'/'mla'/a.label/time.strftime('%Y%m%d-%H%M%S')
    if not out.is_absolute(): out = ROOT/out
    out.mkdir(parents=True,exist_ok=False)
    command = shlex.join(['python','-u','run_mla.py',*(sys.argv[1:] if argv is None else argv)])
    paths = [Path(__file__), ROOT/'attention_lab/mla.py', ROOT/'attention_lab/model.py', ROOT/'attention_lab/kv_heads.py', ROOT/'run_mla.py']
    metadata = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                    corpus_sha256=DIGEST,train_schedule_sha256=digest,torch=torch.__version__,cuda=torch.version.cuda,
                    device_name=torch.cuda.get_device_name(device) if a.device=='cuda' else platform.processor() or 'CPU',
                    capability=list(torch.cuda.get_device_capability(device)) if a.device=='cuda' else None,
                    dtype=dtype_name,backend=backend,command=command,
                    code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    rows = []
    dec_tokens = test_ids[:anchor+1].unsqueeze(0).expand(a.batch_size,-1).contiguous()
    for i, rank in enumerate([None,*a.ranks],1):
        name = 'mha' if rank is None else f'mla_r{rank}'
        c = config('full',vocab,a.head_dim,a.layers,backend)
        model = build_model(c,rank,a.rope_dim)
        initialize(model,a.seed)
        model.to(device)
        parameters = sum(p.numel() for p in model.parameters())
        print(f'[{i}/3] {name}: params={parameters:,}; проверка decode',flush=True)
        before_error = verify_decode(model,device,dtype)
        elapsed,loss = train(model,train_ids,starts,a.train_length,device,dtype,a.lr)
        after_error = verify_decode(model,device,dtype)
        torch.save({'config':asdict(c),'rank':rank,'rope_dim':model.mla_rope_dim,
                    'model':{k:v.cpu() for k,v in model.state_dict().items()}},out/f'{name}.pt')
        for length in a.lengths:
            print(f'  eval / decode T={length}',flush=True)
            r = dict(architecture=name,rank=rank,rope_dim=model.mla_rope_dim,query_heads=c.heads,
                     parameters=parameters,weight_bytes_fp32=sum(p.numel()*p.element_size() for p in model.parameters()),
                     context=length,batch=a.batch_size,dtype=dtype_name,seed=a.seed,train_steps=a.steps,
                     train_tokens=a.steps*a.batch_size*a.train_length,train_seconds=elapsed,train_last_loss=loss,
                     warmup=a.warmup,reps=a.reps,train_schedule_sha256=digest,
                     decode_check_before_max_abs=before_error,decode_check_after_max_abs=after_error,
                     decode_mode='reconstruct' if rank is not None else 'mha')
            r.update(evaluate(model,test_ids,length,anchor,a.eval_stride,a.batch_size,device,dtype))
            r.update(decode_bench(model,dec_tokens,length,device,dtype,a.warmup,a.reps))
            rows.append(r)
            write_report(out,rows,metadata)
        del model
    print(f'Готово: {out}',flush=True)
    return out
