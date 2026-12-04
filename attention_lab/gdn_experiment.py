"""Issue #2 — точность MQAR и стоимость MHA / курсового GDN."""
import argparse
import csv
import hashlib
import json
import math
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .bench import amp, metadata, peak, reset, sync, timed
from .gdn_course import make_model, load_course
from .model import state_bytes
from .tasks import ROOT, UPSTREAM, archived_mqar, verify_upstream

LOADS = (8, 32, 128)
LENGTH = 512


def stream_batch(task, count):
    items = task.sample_train(count)
    x = np.stack([a.prompt for a in items]).astype(np.int64)
    labels = np.stack([a.labels for a in items])
    pos = np.nonzero(labels >= 0)[1].reshape(count, -1)
    return x, pos.astype(np.int64), np.take_along_axis(labels, pos, axis=1).astype(np.int64)


class TrainingData:
    def __init__(self, source, seed):
        self.source = source
        self.seed = seed
        self.indices = {k: 0 for k in LOADS}
        if source == 'upstream':
            verify_upstream()
            from upstream.tasks.kv_retrieval import KVRetrievalTask
            self.streams = {k: KVRetrievalTask(vocab_size=1024, input_seq_len=LENGTH, num_kv_pairs=k,
                                             seed=100000+seed+k) for k in LOADS}
            for task in self.streams.values(): task.generate_val(0)
        else:
            self.shards = {k: archived_mqar()['train', LENGTH, k] for k in LOADS}
            self.orders = {k: (np.arange(len(a[0])) if seed == 73 else np.random.default_rng(seed+k).permutation(len(a[0])))
                           for k, a in self.shards.items()}

    def batch(self, keys, count):
        if self.source == 'upstream':
            return stream_batch(self.streams[keys], count)
        start = self.indices[keys]
        order = self.orders[keys]
        ids = order[(np.arange(count)+start) % len(order)]
        self.indices[keys] += count
        return tuple(a[ids] for a in self.shards[keys])


def to_device(items, dev):
    return tuple(torch.as_tensor(x, device=dev, dtype=torch.long) for x in items)


def sha_arrays(items):
    h = hashlib.sha256()
    for a in items: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def one_step(model, opt, batch, dev):
    x, p, y = batch
    opt.zero_grad(set_to_none=True)
    with amp(dev):
        z, _ = model(x, p)
        loss = F.cross_entropy(z.flatten(0, 1).float(), y.flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return loss.detach()


def optimizer(model, dev):
    return torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01, fused=dev.type=='cuda')


def train(model, args, seed, dev):
    model.train()
    data = TrainingData(args.mqar_source, seed)
    opt = optimizer(model, dev)
    hashes = hashlib.sha256()
    sync(dev); reset(dev); start = time.perf_counter()
    for i in range(args.steps):
        items = data.batch(LOADS[i % len(LOADS)], args.batch_size)
        hashes.update(bytes.fromhex(sha_arrays(items)))
        batch = to_device(items, dev)
        opt.param_groups[0]['lr'] = .0015 * min((i+1)/50, 1.) * (.25+.75*(1+math.cos(math.pi*i/args.steps))/2)
        loss = one_step(model, opt, batch, dev)
        if (i+1)%100 == 0 or i+1 == args.steps:
            if not torch.isfinite(loss): raise RuntimeError('Неконечный training loss')
            print(f'  шаг {i+1}/{args.steps}: loss={loss.item():.4f}', flush=True)
    sync(dev); elapsed = time.perf_counter()-start; memory = peak(dev)
    del opt
    model.zero_grad(set_to_none=True)
    return dict(train_seconds=elapsed, train_wall_ms=1000*elapsed/args.steps,
                training_tokens=args.steps*args.batch_size*LENGTH, train_peak_bytes=memory,
                training_stream_sha256=hashes.hexdigest())


@torch.inference_mode()
def evaluate(model, args, dev):
    model.eval(); rows = {}
    for keys in LOADS:
        data = tuple(a[:args.eval_size] for a in archived_mqar()['test', LENGTH, keys])
        correct = total = exact = 0
        for i in range(0, len(data[0]), args.batch_size):
            x, p, y = to_device(tuple(a[i:i+args.batch_size] for a in data), dev)
            with amp(dev): z, _ = model(x, p)
            ok = z.argmax(-1)==y
            correct += int(ok.sum()); total += y.numel(); exact += int(ok.all(-1).sum())
        rows.update({f'acc_{keys}': 100*correct/total, f'correct_{keys}': correct,
                     f'queries_{keys}': total, f'exact_{keys}': 100*exact/len(data[0]),
                     f'test_sha256_{keys}': sha_arrays(data)})
    return rows


@torch.inference_mode()
def inference(model, args, dev, batch):
    model.eval(); x, _, _ = batch
    with amp(dev):
        # Проверяем fixed-T decode на одном дополнительном токене вне таймера.
        _, exact = model.prefill(x, LENGTH); size = state_bytes(exact); del exact
        _, cache = model.prefill(x, LENGTH+1)
        token = x[:, -1:].contiguous()
        y, _ = model.step(token, cache, LENGTH)
        ref, _ = model(torch.cat((x, token), 1), torch.full((len(x),1), LENGTH, device=dev, dtype=torch.long))
        tol = .08 if dev.type=='cuda' else .0003
        torch.testing.assert_close(y.float(), ref.float(), atol=.2 if dev.type=='cuda' else .0005, rtol=tol)
        diff = float((y.float()-ref.float()).abs().max())
        del y, ref, cache
        sync(dev); reset(dev)
        p, p95 = timed(lambda: model.prefill(x, LENGTH), dev, args.reps, args.warmup)
        prefill_peak = peak(dev)
        _, cache = model.prefill(x, LENGTH+1)
        # Повторно читается ровно тот же префикс. MHA пишет только слот T,
        # GDN создаёт следующее состояние, исходный cache не модифицируется.
        sync(dev); reset(dev)
        d, d95 = timed(lambda: model.step(token, cache, LENGTH), dev, args.reps, args.warmup)
        decode_peak = peak(dev)
    return dict(prefill_ms=p, prefill_p95_ms=p95, decode_ms=d, decode_p95_ms=d95,
                state_bytes=size, state_bytes_per_sequence=size/len(x),
                prefill_peak_bytes=prefill_peak, decode_peak_bytes=decode_peak,
                cached_decode_max_abs=diff)


def performance(model, args, dev):
    # Те же реальные примеры с 32 ключами для обеих архитектур и всех seed.
    a = archived_mqar()['test', LENGTH, 32]
    ids = np.arange(args.batch_size) % len(a[0]); batch = to_device(tuple(v[ids] for v in a), dev)
    result = inference(model, args, dev, batch)
    # Отдельные измерения training step после оценки/сохранения обученных весов.
    # Это НЕ часть бюджета обучения и не влияет на качество в отчёте.
    model.train(); opt = optimizer(model, dev)
    def step(): return one_step(model, opt, batch, dev)
    sync(dev); reset(dev)
    t, t95 = timed(step, dev, args.reps, args.warmup)
    result.update(train_step_ms=t, train_step_p95_ms=t95, benchmark_train_peak_bytes=peak(dev))
    return result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


METRICS = ('parameters','training_tokens','acc_8','acc_32','acc_128','train_step_ms','prefill_ms','decode_ms',
           'state_bytes','state_bytes_per_sequence','train_peak_bytes','benchmark_train_peak_bytes',
           'prefill_peak_bytes','decode_peak_bytes','train_seconds')


def aggregate(rows):
    result = []
    for arch in dict.fromkeys(r['arch'] for r in rows):
        group = [r for r in rows if r['arch']==arch]
        row = dict(arch=arch, backend=group[0]['backend'], seeds=len(group))
        for k in METRICS:
            vals = [r[k] for r in group if r[k] is not None]
            row[k] = mean(vals) if vals else None
        result.append(row)
    return result


def reports(folder, rows, command, args):
    write_csv(folder/'by_seed.csv', rows)
    summary = aggregate(rows); write_csv(folder/'comparison.csv', summary)
    def fmt(x, digits=2): return '—' if x is None else f'{x:.{digits}f}'
    header = '| Модель | Параметры | Acc 8, % | Acc 32, % | Acc 128, % | Train step, мс | Prefill, мс | Decode, мс | State, байт | Peak train, MiB | Peak prefill, MiB | Peak decode, MiB |'
    lines = ['# GDN vs MHA — Issue #2','', f'T={LENGTH}, batch={args.batch_size}, шагов={args.steps}, seeds={args.seeds}, примеров на нагрузку={args.eval_size}, токенов на обучение={args.steps*args.batch_size*LENGTH}.',
             'Средние по seed; GPU BF16 / CPU FP32. Состояние измерено при T=512, decode читает T=512 + текущий токен. Peak — абсолютный CUDA allocated, не reserved. CPU peak не измеряется.', '',header,'|---|'+'---:|'*11]
    for r in summary:
        fields = [r['arch'],fmt(r['parameters'],0),*[fmt(r[k]) for k in ('acc_8','acc_32','acc_128','train_step_ms','prefill_ms','decode_ms')],fmt(r['state_bytes'],0),
                  *[fmt(None if r[k] is None else r[k]/2**20) for k in ('train_peak_bytes','prefill_peak_bytes','decode_peak_bytes')]]
        lines.append('| '+' | '.join(fields)+' |')
    lines += ['', '## Воспроизведение','```bash',command,'```','', '![График](comparison.png)',
              '', 'Модели без специальной MQAR-подсказки. GDN — upstream mixer, общий backbone с MHA. Исторические accuracy с подсказкой не являются прямым baseline.',
              'Тестовые данные: архивные 512-примерные shards с исходными seed. Подробные значения и хеши — by_seed.csv.']
    if set(r['arch'] for r in rows)!=set(args.architectures) or len(rows)!=len(args.architectures)*len(args.seeds):
        lines += ['', '**Неполный прогон: часть конфигураций ещё не обработана.**']
    if args.device=='cpu' or args.steps!=1200 or args.eval_size!=512 or set(args.architectures)!={'full','gdn'}:
        lines += ['', '**Проверочный/нестандартный запуск: не считать результатом исходного полного GPU-протокола.**']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for r in summary:
        axes[0].plot(LOADS,[r[f'acc_{k}'] for k in LOADS],marker='o',label=r['arch'])
    axes[0].set(xlabel='KV pairs',ylabel='Accuracy (%)',xticks=LOADS,ylim=(0,100)); axes[0].legend()
    names=[r['arch'] for r in summary]; idx=np.arange(len(names)); w=.23
    for i,(k,l) in enumerate((('train_step_ms','Train'),('prefill_ms','Prefill'),('decode_ms','Decode'))):
        axes[1].bar(idx+(i-1)*w,[r[k] for r in summary],width=w,label=l)
    axes[1].set(xticks=idx,xticklabels=names,ylabel='Latency (ms)',yscale='log'); axes[1].legend()
    axes[2].bar(names,[r['state_bytes']/1024 for r in summary]); axes[2].set(ylabel='State (KiB / batch)')
    fig.tight_layout(); fig.savefig(folder/'comparison.png',dpi=150); plt.close(fig)


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cuda','cpu'),default='cuda')
    p.add_argument('--label',default='gpu'); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--steps',type=int,default=1200); p.add_argument('--seeds',default='73,101,137')
    p.add_argument('--eval-size',type=int,default=512); p.add_argument('--warmup',type=int,default=20); p.add_argument('--reps',type=int,default=100)
    p.add_argument('--mqar-source',choices=('upstream','archive'),default='upstream',help='Источник обучения; тест всегда исходный архив')
    p.add_argument('--architectures',default='full,gdn',help='full,gdn; full отдельно для проверки без upstream')
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv); a.architectures=a.architectures.split(','); a.seeds=[int(s) for s in a.seeds.split(',')]
    if min(a.batch_size,a.steps,a.eval_size,a.reps)<1 or a.warmup<0 or a.eval_size>512 or any(x not in ('full','gdn') for x in a.architectures) or len(set(a.architectures))!=len(a.architectures) or len(set(a.seeds))!=len(a.seeds): p.error('Некорректная конфигурация')
    if Path(a.label).name!=a.label or a.label in ('.','..'): p.error('Некорректная метка')
    return a


def main(argv=None):
    args=parse(argv); dev=torch.device(args.device)
    if dev.type=='cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()): raise RuntimeError('Требуется CUDA с BF16')
    if dev.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    if 'gdn' in args.architectures: load_course()
    if args.mqar_source=='upstream': verify_upstream()
    folder = args.output or ROOT/'results/gdn'/args.label/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if not folder.is_absolute(): folder = ROOT/folder
    folder.mkdir(parents=True,exist_ok=False)
    argv = sys.argv[1:] if argv is None else argv
    command = shlex.join(['python','-u','run_gdn.py',*argv])
    config = dict(vars(args),width=128,heads=4,layers=2,head_dim=32,ffn_width=256,length=LENGTH,loads=LOADS,
                  mqar_hint=False,embedding_init_std=.02,gdn_expand_k=1.,gdn_expand_v=1.,gdn_chunk_size=64,gdn_conv=4,upstream_commit=UPSTREAM,
                  optimizer='AdamW',peak_lr=.0015,warmup_steps=50,weight_decay=.01,grad_clip=1.,command=command,
                  hardware=metadata(dev),issue2_source_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in (ROOT/'run_gdn.py',ROOT/'attention_lab/gdn_course.py',ROOT/'attention_lab/gdn_experiment.py',ROOT/'attention_lab/gdn_validation.py'))).hexdigest())
    (folder/'config.json').write_text(json.dumps(config,indent=2,default=str),encoding='utf-8')
    if dev.type=='cuda' and 'gdn' in args.architectures:
        from .gdn_validation import check_fla, check_course_layer
        print('Проверка FLA: forward / backward / state transfer',flush=True)
        (folder/'kernel_validation.json').write_text(json.dumps({**check_fla(dev),**check_course_layer(dev)},indent=2),encoding='utf-8')
    elif 'gdn' in args.architectures:
        from .gdn_validation import check_course_layer
        (folder/'kernel_validation.json').write_text(json.dumps(check_course_layer(dev),indent=2),encoding='utf-8')
    rows=[]; hashes={}
    for seed in args.seeds:
        for arch in args.architectures:
            print(f'[{len(rows)+1}/{len(args.seeds)*len(args.architectures)}] {arch}, seed={seed}',flush=True)
            model=make_model(arch,dev,seed=seed)
            row=dict(arch=arch,seed=seed,backend=('course-FLA' if dev.type=='cuda' else 'course-torch') if arch=='gdn' else ('Flash-SDPA' if dev.type=='cuda' else 'SDPA-CPU'),parameters=sum(p.numel() for p in model.parameters()))
            row.update(train(model,args,seed,dev)); row.update(evaluate(model,args,dev))
            key=seed; digest=row['training_stream_sha256']
            if key in hashes and hashes[key]!=digest: raise RuntimeError('Разный поток обучения')
            hashes[key]=digest
            torch.save(model.state_dict(),folder/f'{arch}-s{seed}.pt')
            row.update(performance(model,args,dev)); rows.append(row)
            reports(folder,rows,command,args)
            del model
            if dev.type=='cuda': torch.cuda.empty_cache()
    print('Результаты:',folder,flush=True); return 0
