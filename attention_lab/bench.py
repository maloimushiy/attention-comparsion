"""Воспроизводимые GPU/CPU эксперименты с независимыми атомарными результатами."""
import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import math
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict,replace
from pathlib import Path
from statistics import median
import numpy as np
import torch
import torch.nn.functional as F
from .model import Model,Config,ARCHITECTURES,state_bytes
from .tasks import ROOT,TASKS,get_batch,UPSTREAM
from .report import report


def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:16]
def sync(dev):
    if dev.type=='cuda': torch.cuda.synchronize(dev)
def peak(dev): return torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None
def reset(dev):
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats(dev)
def amp(dev): return torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda')
def to_device(arr,dev): return [torch.as_tensor(a,device=dev) for a in arr]
def backend(c):
    if c.arch in ('gdn','gdn2','kda'): return 'FLA-0.6.1'
    if c.arch=='mamba3': return c.mamba_backend
    if c.arch in ('full','gqa','mqa'): return 'SDPA-'+c.sdpa_backend
    if c.arch=='product': return 'torch-prefill/'+c.product_backend+'-decode'
    return 'torch'


def timed(fn,dev,reps=100,warm=20):
    for _ in range(warm): fn()
    sync(dev); values=[]
    for _ in range(reps):
        if dev.type=='cuda':
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();fn();b.record();b.synchronize();values.append(a.elapsed_time(b))
        else:
            a=time.perf_counter();fn();values.append((time.perf_counter()-a)*1000)
    return median(values),float(np.percentile(values,95))


def inference(m,tokens,dev,reps=100,warm=20):
    m.eval();b,n=tokens.shape; extra=reps+warm
    with torch.inference_mode(),amp(dev):
        p,p95=timed(lambda:m.prefill(tokens,n),dev,reps,warm)
        _,exact=m.prefill(tokens,n);size=state_bytes(exact);del exact
        _,cache=m.prefill(tokens,n+extra);index=n
        def step():
            nonlocal cache,index
            _,cache=m.step(tokens[:,-1:],cache,index);index+=1
        d,d95=timed(step,dev,reps,warm)
    return dict(inference_batch=b,decode_context_start=n+warm,decode_context_end=n+warm+reps-1,repetitions=reps,warmup=warm,prefill_ms=p,prefill_p95_ms=p95,decode_ms=d,decode_p95_ms=d95,state_bytes=size,prefill_tokens_s=b*n*1000/max(p,1e-9),decode_tokens_s=b*1000/max(d,1e-9))


def perf(c,n,b,dev,reps,warm=20):
    torch.manual_seed(73);m=Model(c).to(dev);m.train();opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    x=torch.randint(c.vocab,(b,n),device=dev); pos=torch.arange(min(n,128),device=dev).expand(b,-1);y=x[:,:pos.shape[1]]
    def fwd():
        with amp(dev): return m(x,pos)
    def train():
        opt.zero_grad(set_to_none=True);z,a=fwd();(F.cross_entropy(z.flatten(0,1),y.flatten())+.1*a).backward();opt.step()
    with torch.no_grad(): f,f95=timed(fwd,dev,reps,warm)
    sync(dev);reset(dev);t,t95=timed(train,dev,reps,warm);mem=peak(dev);opt.zero_grad(set_to_none=True);del opt
    reset(dev);r=inference(m,x,dev,reps,warm);r.update(peak_inference_bytes=peak(dev))
    return [{**r,'arch':c.arch,'backend':backend(c),'config_id':digest(asdict(c)),'length':n,'batch':b,'forward_ms':f,'forward_p95_ms':f95,'train_ms':t,'train_p95_ms':t95,'train_tokens_s':b*n*1000/max(t,1e-9),'peak_train_bytes':mem,'parameters':sum(p.numel() for p in m.parameters()),'hint':c.mqar_hint}]


def product_kernel_bench(d,b,h,dev,reps,warm=20):
    from .product_kernel import product_step
    from .linear import features,positive_attention
    torch.manual_seed(73)
    q,k,v=[torch.randn(b,h,d,device=dev,dtype=torch.bfloat16) for _ in range(3)]
    state=torch.randn(b,h,(d//2)**2,d+1,device=dev);state[...,-1].abs_().add_(1)
    def baseline(): return positive_attention(features(q[:,:,None],'product'),features(k[:,:,None],'product'),v[:,:,None],initial=state,return_state=True)
    def optimized(): return product_step(q,k,v,state)
    with torch.inference_mode():
        a,sa=baseline();z,sz=optimized();torch.testing.assert_close(z.float(),a[:,:,0],rtol=.02,atol=.006);torch.testing.assert_close(sz,sa,rtol=5e-4,atol=2e-5)
        reset(dev);t,tp=timed(baseline,dev,reps,warm);mem=peak(dev);reset(dev);u,up=timed(optimized,dev,reps,warm);newmem=peak(dev)
    return [dict(arch='product',kernel='decode',head_dim=d,batch=b,heads=h,dtype='bf16',repetitions=reps,warmup=warm,reference_ms=t,reference_p95_ms=tp,optimized_ms=u,optimized_p95_ms=up,speedup=t/max(u,1e-9),reference_peak_bytes=mem,optimized_peak_bytes=newmem,max_output_abs_error=float((z.float()-a[:,:,0]).abs().max()),max_state_abs_error=float((sz-sa).abs().max()))]


def quality(c,task,seed,dev,steps,batch,smoke,seeds,reps,legacy=False,mqar_source="archive",warm=20,long_eval=False):
    torch.manual_seed(seed); width=c.width
    if legacy:
        from recall_model import RecallModel
        from .linear import features,positive_attention
        mode='sharp' if c.arch=='product' else c.arch
        m=RecallModel(mode,width,c.heads,c.layers,mqar_hint=c.mqar_hint).to(dev)
        if c.arch=='product':
            for block in m.blocks: block.sharp_attention=lambda q,k,v:positive_attention(features(q,'product'),features(k,'product'),v)
    else: m=Model(c).to(dev)
    if mqar_source=='upstream' and task=='mqar':
        from .tasks import UpstreamMQAR
        upstream=UpstreamMQAR()
        def sample_examples(split,b,l,k,seed,step):return upstream.sample(split,b,l,k,seed)
    else:
        def sample_examples(split,b,l,k,seed,step):return get_batch(task,split,b,l,k,seed,step)
    n=64 if smoke else 512
    loads=(2,4,8) if smoke else (8,32,128)
    if task=='state_tracking': loads=(2,4,8) if smoke else (4,8,16)
    if task=='selective_count': loads=(2,4,8) if smoke else (8,16,32)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.01);m.train();sync(dev);reset(dev);start=time.perf_counter();counters={k:0 for k in loads}
    for i in range(steps):
        k=loads[i%len(loads)];x,p,y=to_device(sample_examples('train',batch,n,k,seed,counters[k]),dev);counters[k]+=1
        opt.param_groups[0]['lr']=.0015*min((i+1)/50,1)*(.25+.75*(1+math.cos(math.pi*i/steps))/2)
        opt.zero_grad(set_to_none=True)
        with amp(dev): z,a=m(x,p,warm=i<min(96,steps//4));ce=F.cross_entropy(z.flatten(0,1),y.flatten());loss=ce+.1*a
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    sync(dev);elapsed=time.perf_counter()-start;mem=peak(dev);del opt;m.zero_grad(set_to_none=True);m.eval()
    shapes=[('val',n,loads[-1])]+[('test',n,k) for k in loads]
    if not smoke and (long_eval or legacy):
        if task in ('mqar','kv_overwrite'): shapes += [('long',768,128),('long',1024,256),('long',1536,384),('long',2048,384),('long',2048,128)]
        elif task=='state_tracking': shapes += [('long',1024,8),('long',2048,8),('long',512,16)]
        else: shapes += [('long',768,16),('long',512,64)]
    elif smoke: shapes += [('long',96,loads[-1])]
    if legacy and not smoke:
        shapes=[('val',512,128),('val',1024,256),('test',512,8),('test',512,32),('test',512,128),('long',1024,256),('long',1536,384),('long',2048,384)]
    rows=[];measurement={}
    for split,l,k in shapes:
        total=correct=exacts=examples=0;ce_sum=0.;bench_x=None;samples=8 if smoke else 128 if split=='val' or (legacy and split=='long') else 256
        for j in range(0,samples,batch):
            x,p,y=to_device(sample_examples(split,min(batch,samples-j),l,k,99173,j//batch),dev)
            if bench_x is None and not legacy and l not in measurement:
                bench_x=x.repeat((math.ceil(batch/len(x)),1))[:batch].contiguous()
            with torch.no_grad(),amp(dev): z,_=m(x,p);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum')
            ok=z.argmax(-1)==y;correct+=int(ok.sum());total+=y.numel();exacts+=int(ok.all(-1).sum());examples+=len(x);ce_sum+=float(loss)
        if not legacy and l not in measurement: measurement[l]=inference(m,bench_x,dev,reps,warm)
        rows.append(dict(config_id=digest([asdict(c),'legacy']) if legacy else digest(asdict(c)),arch=c.arch,backend='legacy-replay' if legacy else backend(c),hint=c.mqar_hint,task=task,seed=seed,expected_seeds=seeds,split=split,length=l,difficulty=k,accuracy=correct/total,exact_match=exacts/examples,loss=ce_sum/total,examples=examples,queries=total,parameters=sum(p.numel() for p in m.parameters()),train_tokens_s=steps*batch*n/elapsed,train_seconds=elapsed,peak_train_bytes=mem,training_tokens=steps*batch*n,training_batch=batch,training_steps=steps,mqar_source=mqar_source if task=='mqar' else 'local',**({} if legacy else measurement[l])))
    return rows


def config_grid(args,archs):
    for arch in archs:
        base=Config(arch,width=64 if args.profile=='smoke' else 128,heads=2 if args.profile=='smoke' else 4,head_dim=32,layers=1 if args.profile=='smoke' else 2,kv_heads=1 if args.profile=='smoke' else 2,sdpa_backend=args.sdpa_backend,product_backend='torch' if args.device=='cpu' else args.product_backend,mamba_backend=args.mamba_backend,mqar_hint=args.mqar_hint)
        yield base
        if args.state_sweep:
            if arch in ('gdn','gdn2','kda','mamba3'):
                for d in (16,64,128): yield replace(base,state_dim=d)
            elif arch=='window':
                for w in (16,32,128,256): yield replace(base,window=w)
            elif arch in ('linear','decay','sharp','product','full','gqa','mqa','dsa'):
                for d in (16,64): yield replace(base,head_dim=d)


def metadata(dev):
    versions={}
    for p in ('torch','triton','flash-linear-attention','mamba-ssm','numpy','transformers'):
        try: versions[p]=md.version(p)
        except md.PackageNotFoundError: versions[p]=None
    m=dict(platform=platform.platform(),python=sys.version,versions=versions,cuda=torch.version.cuda,device=str(dev),upstream=UPSTREAM)
    if dev.type=='cuda':
        pr=torch.cuda.get_device_properties(dev);m.update(gpu=pr.name,sm=[pr.major,pr.minor],vram=pr.total_memory)
        try:m['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10).splitlines()[0]
        except Exception: m['driver']=None
    files=[*sorted((ROOT/'attention_lab').glob('*.py')),ROOT/'recall_model.py',ROOT/'run_all.py']
    m['source_sha256']=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest();return m


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=('smoke','full','extended'),default='full',help='full: базовое сравнение; extended: прежняя расширенная сетка')
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--label');p.add_argument('--architectures');p.add_argument('--tasks')
    p.add_argument('--steps',type=int);p.add_argument('--batch-size','--batch',dest='batch',type=int,help='Общий batch size для обучения, оценки и performance (по умолчанию 16)')
    p.add_argument('--seeds');p.add_argument('--lengths',help='Явное переопределение длин performance')
    p.add_argument('--batches',help='Явное переопределение batch sizes только для performance')
    p.add_argument('--reps',type=int,help='Число измеряемых повторов (full: 100)')
    p.add_argument('--warmup',type=int,help='Число прогревов (full: 20)')
    p.add_argument('--mqar-hint',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--sdpa-backend',choices=('auto','flash','math'),default=None)
    p.add_argument('--product-backend',choices=('triton','torch'),default='triton')
    p.add_argument('--mamba-backend',choices=('portable','official'),default='portable')
    p.add_argument('--state-sweep',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--legacy',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--long-eval',action=argparse.BooleanOptionalAction,default=None,help='Дополнительная оценка качества на длинных контекстах')
    p.add_argument('--legacy-hint',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--mqar-source',choices=('archive','upstream'),default='archive')
    p.add_argument('--skip-quality',action='store_true');p.add_argument('--skip-performance',action='store_true')
    p.add_argument('--allow-failures',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    smoke=args.profile=='smoke';extended=args.profile=='extended';explicit_batch=args.batch is not None
    args.device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if args.sdpa_backend is None: args.sdpa_backend='flash' if args.device=='cuda' else 'auto'
    args.tasks=args.tasks if args.tasks is not None else ','.join(TASKS) if extended else 'mqar'
    for flag in ('state_sweep','legacy','long_eval'):
        if getattr(args,flag) is None:setattr(args,flag,extended)
    args.steps=args.steps if args.steps is not None else 2 if smoke else 1200
    args.batch=args.batch if explicit_batch else 2 if smoke else 16
    args.reps=args.reps if args.reps is not None else 2 if smoke else 5 if extended else 100
    args.warmup=args.warmup if args.warmup is not None else 2 if smoke or extended else 20
    def numbers(value,default):
        try:return [int(x) for x in value.split(',')] if value is not None else default
        except ValueError:p.error('Ожидается список целых чисел через запятую')
    args.seeds=numbers(args.seeds,[73] if smoke else [73,101,137])
    args.lengths=numbers(args.lengths,[64,128] if smoke else [128,512,1024,2048,4096,8192,16384,32768] if extended else [512])
    args.batches=numbers(args.batches,[1,4,16] if extended and not explicit_batch else [args.batch])
    args.architectures=args.architectures.split(',') if args.architectures else [a for a in ARCHITECTURES if args.device=='cuda' or a not in ('gdn','gdn2','kda')]
    args.tasks=args.tasks.split(',')
    if any(a not in ARCHITECTURES for a in args.architectures):p.error('Unknown architecture')
    if args.mqar_hint and any(a in ('gdn','gdn2','kda','mamba3','gqa','mqa') for a in args.architectures):p.error('Hint ablation: specify compatible architectures explicitly')
    if any(t not in TASKS for t in args.tasks) or min(args.steps,args.batch,args.reps,*args.lengths,*args.batches)<1 or args.warmup<0:p.error('Invalid experiment parameters')
    if any(len(set(xs))!=len(xs) for xs in (args.seeds,args.architectures,args.tasks,args.lengths,args.batches)):p.error('Duplicate experiment parameters')
    return args


def main(argv=None):
    args=parse_args(argv);dev=torch.device(args.device)
    if dev.type=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    if dev.type=='cpu' and args.profile!='smoke':raise SystemExit('Use --profile smoke on CPU')
    if dev.type=='cuda' and not torch.cuda.is_bf16_supported():raise SystemExit('Native BF16 GPU required')
    if dev.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    archs=args.architectures;tasks=args.tasks;seeds=args.seeds;steps=args.steps;batch=args.batch;reps=args.reps;warm=args.warmup;lengths=args.lengths;batches=args.batches;smoke=args.profile=='smoke'
    if args.mqar_source=='upstream' and 'mqar' in tasks and not args.skip_quality:
        from .tasks import verify_upstream
        verify_upstream()
    meta=metadata(dev);label=re.sub(r'[^a-zA-Z0-9_.-]+','_',args.label or meta.get('gpu','cpu'))
    protocol={k:v for k,v in vars(args).items() if k not in ('resume','allow_failures','label')};protocol.update(archs=archs,seeds=seeds,steps=steps,batch=batch,reps=reps,lengths=lengths,batches=batches)
    folder=ROOT/'results/lab'/label/(args.profile+'-'+digest([protocol,meta]));cases=folder/'cases';cases.mkdir(parents=True,exist_ok=True);(folder/'metadata.json').write_text(json.dumps({'hardware':meta,'protocol':protocol},indent=2,default=str));print('Results:',folder,flush=True)
    configs=list(config_grid(args,archs))
    legacy_archs=[a for a in ('full','linear','sharp','product','dsa') if a in archs] if args.legacy and 'mqar' in tasks else []
    kernel_dims=(16,32,64) if args.profile=='extended' else (32,)
    kernel_count=len(kernel_dims)*len(batches) if not args.skip_performance and dev.type=='cuda' and 'product' in archs else 0
    performance_count=len(archs)*len(lengths)*len(batches) if not args.skip_performance else 0
    quality_count=len(configs)*len(tasks)*len(seeds) if not args.skip_quality else 0
    legacy_count=len(legacy_archs)*len(seeds) if not args.skip_quality else 0
    total=kernel_count+performance_count+quality_count+legacy_count
    print(f'План: {performance_count} performance, {kernel_count} kernel, {quality_count} quality, {legacy_count} legacy; всего {total}. Batch train={batch}, performance={batches}, контексты={lengths}, прогрев={warm}, повторы={reps}',flush=True)
    errors=0;completed=0
    def run(kind,config,params,fn):
        nonlocal errors,completed
        completed+=1
        tag={'kind':kind,'config':asdict(config),'params':params};path=cases/(digest(tag)+'.json')
        if args.resume and path.exists() and json.loads(path.read_text())['status']=='ok':
            print(f'[{completed}/{total}] skip {kind} {config.arch} {params}',flush=True);return
        print(f'[{completed}/{total}]',kind,config.arch,params,flush=True);case_start=time.perf_counter()
        try: row={**tag,'status':'ok','rows':fn()}
        except torch.OutOfMemoryError as e: row={**tag,'status':'oom','error':str(e)}
        except Exception as e:
            import traceback
            row={**tag,'status':'error','error':str(e),'traceback':traceback.format_exc()};errors+=1;print(row['traceback'],flush=True)
        row['case_seconds']=time.perf_counter()-case_start
        print(f"[{completed}/{total}] {row['status']} {row['case_seconds']:.2f} s",flush=True)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,default=str));tmp.replace(path);gc.collect()
        if dev.type=='cuda':torch.cuda.empty_cache()
    if not args.skip_performance:
        if dev.type=='cuda' and 'product' in archs:
            for d in kernel_dims:
                for b in batches:
                    c=Config('product',head_dim=d)
                    run('kernel',c,{'head_dim':d,'batch':b},lambda:product_kernel_bench(d,b,4,dev,reps,warm))
        # Только базовые формы для полной сетки; iso-state скорость измеряется на обученной модели.
        for c in configs:
            if c!=next(x for x in configs if x.arch==c.arch):continue
            for n in lengths:
                for b in batches:run('performance',c,{'length':n,'batch':b},lambda:perf(c,n,b,dev,reps,warm))
    if not args.skip_quality:
        for c in configs:
            for task in tasks:
                for seed in seeds:run('quality',c,{'task':task,'seed':seed},lambda:quality(c,task,seed,dev,steps,batch,smoke,len(seeds),reps,mqar_source=args.mqar_source,warm=warm,long_eval=args.long_eval))
        if legacy_archs:
            for arch in legacy_archs:
                c=Config(arch,width=64 if smoke else 128,heads=2 if smoke else 4,layers=1 if smoke else 2,mqar_hint=args.legacy_hint)
                for seed in seeds:run('legacy_mqar',c,{'seed':seed},lambda:quality(c,'mqar',seed,dev,steps,batch,smoke,len(seeds),reps,legacy=True,mqar_source=args.mqar_source,warm=warm,long_eval=args.long_eval))
    report(folder);print('Done:',folder,'errors:',errors,flush=True);return int(errors>0 and not args.allow_failures)
