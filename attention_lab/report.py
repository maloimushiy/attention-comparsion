"""Отчёт по фактическим измерениям. Не смешиваем GPU, длины и задачи."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def pareto(rows):
    def dominates(a,b):
        x=(a['accuracy'],-a['state_bytes'],-a['decode_ms']); y=(b['accuracy'],-b['state_bytes'],-b['decode_ms'])
        return all(i>=j for i,j in zip(x,y)) and any(i>j for i,j in zip(x,y))
    return [r for r in rows if not any(dominates(o,r) for o in rows)]


def write_csv(path,rows):
    cols=sorted(set().union(*(r.keys() for r in rows))) if rows else ['status']
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)


def report(folder):
    folder=Path(folder); entries=[json.loads(p.read_text()) for p in sorted((folder/'cases').glob('*.json'))]
    quality=[]; perf=[]; failures=[]; kernels=[]
    for r in entries:
        if r['status']!='ok': failures.append(r); continue
        for row in r['rows']:
            (quality if r['kind'] in ('quality','legacy_mqar') else kernels if r['kind']=='kernel' else perf).append(row)
    write_csv(folder/'kernel.csv',kernels);write_csv(folder/'quality.csv',quality); write_csv(folder/'performance.csv',perf); write_csv(folder/'failures.csv',failures)
    groups=defaultdict(list)
    for r in quality:
        if r['split'] not in ('test','long') or 'decode_ms' not in r: continue
        groups[r['config_id'],r['task'],r['length'],r['difficulty'],r['split'],r.get('inference_batch',1)].append(r)
    agg=[]
    for key,rs in groups.items():
        first=rs[0]; expected=first['expected_seeds']
        if len({r['seed'] for r in rs})!=expected: continue
        a={k:first[k] for k in ('config_id','arch','backend','task','length','difficulty','split','state_bytes','parameters','hint')}
        a.update(inference_batch=first.get('inference_batch',1),accuracy=mean(r['accuracy'] for r in rs),exact_match=mean(r['exact_match'] for r in rs),decode_ms=mean(r['decode_ms'] for r in rs),seeds=expected)
        agg.append(a)
    groups=defaultdict(list)
    for r in agg: groups[r['task'],r['length'],r['difficulty'],r['split'],r['hint'],r['inference_batch']].append(r)
    frontier=[]; iso=[]
    for g,rs in groups.items():
        frontier.extend(pareto(rs))
        for kib in (16,32,64,128,256,512,1024,2048,4096):
            eligible=[r for r in rs if r['state_bytes']<=kib*1024]
            for r in eligible: iso.append({**r,'budget_bytes':kib*1024,'budget_utilization':r['state_bytes']/(kib*1024)})
    write_csv(folder/'quality_mean.csv',agg);write_csv(folder/'pareto.csv',frontier);write_csv(folder/'iso_state.csv',iso);write_csv(folder/'iso_state_matched_10pct.csv',[r for r in iso if r['budget_utilization']>=.9])
    if not agg and not perf: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=folder/'plots';plots.mkdir(exist_ok=True)
    for i,(g,rs) in enumerate(groups.items()):
        fig,ax=plt.subplots(figsize=(8,5))
        for r in rs:
            ax.scatter(r['state_bytes']/1024,r['accuracy']*100,s=30+min(160,r['decode_ms']*10));ax.annotate(r['arch'],(r['state_bytes']/1024,r['accuracy']*100),fontsize=7)
        p=pareto(rs);ax.scatter([r['state_bytes']/1024 for r in p],[r['accuracy']*100 for r in p],facecolors='none',edgecolors='black',s=110,label='3D Pareto')
        ax.set(xscale='log',xlabel=f'State KiB (batch={g[5]})',ylabel='Token accuracy (%)',title=f'{g[0]} N={g[1]} difficulty={g[2]} {g[3]} hint={g[4]}');ax.legend();fig.tight_layout();fig.savefig(plots/f'pareto_{i:03}.png',dpi=130);plt.close(fig)
    for batch in sorted({r['batch'] for r in perf}):
        subset=[r for r in perf if r['batch']==batch]
        for metric in ('train_tokens_s','prefill_ms','decode_ms','peak_train_bytes','state_bytes'):
            if not any(r.get(metric) is not None and r[metric]>0 for r in subset): continue
            fig,ax=plt.subplots(figsize=(8,5));configs=defaultdict(list)
            for r in subset: configs[r['config_id']].append(r)
            if len({r['length'] for r in subset})==1:
                rows=[r for r in subset if r.get(metric) is not None and r[metric]>0]
                ax.barh([r['arch'] for r in rows],[r[metric] for r in rows]);ax.invert_yaxis()
                ax.set(xlabel=metric,title=f'Context {subset[0]["length"]}, batch {batch}')
            else:
                for rs in configs.values():
                    rs=sorted((r for r in rs if r.get(metric) is not None and r[metric]>0),key=lambda r:r['length'])
                    if rs:ax.plot([r['length'] for r in rs],[r[metric] for r in rs],marker='o',label=rs[0]['arch']+' '+rs[0]['backend'])
                ax.set(xscale='log',yscale='log',xlabel='Context tokens',ylabel=metric,title=f'Batch {batch}');ax.legend(fontsize=6)
            fig.tight_layout();fig.savefig(plots/f'{metric}_b{batch}.png',dpi=130);plt.close(fig)
