"""Aggregate the six-model experiments and render reproducible loss curves."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path("results/scaling")
MODELS = [(mode,scale) for scale in ("base","300m") for mode in ("full","hybrid","dsa")]
PAPER_NAMES = {"full":"Полное","hybrid":"Гибрид","dsa":"DSA"}
SIZES = {"base":"27M","300m":"306M"}


def write_csv(name, rows):
    if not rows:
        raise ValueError(f"No records for {name}")
    with (ROOT/name).open("w") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def get_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def collect_curves(run_root, partial):
    for mode,scale in MODELS:
        source = run_root / f"{mode}-{scale}-s723"
        if partial and not (source/"config.json").exists():
            continue
        dest = ROOT/"curves"/f"{mode}-{scale}"
        dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source/"config.json",dest/"config.json")
        for record in (source/"metrics").glob("step-*.json"):
            shutil.copyfile(record,dest/record.name)


def curves(final):
    rows = []
    fingerprints = set()
    anchors = {}
    for mode,scale in MODELS:
        folder = ROOT/"curves"/f"{mode}-{scale}"
        if not (folder/"config.json").exists() and not final:
            continue
        cfg = json.loads((folder/"config.json").read_text())
        fingerprints.add((tuple(sorted(cfg["sources"].items())),cfg["tokenizer_sha256"],cfg["data_seed"]))
        last = 0
        for file in sorted(folder.glob("step-*.json")):
            r = json.loads(file.read_text())
            w,p = [r["validation"][d] for d in ("fineweb","pg19")]
            signature = (tuple(w["starts"]),tuple(p["starts"]))
            anchors.setdefault("val",signature)
            assert anchors["val"]==signature
            last = r["step"]
            rows.append(dict(mode=mode,scale=scale,params=cfg["params"],step=last,tokens=r["tokens"],
                             fineweb_nll=w["nll"],pg19_nll=p["nll"],mixture_nll=.775*w["nll"]+.225*p["nll"],
                             approximate_flops=6*cfg["params"]*r["tokens"],elapsed_s=r.get("seconds",0)))
        if final:
            assert last == 6400, (mode,scale,last)
    assert len(fingerprints)==1, "Training data/tokenizer mismatch"
    write_csv("loss.csv",rows)
    return rows


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout="constrained")
    colors = {"base":"#237a77","300m":"#a84922"}
    for ax,metric,title in zip(axes,("fineweb_nll","pg19_nll"),("FineWeb-Edu","PG-19")):
        for mode,scale in MODELS:
            r=[x for x in rows if x["mode"]==mode and x["scale"]==scale and x["step"]]
            if not r:
                continue
            ax.plot([x["tokens"]/1e6 for x in r],[x[metric] for x in r],
                    marker={"full":"o","hybrid":"s","dsa":"^"}[mode],markersize=3,
                    linestyle={"full":"-","hybrid":"--","dsa":":"}[mode], color=colors[scale],
                    label=f"{SIZES[scale]} · {PAPER_NAMES[mode].lower()}")
        ax.set_xscale("log",base=2)
        ax.set_xticks([1,2,4,8,16,32,64],labels=["1","2","4","8","16","32","64"])
        ax.set_xlabel("Обучающие токены, млн")
        ax.set_title(title)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Validation loss, нат/токен")
    axes[1].legend(frameon=False,fontsize=9)
    fig.savefig(ROOT/"loss.png",dpi=180)
    plt.close(fig)


def benchmark_table():
    out = []
    changes = []
    previous = {}
    overlap = json.loads((ROOT/"benchmarks/overlap.json").read_text())["flagged"]
    for mode,scale in MODELS:
        for phase in ("pretrain","sft"):
            label = f"{mode}-{scale}" + ("-sft" if phase=="sft" else "")
            base = ROOT/"benchmarks"
            choices = get_jsonl(base/f"{label}-letter.jsonl")
            answers = get_jsonl(base/f"{label}-answers.jsonl")
            contaminated = {tuple(x) for k,v in overlap.items() if k!="sft" or phase=="sft" for x in v}
            assert len(choices)==len(answers)==1252
            tasks = sorted({r["task"] for r in answers})
            for task in tasks:
                metrics = []
                for letter,ans in zip(choices,answers):
                    assert (letter["idx"],letter["task"],letter["gold"]) == (ans["idx"],ans["task"],ans["gold"])
                    if ans["task"] == task:
                        metrics.append([letter["correct"],ans["norm"]["correct"],ans["pmi"]["correct"],
                                        (task,ans["idx"]) not in contaminated, 1/len(ans["norm"]["scores"])])
                m = np.array(metrics)
                clean = m[m[:,3]==1]
                if phase=="pretrain":
                    previous[(mode,scale,task)] = m[:,:3].copy()
                else:
                    diff = m[:,:3]-previous[(mode,scale,task)]
                    rng = np.random.default_rng(20261204)
                    sampled = rng.integers(len(m),size=(2000,len(m)))
                    intervals = np.quantile(diff[sampled].mean(axis=1),[.025,.975],axis=0)
                    for i, method in enumerate(("letter","length_norm","pmi")):
                        changes.append(dict(mode=mode,scale=scale,task=task,method=method,
                                        n=len(m),diff_pp=100*diff[:,i].mean(),
                                        paired_lo_pp=100*intervals[0,i],paired_hi_pp=100*intervals[1,i]))
                out.append(dict(mode=mode,scale=scale,phase=phase,task=task,n=len(m),
                                letter_hits=int(m[:,0].sum()),length_norm_hits=int(m[:,1].sum()),pmi_hits=int(m[:,2].sum()),
                                chance_accuracy=m[:,4].mean(),clean_n=len(clean),clean_letter_hits=int(clean[:,0].sum()),
                                clean_norm_hits=int(clean[:,1].sum()),clean_pmi_hits=int(clean[:,2].sum())))
    write_csv("ten-benchmarks.csv",out)
    write_csv("ten-benchmarks-sft-change.csv",changes)


def performance():
    results=[]
    for mode,scale in MODELS:
        data=json.loads((ROOT/"performance"/f"{mode}-{scale}.json").read_text())
        for row in data["results"]:
            results.append(dict(mode=mode,scale=scale,phase=row["phase"],protocol=row.get("protocol","inference"),ctx=row["context"],batch=row["batch"],
                                microbatch=row.get("microbatch",""),p20_ms=row["p20_ms"],p50_ms=row["p50_ms"],
                                p80_ms=row["p80_ms"],tokens_s=row["tokens_s"],peak_mib=row["peak_mib"],
                                reserved_peak_mib=row["reserved_peak_mib"],cache_mib=row.get("cache_mib",""),repetitions=row["repeats"]))
    write_csv("performance.csv",results)


def model_summary():
    """Join the six final checkpoints to the exact weights used by every evaluation."""
    sft = ROOT.parent/"overnight"/"scaling-sft"
    heldout = ROOT.parent/"overnight"/"scaling-heldout"
    metrics = list(csv.DictReader((sft/"metrics.csv").open()))
    benchmarks = list(csv.DictReader((ROOT/"ten-benchmarks.csv").open()))
    curves = list(csv.DictReader((ROOT/"loss.csv").open()))
    weights = {(r["mode"], r["scale"], r["stage"]):r["sha256"]
               for r in csv.DictReader((ROOT/"weights.csv").open())}
    rows = []
    for mode,scale in MODELS:
        name = f"{mode}-{scale}"
        final = next(r for r in curves if (r["mode"],r["scale"],r["step"]) == (mode,scale,"6400"))
        held = json.loads((heldout/f"{name}-s723"/"step-006400.json").read_text())
        tuning = json.loads((sft/f"{name}-train.json").read_text())
        assert held["checkpoint_sha256"] == tuning["base_sha256"] == weights[mode,scale,"pretrain"]
        assert tuning["output_sha256"] == weights[mode,scale,"sft"]
        assert int(final["tokens"]) == held["predictions"] == 65536000
        assert int(final["params"]) == held["parameters"]
        row = dict(model=name, params=held["parameters"], pretrain_tokens=held["predictions"],
                   fineweb_val_nll=final["fineweb_nll"], pg19_val_nll=final["pg19_nll"])
        for suite, value in held["suites"].items():
            for ctx in (1024,2048,10240):
                row[f"{suite}_test_ppl_{ctx}"] = value["scores"][str(ctx)]["ppl"]
        for phase in ("pretrain","sft"):
            tasks = [r for r in benchmarks if (r["mode"],r["scale"],r["phase"]) == (mode,scale,phase)]
            assert len(tasks) == 10 and sum(int(r["n"]) for r in tasks) == 1252
            for metric in ("letter","length_norm","pmi"):
                row[f"{phase}_{metric}_macro"] = np.mean([int(r[metric+"_hits"])/int(r["n"]) for r in tasks])
            stage = "base" if phase == "pretrain" else "sft"
            instructions = next(r for r in metrics if r["model"] == name and r["stage"] == stage)
            row[f"{phase}_exact_calls_out_of_192"] = round(float(instructions["exact"])*192)
            row[f"{phase}_ifeval_prompts_out_of_32"] = round(float(instructions["ifeval_prompt"])*32)
        rows.append(row)
    write_csv("model-summary.csv",rows)


def score_figures():
    import matplotlib.pyplot as plt
    data = list(csv.DictReader((ROOT/"ten-benchmarks.csv").open()))
    tasks = sorted({r["task"] for r in data})
    columns = [(m,s,ph) for m,s in MODELS for ph in ("pretrain","sft")]
    values = {(r["task"],r["mode"],r["scale"],r["phase"]):100*int(r["length_norm_hits"])/int(r["n"]) for r in data}
    matrix = np.array([[values[(t,)+col] for col in columns] for t in tasks])
    fig,ax = plt.subplots(figsize=(13,5.4),layout="constrained")
    im = ax.imshow(matrix,vmin=0,vmax=100,cmap="YlGnBu",aspect="auto")
    ax.set_yticks(range(len(tasks)),labels=tasks)
    ax.set_xticks(range(len(columns)),labels=[f"{SIZES[s]}\n{PAPER_NAMES[m]}\n{('SFT' if ph=='sft' else 'LM')}" for m,s,ph in columns])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j,i,f"{matrix[i,j]:.0f}",ha="center",va="center",color="white" if matrix[i,j]>55 else "#152b34")
    for x in np.arange(1.5,len(columns)-1,2):
        ax.axvline(x,color="white",linewidth=2)
    fig.colorbar(im,ax=ax,label="Верный вариант по вероятности ответа, %",shrink=.8)
    fig.savefig(ROOT/"benchmarks.png",dpi=180)
    plt.close(fig)
    perf = list(csv.DictReader((ROOT/"performance.csv").open()))
    fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax,phase,title in zip(axes,("optimizer_step","prefill","decode"),("Шаг обучения","Prefill · batch 1","Decode · batch 1")):
        for mode,scale in MODELS:
            scope = [r for r in perf if r["mode"] == mode and r["scale"] == scale]
            wanted = phase
            label = f"{SIZES[scale]} {PAPER_NAMES[mode].lower()}"
            if phase == "decode" and not any(r["phase"] == "decode" for r in scope):
                wanted = "decode_recompute"
                label += " · пересчёт"
            selected = sorted((r for r in scope if r["phase"] == wanted and
                               (r["protocol"] == "common" if phase == "optimizer_step" else r["batch"] == "1")),
                              key=lambda r: int(r["ctx"]))
            if len(selected) != 3:
                raise ValueError(f"{mode}/{scale} missing timing rows for {wanted}")
            ax.plot([int(r["ctx"]) for r in selected],[float(r["tokens_s"]) for r in selected],
                    color="#237a77" if scale=="base" else "#a84922",linestyle={"full":"-","hybrid":"--","dsa":":"}[mode],
                    marker={"full":"o","hybrid":"s","dsa":"^"}[mode],label=label)
        ax.set_xscale("log",base=2)
        ax.set_xticks([1024,2048,10240],labels=["1k","2k","10k"])
        ax.set_yscale("log")
        ax.set_xlabel("Контекст, токены")
        ax.set_title(title)
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Токены в секунду")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for ax,ticks in zip(axes,((6000,10000,20000,40000,60000),
                              (20000,40000,80000,160000,320000),(35,50,70,100,150))):
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k" if v >= 1000 else f"{v:g}"))
    handles,labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=6,frameon=False,fontsize=8)
    fig.savefig(ROOT/"throughput.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial",action="store_true",help="Render observed validation curves while runs are active")
    p.add_argument("--run-root",type=Path,help="Collect metric JSONs from the training directory before plotting")
    args=p.parse_args()
    if args.run_root:
        collect_curves(args.run_root,args.partial)
    figure(curves(not args.partial))
    if not args.partial:
        benchmark_table()
        performance()
        score_figures()
        model_summary()
