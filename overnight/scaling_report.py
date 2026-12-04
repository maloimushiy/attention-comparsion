"""Aggregate the four-model experiments and render reproducible loss curves."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/scaling")
MODELS = [(mode,scale) for scale in ("base","300m") for mode in ("full","hybrid")]
PAPER_NAMES = {"full":"Полное","hybrid":"Гибрид"}
SIZES = {"base":"27M","300m":"306M"}


def write_csv(name, rows):
    if not rows:
        raise ValueError(f"No records for {name}")
    with (ROOT/name).open("w") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def get_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def curves(final):
    rows = []
    fingerprints = set()
    anchors = {}
    for mode,scale in MODELS:
        folder = ROOT/"curves"/f"{mode}-{scale}"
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
            ax.plot([x["tokens"]/1e6 for x in r],[x[metric] for x in r],
                    marker="o" if mode=="full" else "s",markersize=3,
                    linestyle="-" if mode=="full" else "--", color=colors[scale],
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
                                        (task,ans["idx"]) not in contaminated])
                m = np.array(metrics)
                clean = m[m[:,3]==1]
                out.append(dict(mode=mode,scale=scale,phase=phase,task=task,n=len(m),
                                letter_hits=m[:,0].sum(),length_norm_hits=m[:,1].sum(),pmi_hits=m[:,2].sum(),
                                clean_n=len(clean),clean_letter_hits=clean[:,0].sum(),
                                clean_norm_hits=clean[:,1].sum(),clean_pmi_hits=clean[:,2].sum()))
    write_csv("ten-benchmarks.csv",out)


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


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial",action="store_true",help="Render observed validation curves while runs are active")
    args=p.parse_args()
    figure(curves(not args.partial))
    if not args.partial:
        benchmark_table()
        performance()
