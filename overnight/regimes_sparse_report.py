"""Summarize paired dense/DSA timings and validate all reported replay checks."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("results/attention-regimes/sparse-decode")


def read(name):
    return json.loads((ROOT/name).read_text())


def main():
    rows=[]
    for size in ("base","300m"):
        for b in (1,4):
            for t in (1024,10240):
                for seed,stream_seed in zip((2231,3929),(921,1183)):
                    row=dict(size=size,batch=b,context=t,seed=seed,stream_seed=stream_seed)
                    for mode in ("full","dsa"):
                        run=read(f"{mode}-{size}-b{b}-t{t}-s{seed}.json")
                        assert len(run["checks"])==2 and all(r["tokens"]==b*8 for r in run["checks"])
                        row[mode+"_ms"]=run["median_ms_per_step"]["graph"]
                        row[mode+"_eager_ms"]=run["median_ms_per_step"]["eager"]
                    stream=read(f"stream-{size}-b{b}-t{t}-s{stream_seed}.json")
                    assert stream["correct"]==stream["total"]==b*64
                    row["growing_dsa_ms"]=stream["median_ms_per_step"]
                    row["speedup"]=row["full_ms"]/row["dsa_ms"]
                    rows.append(row)
    with (ROOT/"decode.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(7.4,3.8),layout="constrained")
    names=[]
    for n,(size,b) in enumerate([(s,b) for s in ("base","300m") for b in (1,4)]):
        names.append(f"{'27M' if size=='base' else '306M'} · batch {b}")
        for t,offset,color in [(1024,-.17,"#6688a0"),(10240,.17,"#26744d")]:
            ratios=[r['speedup'] for r in rows if (r['size'],r['batch'],r['context'])==(size,b,t)]
            med=statistics.median(ratios)
            ax.bar(n+offset,med,width=.31,color=color,label=f"{t:,} tokens" if n==0 else None)
            ax.text(n+offset,med+.04,f"{med:.2f}×",ha="center",fontsize=9)
    ax.set_xticks(range(len(names)),names)
    ax.set_ylabel("Dense time / DSA time")
    ax.axhline(1,color="#333",lw=1,ls="--")
    ax.set_ylim(0,2.4)
    ax.legend(frameon=False,loc="upper left")
    ax.set_title("Cached generation on RTX A4000 · both CUDA graphs")
    fig.savefig(ROOT/"decode.png",dpi=165)
    plt.close(fig)
    for seed in (2231,3929):
        for mode in ("full","dsa"):
            path=ROOT/f"request-{mode}-300m-s{seed}.json"
            if path.exists():
                run=read(path.name)
                assert all(x["tokens"]==4*64 for x in run["checks"])
                print(mode,seed,"request median ms",round(statistics.median(run["request_prefill_and_decode_ms"]),2))


if __name__=="__main__":
    main()
