"""Reconcile trained checkpoints, held-out denominators and benchmark artifacts."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scale_bench import MODES, OUT, save

LABELS = dict(linear="ELU+1", decay="ELU+1 × 0,99", sharp="Линейное sharp", window="Окно 64",
              hybrid="Гибрид", dsa="DSA top-16")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def percent(row, numerator="correct", denominator="queries"):
    return 100*int(row[numerator])/int(row[denominator])


def main():
    rows, meta, history, checksums = [], [], [], []
    expected = {(r["split"], str(r["length"]), str(r["keys"])):r
                for r in json.loads((Path("data/mqar-v1/manifest.json")).read_text())["shards"]
                if r["split"] != "train"}
    previous = read(Path("results/recall/by-seed.csv"))
    for mode in MODES:
        for size in (("base", "large", "xl") if mode in ("dsa", "hybrid", "sharp") else ("base", "large")):
            seeds = (73,101,137) if size == "large" and mode in ("dsa", "hybrid", "sharp") else (73,)
            for seed in seeds:
                folder = Path("runs/scale-v1") / f"{mode}-{size}-s{seed}"
                scores = read(folder / "scores.csv")
                assert len(scores) == len(expected)
                assert {(r["split"], r["length"], r["keys"]) for r in scores} == set(expected)
                for r in scores:
                    spec = expected[r["split"], r["length"], r["keys"]]
                    assert int(r["queries"]) == spec["keys"]*spec["examples"]
                    assert int(r["examples"]) == spec["examples"]
                    assert int(r["exact_sequences"])*spec["keys"] <= int(r["correct"]) <= int(r["queries"])
                    assert (r["model"], r["size"], int(r["seed"])) == (mode, size, seed)
                    if size == "base" and r["split"] == "test" and not (folder / "final.pt").exists():
                        ref = next(x for x in previous if (x["model"],x["seed"],x["keys"])==(mode,str(seed),r["keys"]))
                        assert r["correct"] == ref["correct"]
                    rows.append(dict(**r, accuracy_pct=percent(r), exact_pct=percent(r,"exact_sequences","examples")))
                if not (folder / "final.pt").exists():
                    folder = Path("runs") / f"{mode}-s{seed}-1200x16"
                ckpt = folder / "final.pt"
                digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                checksums.append(f"{digest}  {ckpt}\n")
                info = json.loads((folder / "meta.json").read_text())
                meta.append(dict(model=mode,size=size,seed=seed,params=info["parameters"],steps=info["steps"],
                                 batch=info["batch"],gpu=info["gpu"],train_seconds=info["train_seconds"],
                                 train_peak_alloc_mib=info["train_peak_alloc_mib"],checkpoint=str(ckpt)))
                logs = read(folder / "train.csv")
                assert int(logs[-1]["step"]) == 1200
                history.extend(dict(model=mode,size=size,seed=seed,**r) for r in logs)
    save("scores.csv", rows)
    save("runs.csv", meta)
    save("training.csv", history)
    (OUT / "checkpoints.sha256").write_text("".join(checksums))
    aggregates = []
    for mode in MODES:
        for size in (("base", "large", "xl") if mode in ("dsa", "hybrid", "sharp") else ("base", "large")):
            for split, length, keys in expected:
                group = [r for r in rows if (r["model"],r["size"],r["split"],r["keys"],r["length"])
                         == (mode,size,split,keys,length)]
                acc = [r["accuracy_pct"] for r in group]
                aggregates.append(dict(model=mode,size=size,split=split,length=length,keys=keys,seeds=len(group),
                                       mean_acc_pct=np.mean(acc),min_acc_pct=min(acc),max_acc_pct=max(acc),
                                       mean_exact_pct=np.mean([r["exact_pct"] for r in group])))
    save("summary.csv", aggregates)

    for r in read(OUT / "paired-gap.csv"):
        if r["condition"] == "original":
            ref = next(x for x in rows if (x["model"], x["size"], x["seed"], x["split"], x["keys"])
                       == (r["model"], "large", "73", "test", r["keys"]))
            assert abs(float(r["accuracy_pct"]) - ref["accuracy_pct"]) < 1e-4

    fig, axes = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    colors = {"sharp":"#288165","hybrid":"#be782b","dsa":"#465ba1"}
    for mode,color in colors.items():
        loads = (32,128,192)
        scores = [next(r for r in aggregates if (r["model"],r["size"],r["split"],int(r["keys"])) ==
                       (mode,"large","long",k)) for k in loads]
        for ax, metric in zip(axes,("mean_acc_pct","mean_exact_pct")):
            ax.plot(range(3),[r[metric] for r in scores],marker="o",linewidth=2.2,color=color,label=LABELS[mode])
    for ax in axes:
        ax.set_xticks(range(3), ["32","128","192"])
        ax.set_xlabel("Пар ключ–значение на 768 токенов")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_title("Верные ответы, %")
    axes[0].set_ylim(92,100.6)
    axes[1].set_title("Последовательности без ошибок, %")
    axes[1].set_ylim(-2,103)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT/"long-recall.png", dpi=180)
    plt.close(fig)

    times = read(OUT / "forward.csv") + read(OUT / "forward-xl.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for mode, color in colors.items():
        scores = [next(r for r in rows if (r["model"], r["size"], r["seed"], r["split"], r["keys"])
                       == (mode, size, "73", "long", "192")) for size in ("base", "large", "xl")]
        latency = [next(float(r["p50_ms"]) for r in times if (r["model"], r["size"], r["length"])
                        == (mode, size, "768")) for size in ("base", "large", "xl")]
        axes[0].plot(range(3), [r["accuracy_pct"] for r in scores], color=color, marker="o", label=LABELS[mode])
        axes[1].plot(range(3), latency, color=color, marker="o")
    for ax in axes:
        ax.set_xticks(range(3), ["128 × 2", "256 × 4", "384 × 6"])
        ax.set_xlabel("Ширина × число слоёв")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Верные ответы при 192 ключах, %")
    axes[0].set_ylim(65,102)
    axes[1].set_title("Медиана forward, мс · 32 ключа")
    axes[1].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT/"scaling.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
