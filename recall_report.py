"""Summarize paired MQAR results and render the figure used in the report."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = {
    "linear": ("ELU+1", "#475569", "o"),
    "decay": ("ELU+1, λ=0.99", "#a16207", "s"),
    "sharp": ("Избирательное линейное", "#167259", "^"),
    "dsa": ("DSA top-16", "#4856ae", "D"),
}
SEEDS = (73, 101, 137)
KEYS = (8, 32, 128)
COUNTS = ("queries", "correct", "swap_correct", "both_correct", "swap_old_answer")


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results/recall"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    by_load, by_lag, metadata, history = [], [], [], []
    raw_fields = ["model", "seed", "keys", "example", "lag_min", "lag_max", *COUNTS]
    with gzip.open(args.out / "paired-examples.csv.gz", "wt", newline="") as raw:
        writer = csv.DictWriter(raw, fieldnames=raw_fields, lineterminator="\n")
        writer.writeheader()
        for mode in MODES:
            for seed in SEEDS:
                folder = args.runs / f"{mode}-s{seed}-1200x16"
                meta = json.loads((folder / "meta.json").read_text())
                assert meta["model"] == mode and meta["seed"] == seed
                assert meta["steps"] == 1200 and meta["batch"] == 16 and meta["eval_size"] == 512
                metadata.append(meta)
                with (folder / "train.csv").open() as f:
                    training = list(csv.DictReader(f))
                    assert int(training[-1]["step"]) == meta["steps"]
                    history.extend(dict(model=mode, seed=seed, **r) for r in training)
                per_load = defaultdict(lambda: np.zeros(5, dtype=np.int64))
                per_lag = defaultdict(lambda: np.zeros(5, dtype=np.int64))
                per_example = defaultdict(int)
                with (folder / "test.csv").open() as f:
                    for raw_row in csv.DictReader(f):
                        r = {k: int(v) for k, v in raw_row.items()}
                        writer.writerow(dict(model=mode, seed=seed, **r))
                        vals = np.array([r[k] for k in COUNTS])
                        per_load[r["keys"]] += vals
                        per_lag[r["keys"], r["lag_min"], r["lag_max"]] += vals
                        per_example[r["keys"], r["example"]] += r["queries"]
                for k in KEYS:
                    assert all(per_example[k, j] == k for j in range(meta["eval_size"]))
                    vals = per_load[k]
                    by_load.append(dict(model=mode, seed=seed, keys=k, **dict(zip(COUNTS, vals))))
                for (k, lo, hi), vals in sorted(per_lag.items()):
                    by_lag.append(dict(model=mode, seed=seed, keys=k, lag_min=lo, lag_max=hi,
                                       **dict(zip(COUNTS, vals))))
    save_csv(args.out / "by-seed.csv", by_load)
    save_csv(args.out / "by-distance.csv", by_lag)
    save_csv(args.out / "training.csv", history)
    save_csv(args.out / "runs.csv", metadata)
    means = []
    for mode in MODES:
        for k in KEYS:
            rows = [r for r in by_load if r["model"] == mode and r["keys"] == k]
            percentages = np.array([[100*r[c]/r["queries"] for c in COUNTS[1:]] for r in rows])
            means.append(dict(model=mode, keys=k, accuracy_pct=percentages[:, 0].mean(),
                              min_seed_pct=percentages[:, 0].min(), max_seed_pct=percentages[:, 0].max(),
                              swap_accuracy_pct=percentages[:, 1].mean(), both_correct_pct=percentages[:, 2].mean(),
                              swap_old_answer_pct=percentages[:, 3].mean()))
    save_csv(args.out / "summary.csv", means)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for mode, (label, color, marker) in MODES.items():
        rows = [r for r in means if r["model"] == mode]
        axes[0].plot(range(3), [r["accuracy_pct"] for r in rows], marker=marker, color=color, label=label)
        if mode not in ("sharp", "dsa"):
            continue
        points = []
        for lo in (0, 64, 128, 256):
            subset = [r for r in by_lag if r["model"] == mode and r["keys"] == 32 and r["lag_min"] == lo]
            points.append(100*sum(r["correct"] for r in subset)/sum(r["queries"] for r in subset))
        axes[1].plot(range(4), points, marker=marker, color=color)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.06, 135)
    axes[0].set_yticks([0.1, 1, 10, 100], ["0,1", "1", "10", "100"])
    axes[0].axhline(100/512, color="#8996a6", linestyle=":", linewidth=1)
    axes[1].set_ylim(82, 102)
    axes[1].set_yticks([85, 90, 95, 100])
    axes[1].set_ylabel("Верные ответы, %")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Верные ответы, % · логарифмическая шкала")
    axes[0].set_xticks(range(3), ["8", "32", "128"])
    axes[0].set_xlabel("Пар ключ–значение")
    axes[1].set_xticks(range(4), ["0–63", "64–127", "128–255", "256–511"])
    axes[1].set_xlabel("Токенов от записи значения до запроса")
    axes[0].set_title("Точность воспроизведения")
    axes[1].set_title("Дальность памяти при 32 ключах")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(args.out / "quality.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
