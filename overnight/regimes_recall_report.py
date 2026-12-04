"""Summarize paired MQAR results and sequence-clustered uncertainty."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


OUT = Path("results/attention-regimes/recall")
LABEL = {
    "full": "Full softmax",
    "dsa": "Native DSA, top 16",
    "linear": "Linear ELU+1",
    "sharp": "Linear sharp, 32 features",
    "hot8": "Linear hot, 32 features",
    "product": "Linear product, 256 features",
}
FIELDS = ("correct", "exact", "swap_correct", "both_correct", "stale")


def csv_out(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    grouped = defaultdict(list)
    with gzip.open(OUT / "sequences.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = (int(r["length"]), int(r["keys"]), r["mode"], int(r["seed"]))
            assert int(r["example"]) == len(grouped[key])
            grouped[key].append([int(r[field]) for field in FIELDS])
    seeds = sorted({s for _, _, _, s in grouped})
    assert seeds == [73, 101, 137]
    by_seed, summary, deltas = [], [], []
    selected = json.loads((OUT / "selection.json").read_text())["winner"]
    for t, k in sorted({(t, k) for t, k, _, _ in grouped}):
        modes = list(dict.fromkeys(["full", "dsa", "linear", "sharp", selected]))
        num = len(grouped[t, k, "full", seeds[0]])
        boot = np.random.default_rng(41197 + t + k).integers(num, size=(5000, num))
        arrays = {}
        for mode in modes:
            scores = []
            for s in seeds:
                vs = np.array(grouped[t, k, mode, s], dtype=np.float64)
                assert vs.shape == (num, len(FIELDS))
                assert ((0 <= vs) & (vs <= [k, 1, k, k, k])).all()
                assert (vs[:, 3] <= np.minimum(vs[:, 0], vs[:, 2])).all()
                scores.append(100 * vs / [k, 1, k, k, k])
                by_seed.append(
                    dict(
                        length=t,
                        keys=k,
                        mode=mode,
                        seed=s,
                        examples=num,
                        queries=num * k,
                        **dict(zip(FIELDS, scores[-1].mean(0))),
                    )
                )
            arrays[mode] = np.mean(scores, axis=0)
            a = arrays[mode]
            lo, hi = np.quantile(a[boot, 0].mean(1), [0.025, 0.975])
            summary.append(
                dict(
                    length=t,
                    keys=k,
                    mode=mode,
                    seeds=len(seeds),
                    examples=num,
                    queries_per_seed=num * k,
                    **dict(zip(FIELDS, a.mean(0))),
                    correct_ci_low=lo,
                    correct_ci_high=hi,
                )
            )
        pairs = [(m, "full") for m in modes if m != "full"]
        pairs += [(selected, m) for m in ("sharp", "dsa") if m != selected]
        for better, base in pairs:
            differences = arrays[better] - arrays[base]
            for i, metric in enumerate(FIELDS):
                low, high = np.quantile(differences[boot, i].mean(1), [0.025, 0.975])
                deltas.append(
                    dict(
                        length=t,
                        keys=k,
                        model=better,
                        baseline=base,
                        metric=metric,
                        delta_pp=differences[:, i].mean(),
                        ci_low=low,
                        ci_high=high,
                    )
                )
    csv_out("by-seed.csv", by_seed)
    csv_out("summary.csv", summary)
    csv_out("paired.csv", deltas)
    return summary, selected


def make_figure(summary, winner):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = list(dict.fromkeys(["full", "dsa", "linear", "sharp", winner]))
    colors = {
        "full": "#2d4865",
        "dsa": "#bc6129",
        "linear": "#888888",
        "sharp": "#9079b3",
        "product": "#177a70",
        "hot8": "#277c92",
    }
    markers = {
        "full": "o",
        "dsa": "s",
        "linear": "v",
        "sharp": "^",
        "product": "D",
        "hot8": "D",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for mode in modes:
        rows = [r for r in summary if r["mode"] == mode]
        x = np.arange(len(rows))
        for ax, metric in zip(axes, ["correct", "exact"]):
            ax.plot(
                x,
                [r[metric] for r in rows],
                marker=markers[mode],
                color=colors[mode],
                label=LABEL[mode],
                linewidth=1.6,
                markersize=4,
                alpha=0.9,
            )
    for ax, title in zip(
        axes, ["Correct queries", "Sequences with every query correct"]
    ):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xticks(x, [f"{r['keys']}\n{r['length']}" for r in rows])
        ax.set_xlabel("Keys (top) / context tokens (bottom)")
        ax.set_ylim(-3, 104)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Fresh test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=0.34, top=0.93, left=0.075, right=0.985, wspace=0.12)
    fig.savefig(OUT / "accuracy.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    rows, winner = summarize()
    make_figure(rows, winner)
