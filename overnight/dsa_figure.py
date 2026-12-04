"""Reproduce the DSA summary figure and paired long-document uncertainty intervals."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/overnight/dsa")


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def intervals():
    rows = []
    for seed in (73, 137):
        data = read(f"windows-long-c10240-s{seed}-j320.csv")
        groups = {}
        for r in data:
            if r["stage"] == "320" and r["split"] == "test":
                groups.setdefault((r["lookback"], r["substitute_prefix"]), []).append(
                    float(r["bpc"])
                )
        natural = np.array(groups["10240", "False"])
        comparisons = {
            "replace_minus_real": np.array(groups["10240", "True"]) - natural,
            "long_minus_short": natural - np.array(groups["1024", "False"]),
        }
        for label, delta in comparisons.items():
            n = len(delta)
            # Circular moving blocks preserve neighboring target windows in this contiguous play.
            origins = np.random.default_rng(413).integers(n, size=(10000, (n + 4) // 5))
            sampled = ((origins[:, :, None] + np.arange(5)) % n).reshape(
                len(origins), -1
            )[:, :n]
            lo, hi = np.percentile(delta[sampled].mean(axis=-1), [2.5, 97.5])
            rows.append(
                dict(
                    seed=seed,
                    contrast=label,
                    windows=n,
                    block_windows=5,
                    replicates=10000,
                    mean_delta_bpc=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    with (ROOT / "long-paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    colors = ["#315a85", "#cc6739"]
    labels = ["Обученный\nотбор", "Точный отбор\nпо массе", "Все ключи"]
    for i, ct in enumerate((1024, 2048)):
        rows = read(f"diagnostics-{ct}.csv")
        values = [
            float(next(r["bpc"] for r in rows if r["route"] == mode))
            for mode in ("native", "oracle", "dense")
        ]
        pos = np.arange(3) + (i - 0.5) * 0.22
        axes[0].scatter(
            pos,
            values,
            marker=["o", "s"][i],
            s=63,
            color=colors[i],
            label=f"{ct:,}".replace(",", " "),
        )
    axes[0].set_xticks(range(3), labels)
    axes[0].set_ylabel("Бит на тестовый символ, меньше лучше")
    axes[0].set_title("Готовые веса DSA")
    axes[0].legend(title="Контекст, символы", fontsize=9)
    rows = [r for r in read("selector-benchmark.csv") if r["benchmark"] == "indexer"]
    for i, (tag, label) in enumerate([("native", "PyTorch"), ("tiled", "Triton")]):
        group = [r for r in rows if r["backend"] == tag]
        axes[1].plot(
            [int(r["context"]) for r in group],
            [float(r["p50_ms"]) for r in group],
            marker=["o", "s"][i],
            label=label,
            color=colors[i],
            linewidth=2,
        )
    axes[1].set_xlabel("Длина входа, позиции")
    axes[1].set_ylabel("Медиана времени, мс")
    axes[1].set_title("Индексатор, batch 1, RTX A4000")
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
    fig.savefig(ROOT / "routing-speed.png", dpi=180)


if __name__ == "__main__":
    intervals()
    figure()
