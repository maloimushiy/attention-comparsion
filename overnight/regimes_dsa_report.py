"""Plot paired test NLL differences against the native DSA continued on the same tokens."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scratch_scaling_eval import ci

OUT = Path("results/attention-regimes/dsa")


def main():
    allrows = []
    for fname in ["test-windows.csv", "wide-test-windows.csv"]:
        with (OUT / fname).open() as f:
            allrows.extend(csv.DictReader(f))
    labels = {
        "selected": "6 DSA + 2 полных",
        "wide64": "DSA до 64 ключей",
        "continued-dense": "Полное внимание",
    }
    colors = {"selected": "#a44a3f", "wide64": "#227061", "continued-dense": "#3e5b91"}
    rows = []
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(10.2, 3.8), layout="constrained"
    )
    for ax, dom, title in zip(
        axes, ("fineweb", "pg19"), ("FineWeb-Edu", "PG19"), strict=True
    ):
        for name, label in labels.items():
            points = []
            for t in (1024, 2048, 10240):
                matched = [
                    x for x in allrows if x["domain"] == dom and int(x["context"]) == t
                ]
                native = {
                    r["target_sha256"]: float(r["nll"])
                    for r in matched
                    if r["arm"] == "continued-native"
                }
                current = [r for r in matched if r["arm"] == name]
                assert len(native) == len(current)
                losses = np.array([float(r["nll"]) for r in current])
                interval = ci(
                    losses - np.array([native[r["target_sha256"]] for r in current]),
                    [int(r["doc"]) for r in current],
                )
                row = {
                    "arm": name,
                    "domain": dom,
                    "context": t,
                    "groups": interval["resampling_groups"],
                    "targets": 128 * len(current),
                    "ppl": math.exp(losses.mean()),
                    "native_ppl": math.exp(np.mean(list(native.values()))),
                    "delta_nll": interval["mean"],
                    "lo": interval["lo"],
                    "hi": interval["hi"],
                }
                points.append(row)
                rows.append(row)
            x = [r["context"] for r in points]
            ax.plot(
                x,
                [r["delta_nll"] for r in points],
                marker="o",
                label=label,
                color=colors[name],
            )
            ax.fill_between(
                x,
                [r["lo"] for r in points],
                [r["hi"] for r in points],
                color=colors[name],
                alpha=0.14,
            )
        ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 10240], ["1 024", "2 048", "10 240"])
        ax.set_xlabel("Доступный контекст, BPE-токены")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("ΔNLL относительно DSA с 16 ключами")
    axes[0].legend(fontsize=9)
    fig.savefig(OUT / "paired-quality.png", dpi=180)
    with (OUT / "paired-quality.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
