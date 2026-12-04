"""Plot the two preregistered hybrid hypotheses against their shared continued baseline."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("results/attention-regimes/hybrid-quality")


def main():
    primary = json.loads((OUT / "test.json").read_text())
    decay = json.loads((OUT / "decay-test.json").read_text())
    w = primary["winner"]
    xs = [1024, 2048, 10240]
    rows = []
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(10.2, 3.8), layout="constrained"
    )
    for ax, dom, title in zip(
        axes, ("fineweb", "pg19"), ("FineWeb-Edu", "PG19"), strict=True
    ):
        for name, label, color in [
            ("winner", f"Локальное окно {w}", "#a44a3f"),
            ("decay", "Полураспад 1 024 токена", "#227061"),
        ]:
            points = []
            for t in xs:
                z = str(t)
                if name == "winner":
                    ppl = primary["ppl"][name][dom][z]
                    ci = primary["paired_nll"]["continued-native"][dom][z]
                else:
                    ppl = decay["ppl"][dom][z]
                    ci = decay["paired_nll"][dom][z]["continued-native"]
                row = {
                    "arm": name,
                    "domain": dom,
                    "context": t,
                    "groups": ci["resampling_groups"],
                    "targets": 128 * primary["windows"][dom],
                    "ppl": ppl,
                    "native_ppl": primary["ppl"]["continued-native"][dom][z],
                    "delta_nll": ci["mean"],
                    "lo": ci["lo"],
                    "hi": ci["hi"],
                }
                points.append(row)
                rows.append(row)
            ax.plot(
                xs,
                [r["delta_nll"] for r in points],
                marker="o",
                label=label,
                color=color,
            )
            ax.fill_between(
                xs,
                [r["lo"] for r in points],
                [r["hi"] for r in points],
                color=color,
                alpha=0.14,
            )
        ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, ["1 024", "2 048", "10 240"])
        ax.set_xlabel("Доступный контекст, BPE-токены")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("ΔNLL относительно гибрида с окном 64")
    axes[0].legend(fontsize=9)
    fig.savefig(OUT / "paired-quality.png", dpi=180)
    with (OUT / "paired-quality.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
