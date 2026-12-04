"""Pair DSA and its actual dense branch controls on every frozen held-out target window."""

import csv
import json
import math

import matplotlib.pyplot as plt

from scratch_scaling_eval import CONTEXTS, RESULT, ci

CONTROLS = {"base": "full-base-s723-dsa-control", "300m": "full-300m-s723"}


def load(name):
    folder = RESULT / name
    meta = json.loads((folder / "step-006400.json").read_text())
    with (folder / "step-006400-windows.csv").open() as f:
        data = {
            (r["suite"], r["context"], int(r["case"]), int(r["end"])): r
            for r in csv.DictReader(f)
        }
    return data, meta


def main():
    rows = []
    for scale, control in CONTROLS.items():
        dsa, ds = load(f"dsa-{scale}-s723")
        dense, ref = load(control)
        if (
            dsa.keys() != dense.keys()
            or ds["protocol_sha256"] != ref["protocol_sha256"]
        ):
            raise ValueError(f"{scale} paired targets differ")
        if (
            ds["predictions"] != ref["predictions"]
            or ds["step"] != ref["step"]
            or ds["step"] != 6400
        ):
            raise ValueError("the two checkpoints use different LM budgets")
        for suite in ds["suites"]:
            for length in (*map(str, CONTEXTS), "10240_replace"):
                keys = sorted(k for k in dsa if k[:2] == (suite, length))
                if any(dsa[k]["group"] != dense[k]["group"] for k in keys):
                    raise ValueError("resampling groups differ")
                diffs = [float(dsa[k]["nll"]) - float(dense[k]["nll"]) for k in keys]
                interval = ci(diffs, [int(dsa[k]["group"]) for k in keys])
                dscore = ds["suites"][suite]["scores"][length]
                fscore = ref["suites"][suite]["scores"][length]
                rows.append(
                    dict(
                        scale=scale,
                        control=control,
                        suite=suite,
                        context=length,
                        targets=dscore["targets"],
                        groups=interval["resampling_groups"],
                        dsa_ppl=dscore["ppl"],
                        dense_ppl=fscore["ppl"],
                        delta_nll=interval["mean"],
                        lo=interval["lo"],
                        hi=interval["hi"],
                        ppl_ratio=math.exp(interval["mean"]),
                        ratio_lo=math.exp(interval["lo"]),
                        ratio_hi=math.exp(interval["hi"]),
                    )
                )
    with (RESULT / "dsa-paired-dense.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(
        1, 2, figsize=(10.2, 3.8), layout="constrained", sharey=True
    )
    for ax, suite, title in zip(
        axes, ("fineweb_long_docs", "pg19_long_docs"), ("FineWeb-Edu", "PG-19")
    ):
        for scale, label, color in [
            ("base", "27M", "#276778"),
            ("300m", "306M", "#b3553c"),
        ]:
            points = [
                r
                for r in rows
                if r["scale"] == scale
                and r["suite"] == suite
                and r["context"] != "10240_replace"
            ]
            x = [int(r["context"]) for r in points]
            ax.plot(
                x,
                [r["ppl_ratio"] for r in points],
                marker="o",
                color=color,
                label=label,
            )
            ax.fill_between(
                x,
                [r["ratio_lo"] for r in points],
                [r["ratio_hi"] for r in points],
                color=color,
                alpha=0.13,
            )
        ax.axhline(1, color="#777", linestyle="--", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 512, 2048, 10240], ["128", "512", "2 048", "10 240"])
        ax.set_title(title + " · длинные документы")
        ax.set_xlabel("Доступный контекст, BPE-токены")
        ax.grid(axis="y", alpha=0.22)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
    axes[0].set_ylabel("Perplexity DSA / полное внимание")
    axes[0].legend(title="Размер основы")
    fig.savefig(RESULT / "dsa-paired-dense.png", dpi=180)


if __name__ == "__main__":
    main()
