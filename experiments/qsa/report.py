"""Collect runs/qsa into results/qsa: summary tables, per-distance table, run metadata and the plot."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from qsa import ROOT  # noqa: E402

RUNS = ROOT / "runs/qsa"
OUT = ROOT / "results/qsa"
SERIES = {16: "#257de0", 32: "#f47230", 64: "#00b894"}  # categorical slots 1-3, fixed by indexer width
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def collect(name):
    frames = [pd.read_csv(p) for p in sorted(RUNS.glob(f"*/{name}"))]
    return pd.concat(frames, ignore_index=True)


def describe(model):
    if model in {"full", "dsa"}:
        return model, None, 16, None
    parts = model.split("-")
    r = int(parts[1][1:])
    dim = next((int(p[1:]) for p in parts[2:] if p.startswith("d")), 16)
    return "qsa", r, dim, "klfull" in parts


def summary(scores):
    per_seed = scores.assign(acc=100 * scores.correct / scores.queries,
                             exact=100 * scores.exact_sequences / scores.examples,
                             dense_acc=100 * scores.dense_correct / scores.queries,
                             recall_l1=100 * scores.recall_layer1 / scores.queries,
                             recall_l2=100 * scores.recall_layer2 / scores.queries,
                             recall_any=100 * scores.recall_any / scores.queries)
    keys = ["model", "split", "length", "keys"]
    agg = per_seed.groupby(keys).agg(
        seeds=("seed", "nunique"), mean_acc_pct=("acc", "mean"), min_acc_pct=("acc", "min"),
        max_acc_pct=("acc", "max"), mean_exact_pct=("exact", "mean"), mean_dense_acc_pct=("dense_acc", "mean"),
        mean_recall_layer1_pct=("recall_l1", "mean"), mean_recall_layer2_pct=("recall_l2", "mean"),
        mean_recall_any_pct=("recall_any", "mean")).reset_index()
    info = pd.DataFrame([describe(m) for m in agg.model], columns=["kind", "block", "index_dim", "kl_full"])
    return pd.concat([agg, info], axis=1), per_seed


def runs_table():
    rows = []
    for meta in sorted(RUNS.glob("*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        rows.append({k: m.get(k) for k in ("model", "seed", "kind", "block", "k", "index_dim", "kl", "parameters",
                                           "train_seconds", "train_peak_alloc_mib", "gpu", "torch",
                                           "checkpoint_sha256")})
    return pd.DataFrame(rows)


def plot(agg, path):
    panels = [("test", 512, 128, "Тест 512, 128 ключей"), ("long", 768, 192, "Длинный тест 768, 192 ключа")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (split, length, keys, title) in zip(axes, panels):
        part = agg[(agg.split == split) & (agg.length == length) & (agg["keys"] == keys)]
        for ref, style in (("full", (0, (1, 2))), ("dsa", (0, (5, 3)))):
            row = part[part.model == ref]
            if len(row):
                y = row.mean_acc_pct.iloc[0]
                ax.axhline(y, color=MUTED, lw=1.2, ls=style, zorder=1)
                ax.annotate({"full": "полное", "dsa": "DSA top-16"}[ref], (16.6, y), color=MUTED, fontsize=8,
                            va="bottom" if ref == "full" else "top", ha="right")
        qsa = part[(part.kind == "qsa") & (part.kl_full == False)]  # noqa: E712
        for dim, color in SERIES.items():
            line = qsa[qsa.index_dim == dim].sort_values("block")
            if not len(line):
                continue
            ax.vlines(line.block, line.min_acc_pct, line.max_acc_pct, color=color, lw=2, alpha=0.45, zorder=2)
            ax.plot(line.block, line.mean_acc_pct, color=color, lw=2, marker="o", ms=7, zorder=3,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"QSA, индексатор {dim}")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16], ["1\n(k=16)", "4\n(k=4)", "8\n(k=2)", "16\n(k=1)"])
        ax.set_xlim(0.8, 20)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("размер микроблока r (бюджет 16 токенов)", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel("точность, % (среднее и разброс 3 seed)", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agg, per_seed = summary(collect("scores.csv"))
    agg.to_csv(OUT / "summary.csv", index=False, float_format="%.4f")
    per_seed.to_csv(OUT / "by-seed.csv", index=False, float_format="%.4f")
    dist = collect("by-distance.csv")
    dist = dist.groupby(["model", "split", "length", "keys", "lag_min", "lag_max"])[
        ["queries", "correct", "recall_layer1", "recall_layer2"]].sum().reset_index()
    for col in ("correct", "recall_layer1", "recall_layer2"):
        dist[f"{col}_pct"] = 100 * dist[col] / dist.queries
    dist.to_csv(OUT / "by-distance.csv", index=False, float_format="%.4f")
    runs = runs_table()
    runs.to_csv(OUT / "runs.csv", index=False, float_format="%.3f")
    (OUT / "checkpoints.sha256").write_text(
        "".join(f"{r.checkpoint_sha256}  runs/qsa/{r.model}-s{r.seed}/final.pt\n" for r in runs.itertuples()),
        encoding="utf-8")
    plot(agg, OUT / "quality.png")
    print(agg[agg.split != "val"].pivot_table(index="model", columns=["split", "keys"], values="mean_acc_pct")
          .round(3).to_string())


if __name__ == "__main__":
    main()
