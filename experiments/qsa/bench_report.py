"""Summaries and plots of bench.py next to the quality results: results/qsa/bench-*.csv, speed.png, tradeoff.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from qsa import ROOT  # noqa: E402
from report import GRID, INK, MUTED, SERIES, describe  # noqa: E402

OUT = ROOT / "results/qsa"
RAMP = {1: "#6aabf1", 4: "#257de0", 8: "#1b64be", 16: "#0e3d7e"}   # sequential blue by block size
REF = {"full": ("полное", (0, (1, 2))), "dsa": ("DSA top-16", (0, (5, 3)))}


def combine(df, keys, cols):
    """Mean of the per-pass medians, with the min and max over the two passes."""
    g = df.groupby(keys)
    out = g[cols].mean()
    for c in cols:
        out[f"{c}_lo"], out[f"{c}_hi"] = g[c].min(), g[c].max()
    return out.reset_index()


def style(ax, xlabel, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [512, 2048, 8192, 32768]
    ax.set_xticks(ticks, ["512", "2K", "8K", "32K"])
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis="y", which="major", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def speed_plot(pre, dec, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [(axes[0], pre[(pre["shape"] == "lm")], "total_ms", "Prefill, batch 1", "мс"),
              (axes[1], dec[(dec["shape"] == "lm") & (dec.batch == 16)], "total_us", "Decode, batch 16", "мкс на шаг")]
    for ax, data, col, title, unit in panels:
        for model, (name, ls) in REF.items():
            line = data[data.model == model].sort_values("length")
            ax.plot(line.length, line[col], color=MUTED, lw=1.5, ls=ls, label=name, zorder=2)
        for r, color in RAMP.items():
            line = data[data.model == f"qsa-r{r}"].sort_values("length")
            ax.plot(line.length, line[col], color=color, lw=2, marker="o", ms=5, markeredgecolor="white",
                    markeredgewidth=1, label=f"QSA r = {r}", zorder=3)
        style(ax, "длина контекста", unit)
        ax.set_title(title + " (16 голов × 64, индексатор 4 × 16)", fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def tradeoff_plot(table, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    dsa = table[table.model == "dsa"].iloc[0]
    ax.scatter([dsa.index_prefill_rel], [dsa.acc_128], s=60, color=MUTED, marker="s", zorder=3)
    ax.annotate("DSA top-16", (dsa.index_prefill_rel, dsa.acc_128), xytext=(-8, 6), textcoords="offset points",
                fontsize=8, color=MUTED, ha="right")
    for dim, color in SERIES.items():
        part = table[(table.kind == "qsa") & (table.index_dim == dim)].sort_values("block")
        ax.plot(part.index_prefill_rel, part.acc_128, color=color, lw=1.2, alpha=0.6, zorder=2)
        ax.scatter(part.index_prefill_rel, part.acc_128, s=48, color=color, edgecolor="white", linewidth=1.2,
                   zorder=3, label=f"QSA, индексатор {dim}")
        for row in part.itertuples():
            if row.block == 1 and dim != 64:
                continue  # the three r = 1 points coincide; label them once
            text = "r=1, все ширины" if row.block == 1 else f"r={int(row.block)}"
            ax.annotate(text, (row.index_prefill_rel, row.acc_128), xytext=(0, -14) if row.block == 1 else (5, 3),
                        textcoords="offset points", fontsize=7, color=INK, ha="center" if row.block == 1 else "left")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1], ["0,25×", "0,5×", "1×"])
    ax.set_xlabel("время индексатора в prefill 32K относительно DSA", fontsize=9, color=MUTED)
    ax.set_ylabel("точность, тест 512 / 128 ключей, %", fontsize=9, color=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    pre_raw = pd.read_csv(OUT / "bench-prefill.csv")
    dec_raw = pd.read_csv(OUT / "bench-decode.csv")
    pre = combine(pre_raw, ["shape", "model", "length"], ["total_ms", "index_ms", "read_ms", "peak_mib"])
    dec = combine(dec_raw, ["shape", "model", "length", "batch"], ["total_us", "index_us", "read_us", "cache_mib"])
    pre.to_csv(OUT / "bench-prefill-summary.csv", index=False, float_format="%.4f")
    dec.to_csv(OUT / "bench-decode-summary.csv", index=False, float_format="%.4f")

    quality = pd.read_csv(OUT / "summary.csv")
    q128 = quality[(quality.split == "test") & (quality["keys"] == 128)].set_index("model").mean_acc_pct
    q192 = quality[(quality.split == "long") & (quality["keys"] == 192)].set_index("model").mean_acc_pct
    p32 = pre[(pre["shape"] == "mqar") & (pre.length == 32768)].set_index("model")
    l32 = pre[(pre["shape"] == "lm") & (pre.length == 32768)].set_index("model")
    d32 = dec[(dec["shape"] == "mqar") & (dec.length == 32768) & (dec.batch == 16)].set_index("model")
    dl32 = dec[(dec["shape"] == "lm") & (dec.length == 32768) & (dec.batch == 16)].set_index("model")
    rows = []
    for model in p32.index:
        kind, block, dim, _ = describe(model)
        macs = {"full": None, "dsa": 32}.get(kind, INDEX_HEADS * dim / block if kind == "qsa" else None)
        rows.append(dict(model=model, kind=kind, block=block, index_dim=dim if kind != "full" else None,
                         index_macs_per_key=macs, acc_128=q128.get(model), acc_long_192=q192.get(model),
                         index_prefill_ms=p32.index_ms.get(model), index_decode_us=d32.index_us.get(model),
                         prefill_mqar_ms=p32.total_ms[model], prefill_lm_ms=l32.total_ms[model],
                         decode_mqar_us=d32.total_us[model], decode_lm_us=dl32.total_us[model]))
    table = pd.DataFrame(rows)
    ref = table.set_index("model").loc["dsa"]
    table["index_prefill_rel"] = table.index_prefill_ms / ref.index_prefill_ms
    table["index_decode_rel"] = table.index_decode_us / ref.index_decode_us
    table.to_csv(OUT / "tradeoff.csv", index=False, float_format="%.4f")
    speed_plot(pre, dec, OUT / "speed.png")
    tradeoff_plot(table, OUT / "tradeoff.png")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    for shape in ("mqar", "lm"):
        print(f"\nprefill {shape} total_ms")
        print(pre[pre["shape"] == shape].pivot(index="length", columns="model", values="total_ms").round(2).to_string())
        print(f"\nprefill {shape} index_ms")
        print(pre[pre["shape"] == shape].pivot(index="length", columns="model", values="index_ms").round(2).to_string())
        for b in (1, 16):
            print(f"\ndecode {shape} b{b} total_us")
            print(dec[(dec["shape"] == shape) & (dec.batch == b)].pivot(index="length", columns="model",
                                                                         values="total_us").round(1).to_string())
    print("\npeak prefill mib lm")
    print(pre[pre["shape"] == "lm"].pivot(index="length", columns="model", values="peak_mib").round(0).to_string())


INDEX_HEADS = 4

if __name__ == "__main__":
    main()
