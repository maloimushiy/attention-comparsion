"""Issue #1, part 3: the 27M full-decoder timings on both GPUs next to the full-attention MQAR accuracy.

    python experiments/full_attention/report.py   # model-timing.csv, recall.csv, timing.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/full-attention"
RUNS = {"RTX A4000 (results/scaling)": ROOT / "results/scaling/performance/full-base.json",
        "RTX 5080 Laptop (this run)": OUT / "perf-full-base.json"}
COLORS = {"RTX A4000 (results/scaling)": "#f47230", "RTX 5080 Laptop (this run)": "#257de0"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def timing_table():
    rows = []
    for device, path in RUNS.items():
        data = json.loads(path.read_text())
        kernels = data.get("sdpa_kernel", {})
        for r in data["results"]:
            phase = r["phase"]
            kernel = kernels.get(f"{phase} b{r['batch']} t{r['context']}") if phase in ("prefill", "decode") else None
            rows.append(dict(device=device, gpu=data["device"], torch=data["torch"], phase=phase,
                             protocol=r.get("protocol", "inference"), batch=r["batch"], microbatch=r.get("microbatch"),
                             context=r["context"], warmup=r["warmup"], repeats=r["repeats"],
                             p20_ms=r["p20_ms"], p50_ms=r["p50_ms"], p80_ms=r["p80_ms"], tokens_s=r["tokens_s"],
                             peak_mib=r["peak_mib"], cache_mib=r.get("cache_mib"),
                             sdpa_kernel=kernel or ("not recorded" if "A4000" in device and phase in
                                                    ("prefill", "decode") else None),
                             parity_passed=None if any("passed" not in p for p in data["parity"])
                             else all(p["passed"] for p in data["parity"])))
    return pd.DataFrame(rows)


def recall_table():
    repo = pd.read_csv(ROOT / "results/attention-regimes/recall/summary.csv")
    repo = repo[(repo["mode"] == "full") & (repo["length"] == 512)].drop_duplicates("keys")
    ours = pd.read_csv(ROOT / "results/qsa/summary.csv")
    ours = ours[(ours.model == "full") & (ours.split == "test")]
    rows = [dict(source="results/attention-regimes/recall (RTX A4000)", keys=r["keys"], seeds=r["seeds"],
                 test_sequences=r["examples"], accuracy_pct=r["correct"], exact_sequences_pct=r["exact"])
            for _, r in repo.iterrows()]
    rows += [dict(source="results/qsa (RTX 5080 Laptop)", keys=r["keys"], seeds=r["seeds"], test_sequences=512,
                  accuracy_pct=r["mean_acc_pct"], exact_sequences_pct=r["mean_exact_pct"]) for _, r in ours.iterrows()]
    return pd.DataFrame(rows).sort_values(["keys", "source"])


def plot(t, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [("prefill", "inference", "Prefill, мс"), ("decode", "inference", "Decode, мс на шаг"),
              ("optimizer_step", "run", "Шаг обучения, мс (10 240 токенов)")]
    for ax, (phase, protocol, title) in zip(axes, panels):
        part = t[(t.phase == phase) & (t.protocol == protocol)]
        for device, color in COLORS.items():
            for batch, style in ((1, "-"), (4, "--")):
                line = part[(part.device == device) & ((part.batch == batch) | (phase == "optimizer_step"))]
                line = line.sort_values("context")
                if not len(line) or (phase == "optimizer_step" and batch == 4):
                    continue
                label = device.split(" (")[0] + ("" if phase == "optimizer_step" else f", batch {batch}")
                ax.errorbar(line.context, line.p50_ms, yerr=[line.p50_ms - line.p20_ms, line.p80_ms - line.p50_ms],
                            color=color, ls=style, marker="o", ms=5, lw=2, capsize=2, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 10240], ["1024", "2048", "10 240"])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("длина контекста", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("27M, полное внимание: медиана и 20–80-й процентили", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    t = timing_table()
    t.to_csv(OUT / "model-timing.csv", index=False, float_format="%.4f")
    r = recall_table()
    r.to_csv(OUT / "recall.csv", index=False, float_format="%.4f")
    plot(t, OUT / "timing.png")
    pd.set_option("display.width", 220)
    print(t.pivot_table(index=["phase", "protocol", "batch", "context"], columns="device", values="p50_ms").round(2))
    print(t[t.device.str.contains("5080")][["phase", "batch", "context", "sdpa_kernel"]].dropna().to_string(index=False))
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
