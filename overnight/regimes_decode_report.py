"""Summarize paired independent CUDA-graph runs using medians within each run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def load(p):
    return json.loads(p.read_text())


def plot_results(root, panels, requests):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), constrained_layout=True)
    colors = {"full": "#315e9d", "hybrid": "#ae5228"}
    for mode in ("full", "hybrid"):
        totals = [
            mean(r["graph_decode"]["p50_ms"] for r in panels[8, b, 10240, mode]) / 8
            for b in (1, 4, 8)
        ]
        axes[0].plot(
            (1, 4, 8), totals, "o-", label=mode.title(), color=colors[mode], lw=2.3
        )
        values = [
            mean(
                r["time"]["p50_ms"]
                for r in requests
                if r["batch"] == 8 and r["steps"] == s and r["mode"] == mode
            )
            for s in (8, 64)
        ]
        x = np.arange(2) + (-0.18 if mode == "full" else 0.18)
        bars = axes[1].bar(
            x, values, width=0.34, color=colors[mode], label=mode.title()
        )
        axes[1].bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    axes[0].set(
        title="Decode from a 10,240-token cache",
        xlabel="Batch size",
        ylabel="ms per autoregressive step",
        xticks=(1, 4, 8),
        ylim=(0, None),
    )
    axes[1].set(
        title="Fresh prompt and generation, batch 8",
        xlabel="Generated steps",
        ylabel="Complete request, ms",
        xticks=(0, 1),
        xticklabels=("8", "64"),
    )
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.12)
    for ax in axes:
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")
    fig.savefig(root / "decode.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/attention-regimes/decode")
    )
    args = parser.parse_args()
    root = args.root
    data = [
        load(root / f"{prefix}-{i}.json") for prefix in ("pass", "long") for i in (1, 2)
    ]
    panels = {}
    rows = []
    for i, run in enumerate(data):
        if len(run["cases"]) != (12 if run["steps"] == 8 else 4):
            raise ValueError("incomplete benchmark")
        for r in run["cases"]:
            if "oom" in r:
                raise ValueError(f"out of memory: {r}")
            if not all(
                p["mae"] <= 0.001 and p["tokens"] == p["equal_tokens"]
                for p in r["parity"]
            ):
                raise ValueError("greedy parity")
            key = (run["steps"], r["batch"], r["context"], r["mode"])
            panels.setdefault(key, []).append(r)
            row = {
                "steps": key[0],
                "batch": key[1],
                "context": key[2],
                "model": key[3],
                "repeat": i % 2 + 1,
                "cache_mib": r["cache_mib"],
                "graph_capture_ms": r["capture_ms"],
                "graph_setup_ms": r["setup_ms"],
            }
            for k in (
                "prefill",
                "eager_decode",
                "graph_decode",
                "staging",
                "eager_request",
                "graph_request",
            ):
                row[k + "_ms"] = r[k]["p50_ms"]
                row[k + "_allocated_mib"] = r[k]["peak_allocated_mib"]
                row[k + "_reserved_mib"] = r[k]["peak_reserved_mib"]
            for mode in ("eager", "graph"):
                row[mode + "_ms_per_step"] = row[mode + "_decode_ms"] / key[0]
                row[mode + "_aggregate_tokens_s"] = (
                    key[1] * 1000 / row[mode + "_ms_per_step"]
                )
            rows.append(row)
    with (root / "timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    def p50(group, key):
        return mean(r[key]["p50_ms"] for r in group)

    def ratios(a, b, key):
        return " / ".join(
            f"{x[key]['p50_ms'] / y[key]['p50_ms']:.2f}×" for x, y in zip(a, b)
        )

    def peaks(a, b, key):
        return " / ".join(
            f"{max(r[key]['peak_allocated_mib'] for r in g):,.0f}" for g in (a, h)
        )

    def pair(a, b, key, divisor=1):
        return f"{p50(a, key) / divisor:.2f} / {p50(b, key) / divisor:.2f}"

    keys = sorted({key[:3] for key in panels}, key=lambda k: (k[0], k[2], k[1]))
    lines = [
        "# Autoregressive decode on two trained 27M language models",
        "",
        "The two 27,300,864-parameter models were trained separately on the same 65,536,000-token stream. Full attention uses native PyTorch SDPA. The hybrid runs sliding-window SDPA on two of eight heads per layer and an existing Triton recurrent-state update on six. Model weights, projections, normalization, vocabulary logits and greedy token selection run at every step. The random prompt IDs are identical for the two architectures within each repeat.",
        "",
        "## Decode from an existing prompt cache",
        "",
        "Each timing is wall-clock time per autoregressive step across the batch. The table averages the median of 11 blocks in each of two runs. The last column gives the dense-to-hybrid captured latency ratio in each independent run. Values above one favor hybrid. The second run reverses the order of shapes and models and changes the prompts.",
        "",
        "| Prompt | Batch | Steps | Eager ms/step, full / hybrid | Graph ms/step, full / hybrid | Aggregate graph tokens/s, full / hybrid | Full / hybrid ratio, run 1 / 2 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, b, t in keys:
        a, h = panels[s, b, t, "full"], panels[s, b, t, "hybrid"]
        rates = " / ".join(
            f"{1000 * b * s / p50(g, 'graph_decode'):.0f}" for g in (a, h)
        )
        lines.append(
            f"| {t:,} | {b} | {s} | {pair(a, h, 'eager_decode', s)} | {pair(a, h, 'graph_decode', s)} | {rates} | {ratios(a, h, 'graph_decode')} |"
        )
    lines += [
        "",
        "## Complete requests from fresh prompt IDs",
        "",
        "The eager request builds and consumes its cache directly. The captured request builds the prompt cache, copies its live contents into stable graph addresses and replays the block. Values include generating eight or 64 new tokens after the first token predicted at prefill. Each reported request time averages the two independent five-request medians. Capture is a one-time cost excluded from warmed request latency. The CSV includes per-shape capture and complete setup times.",
        "",
        "| Prompt | Batch | Steps | Prefill ms, full / hybrid | Staging ms, full / hybrid | Eager request ms, full / hybrid | Graph request ms, full / hybrid | Full / hybrid graph request ratio, run 1 / 2 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, b, t in keys:
        a, h = panels[s, b, t, "full"], panels[s, b, t, "hybrid"]
        lines.append(
            f"| {t:,} | {b} | {s} | {pair(a, h, 'prefill')} | {pair(a, h, 'staging')} | {pair(a, h, 'eager_request')} | {pair(a, h, 'graph_request')} | {ratios(a, h, 'graph_request')} |"
        )
    lines += [
        "",
        "## Memory",
        "",
        "The logical cache includes RoPE tables, keys, values and recurrent state where present. Allocated peaks are the larger peak of the two repeats and count model and transient tensors. Captured requests include both their static cache and the newly prefilled cache during staging. CUDA allocator reservation is recorded separately in the CSV.",
        "",
        "| Prompt | Batch | Steps | Logical cache MiB, full / hybrid | Eager request peak MiB, full / hybrid | Graph request peak MiB, full / hybrid |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for s, b, t in keys:
        a, h = panels[s, b, t, "full"], panels[s, b, t, "hybrid"]
        lines.append(
            f"| {t:,} | {b} | {s} | {a[0]['cache_mib']:,.1f} / {h[0]['cache_mib']:,.1f} | {peaks(a, h, 'eager_request')} | {peaks(a, h, 'graph_request')} |"
        )
    ablation = load(root / "prefill-reuse.json")
    assert len(ablation["cases"]) == 12
    lines += [
        "",
        "## Reusing positive keys and their block updates during hybrid prefill",
        "",
        "Canonical hybrid inference computes the positive keys and each 64-token block’s KᵀV matrix once for causal attention and again to initialize the next-token recurrent cache. The candidate constructs the same final state from the already calculated features and matrices. Both implementations retain the same local-attention function. Each prefill and full-request result here uses five synchronized samples and two input seeds; the second run reverses method order.",
        "",
        "| Prompt | Batch | Prefill ms, canonical / reuse | Prefill speedup, run 1 / 2 | Eight-step graph request ms, canonical / reuse |",
        "|---:|---:|---:|---:|---:|",
    ]
    for b, t in [(b, t) for t in (1024, 10240) for b in (1, 4, 8)]:
        group = [r for r in ablation["cases"] if (r["batch"], r["context"]) == (b, t)]
        a, h = ([r[v] for r in group] for v in ("canonical", "reuse"))
        lines.append(
            f"| {t:,} | {b} | {pair(a, h, 'prefill')} | {ratios(a, h, 'prefill')} | {pair(a, h, 'graph_request')} |"
        )
    integration = load(root / "integration.json")
    if len(integration["requests"]) != 16 or len(integration["screen"]) != 54:
        raise ValueError("Incomplete independent integration checks")
    requests = integration["requests"]
    lines += [
        "",
        "## Optimized complete requests",
        "",
        "On two screening seeds, retain a prefill variant only if its prefill and continuation logit mean absolute errors stay within 0.001 and all greedy tokens match the canonical implementation across 18 prompt batches. Choose the fastest qualified variant by mean of the four long-prefill medians. Time seven complete requests per shape and architecture on each of two new seeds, with reversed order in the second run. Full attention retains the native dense SDPA implementation and both use the same CUDA Graph and staging policy.",
        "",
        "| Hybrid prefill variant | Passing batches / 18 | All generated tokens matching | Worst prefill / final logit MAE |",
        "|---|---:|---:|---:|",
    ]
    for name in ("reuse", "no_empty_pad", "fused_window"):
        group = [r["parity"] for r in integration["screen"] if r["mode"] == name]
        lines.append(
            f"| {name} | {sum(r['passed'] for r in group)} | {sum(r['decode_tokens_equal'] for r in group)}/{sum(r['decode_tokens'] for r in group)} | {max(r['prefill_mae'] for r in group):.5f} / {max(r['final_mae'] for r in group):.5f} |"
        )
    lines += [
        "",
        f"The selected hybrid implementation is `{integration['selected']}`. The no-empty-padding variant reuses aligned input tensors directly. The fused-window candidate additionally replaces the local sliding attention with the repository’s existing Triton kernel.",
        "",
        "| Batch | Steps after 10,240 prompt tokens | Full ms, run 1 / 2 | Hybrid ms, run 1 / 2 | Full / hybrid ratio, run 1 / 2 | Peak allocated MiB, full / hybrid |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for b in (4, 8):
        for s in (8, 64):
            a, h = (
                [
                    r
                    for r in requests
                    if r["batch"] == b and r["steps"] == s and r["mode"] == m
                ]
                for m in ("full", "hybrid")
            )
            times = lambda g: " / ".join(f"{r['time']['p50_ms']:.1f}" for r in g)
            lines.append(
                f"| {b} | {s} | {times(a)} | {times(h)} | {ratios(a, h, 'time')} | {peaks(a, h, 'time')} |"
            )
    plot_results(root, panels, requests)
    request_group = lambda mode, steps: [
        r["time"]["p50_ms"]
        for r in requests
        if r["mode"] == mode and r["batch"] == 8 and r["steps"] == steps
    ]
    full_long, hybrid_long = (mean(request_group(m, 64)) for m in ("full", "hybrid"))
    full_short, hybrid_short = (mean(request_group(m, 8)) for m in ("full", "hybrid"))
    dense_cache = panels[8, 8, 10240, "full"][0]["cache_mib"]
    hybrid_cache = panels[8, 8, 10240, "hybrid"][0]["cache_mib"]
    seconds = (
        sum(r["seconds"] for r in data) + ablation["seconds"] + integration["seconds"]
    )
    lines[2:2] = [
        f"On an RTX A4000 with batch 8 and 10,240 prompt tokens, full attention and the hybrid completed a fresh 64-step request in **{full_long:.0f} and {hybrid_long:.0f} ms** respectively ({full_long / hybrid_long:.2f}× speedup). Their 8-step request times were {full_short:.0f} and {hybrid_short:.0f} ms. Once the prompt was cached, the hybrid achieved {p50(panels[8, 8, 10240, 'full'], 'graph_decode') / p50(panels[8, 8, 10240, 'hybrid'], 'graph_decode'):.2f}× the decode throughput with {hybrid_cache:.1f} MiB of logical cache versus {dense_cache:,.0f} MiB for full attention. The benchmark processes spent {seconds / 60:.1f} minutes in the measured runs on GPU 5.",
        "",
        "![Decode latency and complete request latency](decode.png)",
        "",
    ]
    checks = [p for g in panels.values() for r in g for p in r["parity"]]
    count = sum(p["tokens"] for p in checks)
    pf_checks = ablation["short_parity"] + [r["parity"] for r in ablation["cases"]]
    lines += [
        "",
        "## Correctness and operation",
        "",
        f"Captured replay reproduced {count:,}/{count:,} eager greedy tokens over {len(checks)} prompt batches. Maximum observed final-logit absolute error was {max(p['max_error'] for p in checks):.4g}. Both the captured prompt and an independent new prompt are checked for every shape. Reused-prefill validation covers {len(pf_checks)} prompt batches, including six short cases at lengths 1, 17, 63, 64, 65 and 777. The maximum final-logit error is {max(p['final_max'] for p in pf_checks):.4g}, and the maximum recurrent-state element error is {max(p['recurrent_state_max'] for p in pf_checks):.4g}.",
        "",
        "Both architectures capture the same eager autoregressive loop. A graph specializes to the batch size, prefix length and generation count. It accepts different token IDs at those shapes. The timed requests generate a fixed number of tokens with no EOS early exit. Timing includes GPU synchronization at block boundaries. Cold graph setup includes creation of static buffers and side-stream warmup. A serving system can amortize it over subsequent requests to the same shape. [PyTorch CUDA Graphs design](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).",
        "",
        "Use one static block per in-flight request. The captured output aliases its reusable storage, so clone it when retaining responses across calls. On a separate prompt batch with the same shape, the token selected at prefill plus 63 replayed steps produce 64 continuation tokens.",
        "",
        "```python",
        "from regimes_decode import StaticBlock",
        "from regimes_decode_prefill import shared_prefill",
        "from scratch_lm import load_gpt",
        "import torch",
        "",
        "model = load_gpt('runs/overnight-scaling/hybrid-base-s723/step-006400.pt', 'cuda').bfloat16()",
        "with torch.inference_mode():",
        "    graph = StaticBlock(model, example_ids, steps=63)",
        "    logits, cache = shared_prefill(model, new_ids, new_ids.size(1) + 63, avoid_empty_pad=True)",
        "    first = logits.argmax(-1, keepdim=True)",
        "    graph.stage(logits, cache)",
        "    following, _ = graph.replay()",
        "    continuation = torch.cat((first, following), dim=1)",
        "```",
        "",
        "### Reproduce on Beleriand",
        "",
        "Run from the repository root with the pretraining weights under `runs/overnight-scaling`. Both independent runs and the prefill ablation use GPU 5.",
        "",
        "```bash",
        "export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2",
        "for i in 1 2; do",
        '  python overnight/regimes_decode.py --pass-id "$i" --output "results/attention-regimes/decode/pass-$i.json"',
        '  python overnight/regimes_decode.py --pass-id "$i" --steps 64 --contexts 10240 --batches 4 8 --output "results/attention-regimes/decode/long-$i.json"',
        "done",
        "python overnight/regimes_decode_prefill.py --output results/attention-regimes/decode/prefill-reuse.json",
        "python overnight/regimes_decode_integrate.py --output results/attention-regimes/decode/integration.json",
        "python overnight/regimes_decode_report.py",
        "```",
        "",
        "Raw JSON retains each synchronized timing, input seed, software version, checkpoint hashes and parity results. `timings.csv` contains the per-run medians and memory peaks.",
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
