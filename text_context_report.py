"""Aggregate matched held-out measurements and replace distant text at fixed positions."""

import csv
import hashlib
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from text_lm import RESULTS, corpus, evaluate, run_folder, windows
from text_tasks import load_model, questions, save


@torch.inference_mode()
def replace_prefix(model, test, length):
    ends = torch.arange(2048, len(test), 128, device="cuda")
    distant = ends.roll(len(ends) // 2)
    assert (ends - distant).abs().min() > length
    sums = [0.0, 0.0]
    for batch_ix in torch.arange(len(ends), device="cuda").split(4):
        inputs, labels = windows(test, ends[batch_ix] - length, length)
        other, _ = windows(test, distant[batch_ix] - length, length)
        modified = torch.cat((other[:, :-256], inputs[:, -256:]), dim=1)
        for j, tokens in enumerate((inputs, modified)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tokens)[0][:, -128:].float()
            sums[j] += F.cross_entropy(
                logits.flatten(0, 1), labels[:, -128:].reshape(-1), reduction="sum"
            ).item()
    normalizer = len(ends) * 128 * math.log(2)
    return dict(
        intact_bpc=sums[0] / normalizer,
        replaced_bpc=sums[1] / normalizer,
        delta_bpc=(sums[1] - sums[0]) / normalizer,
        targets=len(ends) * 128,
    )


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    alphabet, (_, _, test) = corpus()
    text = "".join(alphabet[i] for i in test.tolist())
    items = questions(text)
    (RESULTS / "line-questions.json").write_text(json.dumps(items, indent=2))
    gpu_test = test.cuda()
    language = []
    ranking = []
    histories = []
    registry = []
    checks = []
    paired = []
    answers = []
    samples = []
    for length in (1024, 2048):
        for mode in ("full", "sharp", "hybrid", "dsa"):
            for seed in (73, 137) if mode in ("full", "hybrid") else (73,):
                folder = run_folder(mode, 256, seed, length)
                info = json.loads((folder / "complete.json").read_text())
                ckpt = folder / "best.pt"
                digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                checks.append(f"{digest}  {ckpt}\n")
                selected = read(folder / "test.csv")[0]["step"]
                assert (
                    info["steps"] == 1600
                    and info["tokens"] == 13107200
                    and selected in ("400", "800", "1200", "1600")
                )
                registry.append(
                    dict(
                        mode=mode,
                        train_context=length,
                        seed=seed,
                        step=selected,
                        val_bpc=info["val_bpc"],
                        params=info["params"],
                        tokens=info["tokens"],
                        seconds=info["train_seconds"],
                        checkpoint=str(ckpt),
                    )
                )
                histories.extend(
                    dict(mode=mode, train_context=length, seed=seed, **r)
                    for r in read(folder / "train.csv")
                )
                if seed == 73:
                    metrics = json.loads((folder / "heldout.json").read_text())
                    evals = metrics["test"]
                    predictions = read(folder / "ranking.csv")
                    assert (
                        sum(row["answer"] == row["pred"] for row in predictions)
                        == metrics["ranking"]
                    )
                    assert [int(r["offset"]) for r in predictions] == [
                        r["offset"] for r in items
                    ]
                    ranking.append(
                        dict(
                            mode=mode,
                            train_context=length,
                            correct=metrics["ranking"],
                            total=metrics["n_questions"],
                            bigram=metrics["bigram_ranking"],
                        )
                    )
                    answers.extend(
                        dict(mode=mode, train_context=length, **r) for r in predictions
                    )
                    samples.append(
                        f"## {mode.upper()}, контекст {length}\n\n```text\n"
                        + (folder / "sample.txt").read_text()
                        + "\n```\n"
                    )
                    if mode in ("full", "hybrid"):
                        model = load_model(mode, 256, seed, context=length)
                        control = replace_prefix(model, gpu_test, length)
                        assert abs(control["intact_bpc"] - evals[-1]["bpc"]) < 1e-5
                        paired.append(dict(mode=mode, train_context=length, **control))
                        del model
                else:
                    model = load_model(mode, 256, seed, context=length)
                    evals = [
                        evaluate(model, gpu_test, c, 4, anchor=2048)
                        for c in (256, 512, 1024, 2048)
                        if c <= length
                    ]
                    del model
                for row in evals:
                    assert row["targets"] == 53760
                    language.append(
                        dict(mode=mode, train_context=length, seed=seed, **row)
                    )
    save("language.csv", language)
    save("ranking.csv", ranking)
    save("ranking-predictions.csv", answers)
    save("training.csv", histories)
    save("models.csv", registry)
    save("prefix-replacement.csv", paired)
    (RESULTS / "samples.md").write_text(
        "# Продолжения одного промпта\n\n" + "\n".join(samples)
    )
    (RESULTS / "checkpoints.sha256").write_text("".join(checks))
    (RESULTS / "control.json").write_text(
        json.dumps(
            dict(
                bigram_bpc=metrics["bigram_bpc"],
                bigram_correct=metrics["bigram_ranking"],
                test_targets=53760,
                choices=4,
                questions=len(items),
            ),
            indent=2,
        )
    )
    names = ("full", "sharp", "hybrid", "dsa")
    labels = ("Полное SDPA", "Линейное sharp", "Гибрид", "DSA top-16")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, length in zip(axes, (1024, 2048)):
        for mode, label, color in zip(
            names, labels, ("#3458a5", "#208468", "#ab661d", "#834b85")
        ):
            vals = [
                r
                for r in language
                if r["seed"] == 73
                and r["mode"] == mode
                and r["train_context"] == length
            ]
            ax.plot(
                [str(r["context"]) for r in vals],
                [r["bpc"] for r in vals],
                marker="o",
                label=label,
                color=color,
            )
        ax.axhline(metrics["bigram_bpc"], color="#687480", linestyle=":", lw=1)
        ax.set_title(f"Обучение на {length} символах")
        ax.set_xlabel("Контекст при оценке, символов")
        ax.set_ylim(2.2, 3.8)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Бит на символ · меньше лучше")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(RESULTS / "language.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
