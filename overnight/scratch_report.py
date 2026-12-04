"""Generate the TinyStories summary and static context-length figure."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULT = Path("results/overnight/scratch")


def main():
    rows, runs = [], []
    for path in sorted(RESULT.glob("*/test.json")):
        report = json.loads(path.read_text())
        name, state = path.parent.name, report["checkpoint_info"]
        books = json.loads((path.parent / "books.json").read_text())["scores"]
        runs.append((name, state, report, books))
        for score in report["language"]:
            rows.append(
                dict(
                    run=name,
                    mode=state["mode"],
                    params=state["params"],
                    seed=state["seed"],
                    step=state["step"],
                    predictions=state["predictions"],
                    **score,
                )
            )
    with (RESULT / "summary.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    styles = {"full": "#2458a6", "hybrid": "#ba4a23"}
    for mode, color in styles.items():
        subset = [
            run
            for run in runs
            if run[1]["mode"] == mode and run[1]["params"] == 27300864
        ]
        main_run = max(subset, key=lambda run: run[1]["predictions"])
        name, st, report, _ = main_run
        vals = [x for x in report["language"] if x["context"].isdigit()]
        axes[0].plot(
            [int(x["context"]) for x in vals],
            [x["ppl"] for x in vals],
            marker="o",
            color=color,
            label=f"{mode} · {st['predictions'] / 1e6:.1f}M predictions",
        )
        for n, s, _, _ in subset:
            if n == name or name.endswith("723") or s["seed"] != 723:
                continue
            vals = [r for r in rows if r["run"] == n and r["context"].isdigit()]
            axes[0].plot(
                [int(x["context"]) for x in vals],
                [x["ppl"] for x in vals],
                linestyle="--",
                marker=".",
                color=color,
                alpha=0.7,
                label=f"{mode} · {s['predictions'] / 1e6:.1f}M predictions",
            )
        history = [
            json.loads(line)
            for line in (RESULT / name / "training.jsonl").read_text().splitlines()
        ]
        axes[1].plot(
            [r["predictions"] / 1e6 for r in history],
            [r["val_ppl"] for r in history],
            color=color,
            marker="o",
            label=mode,
        )
    axes[0].set(
        xlabel="Input context, BPE tokens",
        ylabel="Held-out perplexity",
        title="Matched next-token targets",
    )
    ticks = [128, 512, 1024, 2048, 4096, 8192, 10240]
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ticks, ["128", "512", "1k", "2k", "4k", "8k", "10k"])
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[1].set(
        xlabel="Predicted training tokens, millions",
        ylabel="Validation perplexity (log scale)",
        title="Training from random initialization",
    )
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULT / "quality.png", dpi=180)
    plt.close(fig)
    ordered = sorted(
        runs,
        key=lambda run: (
            run[1]["params"],
            run[1]["predictions"],
            run[1]["seed"],
            run[1]["mode"],
        ),
    )
    lines = [
        "# TinyStories с нуля на Beleriand",
        "",
        "Декодеры nanoGPT с RoPE обучены на RTX A4000. Full использует причинное SDPA. В hybrid у двух голов в каждом слое окно из 64 токенов. Остальные головы используют нормализованное линейное внимание с положительной feature map. Веса эмбеддинга и выходной проекции связаны.",
        "",
        "Первый официальный обучающий шард TinyStories дал 508 076 рассказов после дедупликации, или 116 827 640 BPE-токенов. Из официального validation-шарда выделены 11 019 рассказов для выбора чекпойнта и 10 971 для теста. Проверялись пересечения после нормализации регистра и пробелов. Словарь содержит 4096 токенов, BPE обучен только на префиксе train. Истории созданы GPT-3.5 и GPT-4 на английском. [Карточка корпуса](https://huggingface.co/datasets/roneneldan/TinyStories) [Ревизия и исходные шарды](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data)",
        "",
        "## Языковое моделирование",
        "",
        "Каждый шаг предсказывает 10 240 токенов. Размеры входа составляют 1024, 2048 и 10 240. Каждое 32-е обновление весов использует непрерывный вход длиной 10 240. Обе архитектуры в каждой паре видят одни и те же батчи. По validation выбирается минимум NLL на фиксированных 32 768 целевых токенах. Тест сравнивает одни и те же 6144 позиции в 48 непересекающихся окнах. Меньшее значение perplexity лучше.",
        "",
        "| Запуск | Параметры | Обучающих предсказаний | Шагов 10k | Val PPL | Test 1024 | Test 2048 | Test 10240 | Подмена префикса¹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s, r, _ in ordered:
        p = {x["context"]: x["ppl"] for x in r["language"]}
        lines.append(
            f"| {name} | {s['params']:,} | {s['predictions']:,} | {s['long_steps']} | {s['val_ppl']:.3f} | {p['1024']:.3f} | {p['2048']:.3f} | {p['10240']:.3f} | {p['10240_replace']:.3f} |"
        )
    lines.extend(
        [
            "",
            "¹ Первые 9216 токенов заменены отрывком из другого тестового окна. Последние 1024 токена и все оцениваемые ответы сохранены. Пары окон и бутстреп-интервалы по 48 окнам хранятся в каталогах запусков. В обучающем и тестовом потоке рассказ заканчивается EOS; одно окно на 10k объединяет много коротких историй.",
            "",
            "![Качество по длине контекста и числу обучающих токенов](quality.png)",
            "",
            "## Дальние связи и перенос",
            "",
            "На каждой длине модель выбирает любимый цвет персонажа из четырёх вариантов по 32 сбалансированным примерам. В проверке концовок нужно сопоставить две реальные истории и две последние 32-токенные концовки по суммарному log-likelihood. Доступны 64 пары, случайный уровень равен 32. В таблице также приведена PPL при 10 240 токенах на непрерывных фрагментах трёх английских книг, по 4096 оцениваемых токенов на книгу. Орфография и пунктуация сохранены, переносы строк внутри абзацев нормализованы.",
            "",
            "| Запуск | Цвет рядом /32 | Цвет далеко /32 | Концовки /64 | Alice | Oz | Peter Pan | 10k prefill, мс² |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, s, r, b in ordered:
        pk = {
            x["placement"]: x["correct"] for x in r["passkey"] if x["length"] == 10240
        }
        bp = [x["ppl"] for x in b if x["context"] == "10240"]
        time_ms = next(x["ms"] for x in r["prefill"] if x["context"] == 10240)
        lines.append(
            f"| {name} | {pk['near']} | {pk['far']} | {r['ending_matching']['correct']} | {bp[0]:.1f} | {bp[1]:.1f} | {bp[2]:.1f} | {time_ms:.2f} |"
        )
    lines.extend(
        [
            "",
            "² Batch 1, BF16 autocast, один выходной логит-вектор в конце запроса. Для hybrid в этой таблице использовался PyTorch-backend. Исходные книги и хеши зафиксированы в books.json. [Alice](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/tree/7f18748e114b994d5d9454d5793581bc0b9cf9d7) [Oz](https://github.com/GITenberg/The-Wonderful-Wizard-of-Oz_55/tree/d19a4315b7c6f4471de8840a1a81609b34841dff) [Peter Pan](https://github.com/GITenberg/Peter-Pan_16/tree/ab78bfda01b61a6649d5591e934d933e4856b460)",
            "",
        ]
    )
    kernel = RESULT / "hybrid-s723/kernel_bench.json"
    if kernel.exists():
        lines.extend(
            [
                "## Triton для локального окна",
                "",
                "Измерена медиана пяти серий по десять синхронизированных проходов на весах hybrid-s723. Каждый вариант также предсказывает 1536 одинаковых целевых токенов на каждой длине. Тест ядра сравнивает выход с результатом FP32 на девяти длинах, включая незаполненные блоки.",
                "",
                "| Токенов | PyTorch, мс | Triton-окно, мс | Ускорение | Изменение NLL |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        data = json.loads(kernel.read_text())["models"]
        for length in (1024, 2048, 4096, 10240):
            vals = {x["backend"]: x for x in data if x["length"] == length}
            a, b = vals["eager"], vals["triton_window"]
            lines.append(
                f"| {length} | {a['median_ms']:.2f} | {b['median_ms']:.2f} | {a['median_ms'] / b['median_ms']:.2f}× | {b['mean_nll'] - a['mean_nll']:+.5f} |"
            )
        lines.extend(
            [
                "",
                "Вариант с дополнительной заменой feature map на прежний fused-backend занял 63.05 мс при 10k. Параметр --triton-window в CLI включает только замену локального окна.",
                "",
            ]
        )
    lines.extend(
        [
            "## Запуск",
            "",
            "Команды выполняются из корня репозитория в окружении с PyTorch, Triton, NumPy, tokenizers и PyArrow. Контрольные суммы исходных файлов, токенизатора и полученных train/val/test содержатся в manifest.json. Скрипт использует сохранённый BPE для повторной подготовки тех же последовательностей.",
            "",
            chr(96) * 3 + "bash",
            "python overnight/scratch_data.py",
            "bash overnight/scratch_batch.sh pilots",
            "python overnight/scratch_sample.py runs/overnight-scratch/full-s723/best.pt 'Once upon a time'",
            chr(96) * 3,
            "",
            "На Beleriand веса лежат в ~/efficient-attention/runs/overnight-scratch/<имя запуска>/best.pt. Файл last.pt дополнительно содержит состояние AdamW для продолжения прерванного запуска. В test.json сохранены SHA-256 весов, примеры генерации и измерения времени и памяти. Исходные метрики доступны в CSV и JSON в каталоге каждого запуска.",
            "",
        ]
    )
    (RESULT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
