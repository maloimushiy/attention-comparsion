"""Aggregate completed, strictly matched scaling runs with cluster-paired comparisons."""

import argparse
import csv
import json
import math
import statistics


from scratch_scaling_eval import CONTEXTS, RESULT, ci

NAMES = ("full-base-s723", "hybrid-base-s723", "full-300m-s723", "hybrid-300m-s723")
LABELS = ("27M full", "27M hybrid", "306M full", "306M hybrid")
SUITES = ("fineweb_packed", "fineweb_long_docs", "pg19_long_docs")
DOMAINS = ("FineWeb, поток", "FineWeb, длинные страницы", "PG-19, книги")


def plot_context(scores, models, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"full": "#2458a6", "hybrid": "#ba4a23", "dsa": "#15806b"}
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.2))
    for ax, suite, title in zip(
        axes,
        SUITES,
        ("FineWeb-Edu · packed", "FineWeb-Edu · long pages", "PG-19 · books"),
    ):
        for name, _ in models:
            if "control" in name:
                continue
            mode = name.split("-")[0]
            vals = scores[name]["suites"][suite]["scores"]
            ax.plot(
                CONTEXTS,
                [vals[str(k)]["ppl"] for k in CONTEXTS],
                color=colors[mode],
                linestyle="-" if "300m" in name else "--",
                marker="o",
                markersize=3.0,
                linewidth=1.6,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Input context, BPE tokens")
        ax.set_xscale("log", base=2)
        ax.set_xticks(
            [128, 512, 2048, 4096, 10240], ["128", "512", "2,048", "4,096", "10,240"]
        )
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held-out perplexity")
    handles = [
        Line2D([0], [0], color=c, label=m.upper() if m == "dsa" else m)
        for m, c in colors.items()
        if any(n.startswith(m + "-") for n, _ in models)
    ]
    handles.extend(
        [
            Line2D([0], [0], color="#444", linestyle="--", label="27M backbone"),
            Line2D([0], [0], color="#444", linestyle="-", label="306M backbone"),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=6400)
    parser.add_argument("--require-dsa", action="store_true")
    parser.add_argument(
        "--dsa-base-control",
        help="Dense continuation from the same 27M replay optimizer and weights",
    )
    args = parser.parse_args()
    stamp = f"step-{args.step:06d}"
    default_control = "full-base-s723-dsa-control"
    if (
        args.dsa_base_control is None
        and (RESULT / default_control / (stamp + ".json")).exists()
    ):
        args.dsa_base_control = default_control
    models = list(zip(NAMES, LABELS))
    comparisons = [
        (NAMES[1], NAMES[0]),
        (NAMES[3], NAMES[2]),
        (NAMES[2], NAMES[0]),
        (NAMES[3], NAMES[1]),
    ]
    if args.dsa_base_control:
        models.append((args.dsa_base_control, "27M dense, replay-контроль"))
    for size, base, hybrid, label in [
        ("base", args.dsa_base_control or NAMES[0], NAMES[1], "27M → DSA"),
        ("300m", NAMES[2], NAMES[3], "306M → DSA"),
    ]:
        dsa = f"dsa-{size}-s723"
        ready = (RESULT / dsa / (stamp + ".json")).exists()
        if args.require_dsa and not ready:
            raise FileNotFoundError(f"DSA evaluation missing: {dsa}/{stamp}")
        if ready:
            models.append((dsa, label))
            comparisons.extend([(dsa, base), (dsa, hybrid)])
    scores, raws = {}, {}
    for model, _ in models:
        entry = RESULT / model
        scores[model] = json.loads((entry / (stamp + ".json")).read_text())
        with (entry / (stamp + "-windows.csv")).open() as stream:
            raw = csv.DictReader(stream)
            raws[model] = {
                (r["suite"], r["context"], int(r["case"])): (
                    float(r["nll"]),
                    int(r["group"]),
                )
                for r in raw
            }
    if (
        len({s["protocol_sha256"] for s in scores.values()}) != 1
        or len({s["predictions"] for s in scores.values()}) != 1
    ):
        raise ValueError("Runs have mismatched test protocol or training budget")
    pairs = []
    for a, b in comparisons:
        if raws[a].keys() != raws[b].keys():
            raise ValueError("Mismatched paired target windows")
        for suite in SUITES:
            for label in [str(c) for c in CONTEXTS] + ["10240_replace"]:
                keys = sorted(k for k in raws[a] if k[:2] == (suite, label))
                deltas = [raws[a][k][0] - raws[b][k][0] for k in keys]
                groups = [raws[a][k][1] for k in keys]
                pairs.append(
                    dict(a=a, b=b, suite=suite, context=label, **ci(deltas, groups))
                )
    with (RESULT / (stamp + "-paired.csv")).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=pairs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    catalog = RESULT.parent / "scratch" / "pg19_books.csv"
    with catalog.open() as stream:
        books = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    book_rows = []
    long_wins = {}
    for run, _ in models:
        long_wins[run] = 0
        for book in books:
            i = int(book["book_index"])
            row = dict(
                run=run,
                book_index=i,
                gutenberg_id=book["gutenberg_id"],
                title=book["title"],
            )
            for length in ("1024", "2048", "10240", "10240_replace"):
                vals = [
                    v[0]
                    for (suite, label, _), v in raws[run].items()
                    if suite == "pg19_long_docs" and label == length and v[1] == i
                ]
                row["ppl_" + length] = math.exp(statistics.mean(vals))
            long_wins[run] += int(row["ppl_10240"] < row["ppl_1024"])
            book_rows.append(row)
    with (RESULT / (stamp + "-books.csv")).open("w") as out:
        writer = csv.DictWriter(out, fieldnames=book_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(book_rows)
    lines = [
        "# Проверка качества на контекстах до 10 240 BPE-токенов",
        "",
        f"К моменту проверки каждая модель предсказала {next(iter(scores.values()))['predictions']:,} обучающих токенов. У всех моделей общий BPE-словарь из 4096 токенов, обученный на тренировочной части TinyStories. Порядок батчей и тестовые позиции совпадают. При изменении длины входа оцениваются последние 128 позиций каждого окна. FineWeb содержит сайты, полностью отложенные для теста, PG-19 — отдельные тестовые книги. Первое и второе число в ячейке обозначают PPL на контекстах 1024 и 10 240. Меньшее значение лучше.",
        "",
        "| Модель | Параметры | FineWeb, поток | FineWeb, длинные страницы | PG-19, книги |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in models:
        vals = []
        for suite in SUITES:
            g = scores[name]["suites"][suite]["scores"]
            vals.append(f"{g['1024']['ppl']:.3f} / {g['10240']['ppl']:.3f}")
        lines.append(
            f"| {label} | {scores[name]['parameters']:,} | " + " | ".join(vals) + " |"
        )
    if any(n.startswith("dsa-") for n, _ in models):
        lines.extend(
            [
                "",
                "Full и hybrid обучены с нуля. DSA унаследовала веса и состояние Adam после 3200 шагов плотной модели, затем обучала индексатор и продолжила обучение на тех же следующих батчах. Общее число предсказаний включает 32 768 000 токенов плотной фазы. [Диагностика DSA](DSA.md)",
            ]
        )
    by_book = ", ".join(
        f"{label} {long_wins[name]}/{len(books)}" for name, label in models
    )
    lines.extend(
        [
            "",
            "Число тестовых книг, где PPL ниже на 10 240 токенах, чем на 1024, — "
            + by_book
            + ". По четыре одинаковых целевых окна из каждой книги. Таблица по названиям хранится в "
            + stamp
            + "-books.csv.",
        ]
    )
    if args.dsa_base_control:
        lines.extend(
            [
                "",
                "Парным контролем для DSA 27M служит плотное продолжение из тех же восстановленных весов и состояния Adam. Исходная плотная 27M сохранена для сравнения масштабов.",
            ]
        )
    elif any(n == "dsa-base-s723" for n, _ in models):
        lines.extend(
            [
                "",
                "DSA 27M наследует воспроизведённую плотную траекторию. Оригинальная плотная 27M на том же расписании немного отличается численно уже до переключения; это ограничивает интерпретацию разницы.",
            ]
        )
    lines += [
        "",
        "В тестовом потоке FineWeb 64 непересекающихся окна, всего 8192 целевых токена. В непрерывных документах FineWeb 63 окна из 32 длинных страниц, 8064 цели. В PG-19 64 окна из 16 книг, 8192 цели. В корпусах с непрерывным контекстом обе длины входа целиком лежат внутри одного документа. Контекст 128, 512, 2048, 4096 и 8192 также измерен и сохранён в JSON каждой модели.",
        "",
        "## Эффект удалённого префикса",
        "",
        "Первые 9216 токенов заменены отрывком из другого документа. Последние 1024 токена и все тестовые ответы сохранены. Положительная разница NLL между заменой и оригиналом означает снижение качества после подмены. 95%-й интервал рассчитан по 2000 повторным выборкам книг, страниц или непересекающихся окон потока. В основной сетке использован один seed инициализации (723), поэтому интервалы описывают разброс тестовых примеров.",
        "",
        "| Модель | Набор | ΔNLL при подмене [95% ДИ] | ΔNLL 10k−1k [95% ДИ] |",
        "|---|---|---:|---:|",
    ]

    def fmt(x):
        return f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"

    for name, label in models:
        for suite, domain in zip(SUITES, DOMAINS):
            item = scores[name]["suites"][suite]
            lines.append(
                f"| {label} | {domain} | {fmt(item['replaced_minus_original_nll'])} | {fmt(item['long_minus_short_nll'])} |"
            )
    lines += [
        "",
        f"Парные различия между моделями рассчитаны на тех же тестовых окнах. Протокол фиксирует границы документов, тестовые позиции, контрольные суммы целевых токенов и источники префиксов для подмены. [Парные оценки с интервалами]({stamp}-paired.csv) · [Протокол](protocol.json) · [Оценки по книгам]({stamp}-books.csv) · [Каталог книг](../scratch/pg19_books.csv)",
        "",
    ]
    plot_context(scores, models, RESULT / (stamp + "-context.png"))
    lines.extend(
        [
            "",
            f"![Качество по длине контекста для каждого корпуса]({stamp}-context.png)",
            "",
        ]
    )
    target = "README.md" if args.step == 6400 else f"{stamp}.md"
    (RESULT / target).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
