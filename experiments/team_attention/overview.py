"""Render a compact reader-facing table from the same raw results as the CSVs."""
import csv
from pathlib import Path


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def overview(result):
    matched = [r for r in read(result/"recall.csv") if r["series"] == "team_no_hint"]
    perf = {r["arch"]: r for r in read(result/"performance.csv")
            if r["status"] == "ok" and (r["phase"], r["length"], r["batch"]) == ("inference", "2048", "1")}
    cells = {(r["arch"], r["length"], r["keys"]): r for r in matched}
    lines = ["# Сравнение механизмов внимания", "", "## Компактные модели", "",
             "Точность MQAR указана в процентах. После обучения при длине 512 модели оценены на одинаковых тестовых входах. "
             "Для скорости показана медиана шага decode при B=1 после префикса длины 2048. Размер состояния включает все слои.", "",
             "| Механизм | Seed | 512 / 8 | 512 / 32 | 512 / 128 | 2048 / 384 | Decode, мс | Кеш, КиБ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arch in sorted({r["arch"] for r in matched}):
        rows = [cells[arch, length, keys] for length, keys in
                (("512","8"),("512","32"),("512","128"),("2048","384"))]
        p = perf.get(arch)
        vals = [arch, rows[0]["seeds"], *[f'{float(r["accuracy_pct"]):.2f}' for r in rows],
                f'{float(p["decode_ms"]):.2f}' if p else "—", f'{int(p["state_bytes"])/1024:.1f}' if p else "—"]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "[Тест с заменой значений и исходные модели](recall.csv) · [Все длины и батчи](performance.csv) · [Tiny Shakespeare](shakespeare.csv)",
              "", "## Языковые модели с BPE", "",
              "Столбцы NLL показывают валидацию на последнем сохранённом шаге. Для сравнения качества при одинаковом объёме данных "
              "выберите один шаг в [таблице по бюджетам](bpe-validation.csv). Колонки QA указывают шаги предобучения для полных прогонов "
              "десяти задач (1252 вопроса на прогон). Для точного вызова должны совпасть имя и аргументы функции. Прочерк означает отсутствие измерения.", "",
              "| Механизм | Основа | Параметры, млн | Шаг / 6400 | FineWeb NLL | PG-19 NLL | Шаги QA до / после SFT | Точные вызовы после SFT (шаг) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    split = lines.index("## Языковые модели с BPE")
    char = ["## Tiny Shakespeare", "",
            "Три серии используют один корпус и один порядок обучающих отрывков на seed. "
            "KV и MLA используют именную инициализацию автора для весов. В recurrent сохранена собственная инициализация каждого mixer, "
            "а общие слои имеют одинаковые веса. Контроль MHA обучен отдельно в каждой серии. "
            "Для KV/MLA таймер фиксирует длину префикса, для recurrent контекст decode растёт в пределах 25 шагов.", "",
            "| Серия | Механизм | Seed | PPL 1024 | PPL 2048 | Кеш при 2048, МиБ/посл. |",
            "|---|---|---:|---:|---:|---:|"]
    text = {(r["series"], r["arch"], r["length"]): r for r in read(result/"shakespeare.csv")}
    for series, arch in sorted({(x,y) for x,y,z in text}):
        a,b = text.get((series,arch,"1024")),text.get((series,arch,"2048"))
        if a and b:
            char.append(f'| {series} | {arch} | {b["seeds"]} | {float(a["mean_ppl"]):.2f} | {float(b["mean_ppl"]):.2f} | {float(b["cache_mib_per_sequence"]):.3f} |')
    lines[split:split] = char + [""]
    validation = read(result/"bpe-validation.csv")
    loss = {(r["mode"], r["scale"], r["step"], r["domain"]): r["nll"] for r in validation}
    qa_rows = read(result/"ten-benchmarks.csv")
    tools = {r["model"]: r for r in read(result/"tool-calling.csv") if r["stage"]=="sft"}
    reference = []
    for r in validation:
        if r["mode"] not in ("full", "hybrid", "dsa") or (r["domain"], r["step"]) != ("fineweb", "6400"):
            continue
        name = r["mode"]+"-"+r["scale"]
        row = dict(r, last_saved_update="6400", tool_generation_steps=tools[name]["pretrain_step"] if name in tools else "")
        for field, stage in (("qa_before_steps","pretrain"), ("qa_after_steps","sft")):
            steps = {int(q["pretrain_step"]) for q in qa_rows if (q["mode"], q["scale"], q["phase"]) == (r["mode"], r["scale"], stage)}
            row[field] = " ".join(map(str, sorted(steps)))
        reference.append(row)
    for r in reference + read(result/"bpe-coverage.csv"):
        key = r["mode"], r["scale"], r["last_saved_update"]
        nll = [loss.get((*key, d)) for d in ("fineweb", "pg19")]
        name = r["mode"]+"-"+r["scale"]
        tested = [int(x) for x in r["tool_generation_steps"].split()]
        tool = tools.get(name if 6400 in tested else f"{name}-step{max(tested)}") if tested else None
        vals = [r["mode"].removeprefix("team_"), "27M" if r["scale"]=="base" else "306M",
                f'{int(r["parameters"])/1e6:.2f}' if r["parameters"] else "—", r["last_saved_update"] or "—",
                *[f"{float(v):.3f}" if v else "—" for v in nll],
                " / ".join(r[k].replace(" ", ", ") or "—" for k in ("qa_before_steps","qa_after_steps")),
                f'{round(float(tool["tools_exact"])*int(tool["tool_examples"]))}/{tool["tool_examples"]} ({tool["pretrain_step"]})' if tool else "—"]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "[QA по задачам](ten-benchmarks.csv) · [Tool calling](tool-calling.csv) · [Время и память](bpe-performance.csv) · [Отложенные корпуса](bpe-heldout.csv)"]
    lines += ["", "## Сравнение при 1 024 000 обучающих токенов", "",
              "У всех моделей один поток из 100 обновлений. NLL приведён для FineWeb-Edu и PG-19 по отдельности. "
              "QA — доля верных ответов из 1252 при выборе по нормализованному правдоподобию. "
              "Это ранняя стадия обучения с одним seed.", "",
              "| Механизм | Малая основа, NLL FW / PG-19 | Большая основа, NLL FW / PG-19 | QA малая | QA большая |",
              "|---|---:|---:|---:|---:|"]
    qa100 = {}
    for row in qa_rows:
        if row["pretrain_step"] == "100" and row["phase"] == "pretrain":
            totals = qa100.setdefault((row["mode"], row["scale"]), [0, 0])
            totals[0] += int(row["length_norm_hits"])
            totals[1] += int(row["n"])
    for mode in ["full", *sorted({r["mode"] for r in read(result/"bpe-coverage.csv")})]:
        values = [mode.removeprefix("team_")]
        for scale in ("base", "300m"):
            nll = [loss.get((mode, scale, "100", domain)) for domain in ("fineweb", "pg19")]
            values.append(" / ".join(f"{float(x):.3f}" for x in nll) if all(nll) else "—")
        for scale in ("base", "300m"):
            counts = qa100.get((mode, scale))
            if counts:
                assert counts[1] == 1252
            values.append(f"{100*counts[0]/counts[1]:.1f}%" if counts else "—")
        if any(x != "—" for x in values[1:]):
            lines.append("| " + " | ".join(values) + " |")
    timings = {}
    for r in read(result/"bpe-performance.csv"):
        if r["ctx"] != "2048":
            continue
        if (r["batch"]=="1" and r["phase"] in ("prefill","decode")) or (r["phase"]=="optimizer_step" and r["protocol"]=="common"):
            timings.setdefault((r["mode"], r["scale"]), {}).setdefault(int(r["pretrain_step"]), {})[r["phase"]] = r
    lines += ["", "## Производительность BPE-моделей при контексте 2048", "",
              "Медианы на RTX A4000. Prefill и один шаг генерации с кешем измерены при B=1. "
              "Шаг оптимизатора обрабатывает 10 240 токенов, микробатч 2, порог пересчёта активаций 2048. "
              "Последний столбец показывает фактическую скорость тренера по смеси длин до указанного шага, включая валидацию и сохранения. "
              "При нескольких снимках выбран последний с замером обучения, иначе последний с замером инференса. "
              "На общей GPU фоновые задачи влияли на время. Прочерк означает отсутствие сопоставимого замера.", "",
              "| Механизм | Основа | Шаг | Обучение при 2048, мс/шаг | Prefill, мс | Decode, мс/токен | Кеш, МиБ | Поток, тыс. целей/с |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    speed = {(r["mode"], r["scale"], int(r["step"])): float(r["targets_per_second"])
             for r in read(result/"bpe-training-throughput.csv")}
    for (mode, scale), points in sorted(timings.items()):
        step = max(points, key=lambda s: ("optimizer_step" in points[s], s))
        p = points[step]
        vals = [mode.removeprefix("team_"), "27M" if scale=="base" else "306M", str(step)]
        for phase, field in (("optimizer_step","p50_ms"), ("prefill","p50_ms"), ("decode","p50_ms"), ("decode","cache_mib")):
            value = p.get(phase,{}).get(field)
            vals.append(f"{float(value):.2f}" if value else "—")
        observed = speed.get((mode, scale, step))
        vals.append(f"{observed/1000:.2f}" if observed is not None else "—")
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "[Все тайминги и длины](bpe-performance.csv) · [Скорость предобучения по всему потоку](bpe-training-throughput.csv)"]
    (result/"overview.md").write_text("\n".join(lines)+"\n")
