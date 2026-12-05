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
              "выберите один шаг в [таблице по бюджетам](bpe-validation.csv). Итоговые QA и tool calling относятся к моделям после 6400 обновлений. "
              "Доля точных вызовов требует правильных имени функции и аргументов. Прочерк означает отсутствие измерения в этом снимке.", "",
              "| Механизм | Основа | Параметры, млн | Шаг / 6400 | FineWeb NLL | PG-19 NLL | QA до / после SFT, задач | Точные вызовы после SFT, % |",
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
    loss = {(r["mode"], r["scale"], r["step"], r["domain"]): r["nll"] for r in read(result/"bpe-validation.csv")}
    tools = {r["model"]: r["tools_exact"] for r in read(result/"tool-calling.csv") if r["stage"]=="sft"}
    for r in read(result/"bpe-coverage.csv"):
        key = r["mode"], r["scale"], r["last_saved_update"]
        nll = [loss.get((*key, d)) for d in ("fineweb", "pg19")]
        exact = tools.get(r["mode"]+"-"+r["scale"])
        vals = [r["mode"].removeprefix("team_"), "27M" if r["scale"]=="base" else "306M",
                f'{int(r["parameters"])/1e6:.2f}' if r["parameters"] else "—", r["last_saved_update"] or "—",
                *[f"{float(v):.3f}" if v else "—" for v in nll],
                " / ".join("10" if r[k]=="True" else "—" for k in ("qa_before","qa_after")),
                f"{100*float(exact):.2f}" if exact else "—"]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "[QA по задачам](ten-benchmarks.csv) · [Tool calling](tool-calling.csv) · [Время и память](bpe-performance.csv) · [Отложенные корпуса](bpe-heldout.csv)"]
    (result/"overview.md").write_text("\n".join(lines)+"\n")
