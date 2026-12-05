"""Rebuild the RTX A4000 tables from the committed per-seed and per-question records."""
import csv
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results/kirillov-a4000"
SEEDS = {73, 101, 137}


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(groups):
    rows = []
    for (model, condition), seeds in sorted(groups.items()):
        if seeds.keys() != SEEDS:
            raise ValueError(f"Incomplete seeds for {model} at {condition}")
        correct, queries = map(sum, zip(*seeds.values()))
        rates = [100 * hits / n for hits, n in seeds.values()]
        rows.append(dict(model=model, condition=condition, seeds=len(seeds), correct=correct,
                         queries=queries, accuracy_pct=round(100 * correct / queries, 5),
                         min_seed_pct=round(min(rates), 5), max_seed_pct=round(max(rates), 5)))
    return rows


def quality():
    mqar = defaultdict(dict)
    for path in OUT.glob("qsa/*/scores.csv"):
        for r in read_csv(path):
            if r["split"] == "test" and int(r["length"]) == 512:
                label = "full-bf16" if r["model"] == "full" else r["model"]
                mqar[label, int(r["keys"])][int(r["seed"])] = (int(r["correct"]), int(r["queries"]))
    for path in OUT.glob("strided/*/by-distance.csv"):
        for r in read_csv(path):
            by_seed = mqar[r["pattern"], int(r["keys"])]
            seed = int(r["seed"])
            hits, n = by_seed.get(seed, (0, 0))
            by_seed[seed] = (hits + int(r["correct"]), n + int(r["queries"]))
    expected = {"full-bf16", "dsa", "qsa-r4-d64", "full", "window47", "strided32", "strided31", "strided15"}
    assert mqar.keys() == {(model, keys) for model in expected for keys in (8, 32, 128)}
    for (_, keys), seeds in mqar.items():
        assert all(n == 512 * keys for _, n in seeds.values())
    write_csv("mqar.csv", aggregate(mqar))

    stress = defaultdict(dict)
    for path in OUT.glob("differential/*/stress-by-seed.csv"):
        for r in read_csv(path):
            stress[r["arch"], int(r["level"])][int(r["seed"])] = (int(r["correct"]), int(r["queries"]))
    assert {m for m, _ in stress} == {"softmax", "diff"}
    write_csv("differential-stress.csv", aggregate(stress))


def benchmarks():
    rows = []
    qa = OUT / "qsa/qa"
    baselines = OUT.parent / "scaling/benchmarks"
    question_set = None
    for name, folder in (("full-paired-control", qa), ("dsa-base", baselines), ("qsa-base", qa)):
        predictions = {}
        for protocol in ("letter", "answers"):
            lines = (folder / f"{name}-{protocol}.jsonl").read_text().splitlines()
            records = [json.loads(line) for line in lines]
            predictions[protocol] = {(r["task"], r["idx"]): r for r in records}
            assert len(lines) == len(predictions[protocol]) == 1252
        letter, answers = predictions["letter"], predictions["answers"]
        assert letter.keys() == answers.keys()
        questions = {key: record["gold"] for key, record in letter.items()}
        if question_set is None:
            question_set = questions
        assert question_set == questions
        tasks = sorted({task for task, _ in letter})
        assert len(tasks) == 10
        for task in tasks:
            keys = [key for key in letter if key[0] == task]
            assert all(letter[k]["gold"] == answers[k]["gold"] for k in keys)
            rows.append(dict(model=name, task=task, questions=len(keys),
                             letter_hits=sum(letter[k]["correct"] for k in keys),
                             length_norm_hits=sum(answers[k]["norm"]["correct"] for k in keys),
                             pmi_hits=sum(answers[k]["pmi"]["correct"] for k in keys)))
    write_csv("ten-benchmarks.csv", rows)


if __name__ == "__main__":
    quality()
    benchmarks()
