"""Combine measurements at matching budgets; keep early checkpoints explicitly identified."""
import hashlib
import json
from collections import defaultdict



def benchmark_rows(raw, old):
    rows = []
    overlap = json.loads((old / "benchmarks/overlap.json").read_text())["flagged"]
    for path in sorted(raw.glob("*-run.json")):
        name = path.name.removesuffix("-run.json")
        info = json.loads(path.read_text())
        mode, scale, *suffix = name.split("-")
        stage = "sft" if "sft" in suffix else "pretrain"
        step = next((int(s[4:]) for s in suffix if s.startswith("step")), 6400)
        flagged = {tuple(x) for k, v in overlap.items() if k != "sft" or stage == "sft" for x in v}
        sides = []
        for method in ("letter", "answers"):
            source = raw / f"{name}-{method}.jsonl"
            assert hashlib.sha256(source.read_bytes()).hexdigest() == info["prediction_sha256"][source.name]
            sides.append([json.loads(line) for line in source.read_text().splitlines()])
        assert len(sides[0]) == len(sides[1]) == info["n"] == 1252
        tasks = defaultdict(list)
        for letter, answer in zip(*sides):
            assert all(letter[k] == answer[k] for k in ("task", "idx", "gold"))
            tasks[letter["task"]].append((letter, answer))
        assert len(tasks) == 10
        for task, group in sorted(tasks.items()):
            row = dict(mode=mode, scale=scale, phase=stage, pretrain_step=step, task=task, n=len(group))
            for prefix, pairs in (("", group), ("clean_", [(l, a) for l, a in group if (task, l["idx"]) not in flagged])):
                row[prefix+"n"] = len(pairs)
                row[prefix+"letter_hits"] = sum(l["correct"] for l, a in pairs)
                row[prefix+"length_norm_hits"] = sum(a["norm"]["correct"] for l, a in pairs)
                row[prefix+"pmi_hits"] = sum(a["pmi"]["correct"] for l, a in pairs)
            row["chance_accuracy"] = sum(1 / len(a["norm"]["scores"]) for _, a in group) / len(group)
            rows.append(row)
    return rows


def build(raw, old, save, records):
    reference = json.loads((old/"curves/full-base/step-000100.json").read_text())["validation"]
    manifests = json.loads((old/"curves/full-base/config.json").read_text())
    for config in (raw/"curves").glob("*/config.json"):
        run = json.loads(config.read_text())
        assert all(run[k] == manifests[k] for k in ("sources", "tokenizer_sha256", "tokens_per_step", "data_seed"))
    results = []
    for path in sorted([*(old/"curves").glob("*/step-*.json"), *(raw/"curves").glob("*/metrics/step-*.json")]):
        run = json.loads(path.read_text())
        if not run.get("step") or "validation" not in run:
            continue
        for domain, score in run["validation"].items():
            assert score["starts"] == reference[domain]["starts"] and score["tokens"] == reference[domain]["tokens"]
            results.append(dict(mode=run["mode"], scale=run["scale"], step=run["step"], targets_seen=run["tokens"],
                                parameters=run["params"], domain=domain, validation_targets=score["tokens"],
                                nll=score["nll"], ppl=score["ppl"], accuracy=score["accuracy"]))
    save("bpe-validation.csv", results)
    qa = [dict(r, pretrain_step=6400) for r in records(old/"ten-benchmarks.csv")]
    qa.extend(benchmark_rows(raw/"benchmarks", old))
    save("ten-benchmarks.csv", qa)
    perf = [dict(r, pretrain_step=6400) for r in records(old/"performance.csv")]
    for path in sorted((raw/"performance").glob("*.json")):
        mode, scale, *suffix = path.stem.split("-")
        step = next((int(s[4:]) for s in suffix if s.startswith("step")), 6400)
        run = json.loads(path.read_text())
        for data in run["results"]:
            row = dict(data)
            row["ctx"] = row.pop("context")
            row["repetitions"] = row.pop("repeats")
            row.setdefault("protocol", "inference")
            perf.append(dict(mode=mode, scale=scale, pretrain_step=step, **row))
    save("bpe-performance.csv", perf)
