"""Combine measurements at matching budgets; keep early checkpoints explicitly identified."""
import hashlib
import json
from collections import defaultdict



def benchmark_rows(raw, old):
    rows = []
    overlap = json.loads((old / "benchmarks/overlap.json").read_text())["flagged"]
    expected_questions = json.loads((old/"benchmarks/full-base-run.json").read_text())["questions_sha256"]
    for path in sorted(raw.glob("*-run.json")):
        name = path.name.removesuffix("-run.json")
        info = json.loads(path.read_text())
        assert info["questions_sha256"] == expected_questions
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
        assert len({(row["task"], row["idx"]) for row in sides[0]}) == 1252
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
    downstream(raw, old, save)
    coverage(raw, save)


def downstream(raw, old, save):
    historical = old.parent / "overnight"
    heldout, instruction = [], []
    expected = hashlib.sha256((historical/"scaling-heldout/protocol.json").read_bytes()).hexdigest()
    for folder in (historical/"scaling-heldout", raw/"heldout"):
        for path in sorted(folder.glob("*-s723/step-006400.json")):
            run = json.loads(path.read_text())
            assert run["protocol_sha256"] == expected
            for suite, data in run["suites"].items():
                for length, values in data["scores"].items():
                    heldout.append(dict(run=run["run"], targets_seen=run["predictions"],
                                        parameters=run["parameters"], suite=suite, length=int(length.split("_")[0]),
                                        condition=length.partition("_")[2] or "intact", **values))
    for folder in (historical/"scaling-sft", raw/"sft"):
        for path in sorted(folder.glob("*-test.json")):
            label = path.stem.removesuffix("-test")
            name, stage = label.rsplit("-", 1)
            if stage not in ("base", "sft"):
                continue
            run = json.loads(path.read_text())
            row = dict(model=name, stage=stage, decoder=run["decoder"], decode_cap=run["decode_cap"])
            for dataset, nll in run["nll"].items():
                row[dataset+"_nll"] = nll
            for dataset, metrics in run["metrics"].items():
                for metric, value in metrics.items():
                    row[dataset+"_"+metric] = value
            for metric, value in (run.get("ifeval") or {}).items():
                row["ifeval_"+metric] = value
            instruction.append(row)
    save("bpe-heldout.csv", heldout)
    save("tool-calling.csv", instruction)


def coverage(raw, save):
    modes = ("team_gqa", "team_mqa", "team_mla32", "team_mla64", "team_course_gdn",
             "team_gdn", "team_gdn2", "team_kda", "team_mamba3")
    result = []
    for mode in modes:
        for scale in ("base", "300m"):
            name = f"{mode}-{scale}"
            curves = raw/"curves"/f"{name}-s723"
            points = sorted((curves/"metrics").glob("step-*.json"))
            cfg = curves/"config.json"
            step = int(points[-1].stem.split("-")[-1]) if points else None
            result.append(dict(
                mode=mode, scale=scale, parameters=json.loads(cfg.read_text())["params"] if cfg.exists() else None,
                last_saved_update=step, target_updates=6400, pretrain_complete=step==6400,
                heldout=(raw/"heldout"/f"{name}-s723/step-006400.json").is_file(),
                performance=(raw/"performance"/f"{name}.json").is_file(),
                qa_before=(raw/"benchmarks"/f"{name}-run.json").is_file(),
                sft_train=(raw/"sft"/f"{name}-train.json").is_file(),
                sft_tool_eval=(raw/"sft"/f"{name}-sft-test.json").is_file(),
                qa_after=(raw/"benchmarks"/f"{name}-sft-run.json").is_file()))
    save("bpe-coverage.csv", result)
