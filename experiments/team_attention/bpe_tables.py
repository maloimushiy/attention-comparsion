"""Combine measurements at matching budgets; keep early checkpoints explicitly identified."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path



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
        if stage == "pretrain":
            assert Path(info["checkpoint"]).stem == f"step-{step:06d}"
        else:
            train = json.loads((raw.parent/"sft"/(name.removesuffix("-sft")+"-train.json")).read_text())
            assert train["base_step"] == step and train["output_sha256"] == info["sha256"]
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
                row["clean_norm_hits" if prefix else "length_norm_hits"] = sum(a["norm"]["correct"] for l, a in pairs)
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
    results, training_speed = [], []
    timing_origins = {}
    for path in (old/"curves").glob("*/config.json"):
        config = json.loads(path.read_text())
        timing_origins[config["mode"], config["scale"]] = config.get("transfer_step", 0) * config["tokens_per_step"]
    for path in sorted([*(old/"curves").glob("*/step-*.json"), *(raw/"curves").glob("*/metrics/step-*.json")]):
        run = json.loads(path.read_text())
        if not run.get("step") or "validation" not in run:
            continue
        if run.get("seconds", 0) > 0:
            timed_targets = run["tokens"] - timing_origins.get((run["mode"], run["scale"]), 0)
            training_speed.append(dict(mode=run["mode"], scale=run["scale"], step=run["step"],
                                       targets_seen=run["tokens"], seconds=run["seconds"],
                                       timed_targets=timed_targets, targets_per_second=timed_targets/run["seconds"]))
        for domain, score in run["validation"].items():
            assert score["starts"] == reference[domain]["starts"] and score["tokens"] == reference[domain]["tokens"]
            results.append(dict(mode=run["mode"], scale=run["scale"], step=run["step"], targets_seen=run["tokens"],
                                parameters=run["params"], domain=domain, validation_targets=score["tokens"],
                                nll=score["nll"], ppl=score["ppl"], accuracy=score["accuracy"]))
    save("bpe-validation.csv", results)
    save("bpe-training-throughput.csv", training_speed)
    forecasts(results, old, save, records)
    qa = [dict(r, pretrain_step=6400) for r in records(old/"ten-benchmarks.csv")]
    qa.extend(benchmark_rows(raw/"benchmarks", old))
    save("ten-benchmarks.csv", qa)
    timing_step = {}
    for path in (old/"performance").glob("*.json"):
        run = json.loads(path.read_text())
        step = int(Path(run["checkpoint"]).stem.removeprefix("step-"))
        mode, scale = path.stem.split("-")
        timing_step[mode, scale] = step
    perf = [dict(r, pretrain_step=timing_step[r["mode"], r["scale"]]) for r in records(old/"performance.csv")]
    for path in sorted((raw/"performance").glob("*.json")):
        if path.stem.endswith("-inference") and path.with_name(path.stem.removesuffix("-inference")+".json").exists():
            continue
        mode, scale, *suffix = path.stem.split("-")
        step = next((int(s[4:]) for s in suffix if s.startswith("step")), 6400)
        run = json.loads(path.read_text())
        assert int(Path(run["checkpoint"]).stem.removeprefix("step-")) == step
        cfg = json.loads((raw/"curves"/f"{mode}-{scale}-s723/config.json").read_text())
        alternate = any(
            r["microbatch"] != min(r["batch"], cfg["microbatch"])
            or r.get("checkpoint_from_length", cfg["checkpoint_from_length"]) != cfg["checkpoint_from_length"]
            for r in run["results"] if r.get("protocol") == "run"
        )
        for data in run["results"]:
            row = dict(data)
            row["ctx"] = row.pop("context")
            row["repetitions"] = row.pop("repeats")
            row.setdefault("protocol", "inference")
            if row["protocol"] == "run" and alternate:
                row["protocol"] = "alternate"
            perf.append(dict(mode=mode, scale=scale, pretrain_step=step, **row))
    save("bpe-performance.csv", perf)
    instruction = downstream(raw, old, save)
    coverage(raw, save, instruction)


def downstream(raw, old, save):
    historical = old.parent / "overnight"
    heldout, instruction = [], []
    expected = hashlib.sha256((historical/"scaling-heldout/protocol.json").read_bytes()).hexdigest()
    for folder, pattern in ((historical/"scaling-heldout", "*-s723/step-006400.json"), (raw/"heldout", "*-s723/step-*.json")):
        for path in sorted(folder.glob(pattern)):
            run = json.loads(path.read_text())
            assert run["protocol_sha256"] == expected
            assert run["step"] == int(path.stem.removeprefix("step-"))
            for suite, data in run["suites"].items():
                for length, values in data["scores"].items():
                    heldout.append(dict(run=run["run"], pretrain_step=run["step"], targets_seen=run["predictions"],
                                        parameters=run["parameters"], suite=suite, length=int(length.split("_")[0]),
                                        condition=length.partition("_")[2] or "intact", **values))
    for folder in (historical/"scaling-sft", raw/"sft"):
        for path in sorted(folder.glob("*-test.json")):
            label = path.stem.removesuffix("-test")
            name, stage = label.rsplit("-", 1)
            if stage not in ("base", "sft"):
                continue
            run = json.loads(path.read_text())
            training_file = folder/f"{name}-train.json"
            step = next((int(s[4:]) for s in name.split("-") if s.startswith("step")), 6400)
            if training_file.is_file():
                training = json.loads(training_file.read_text())
                assert training["base_step"] == step and training["base_sha256"] == run["base_sha256"]
            else:
                assert stage == "base" and run["score_recipe"]["model_sha256"] == run["base_sha256"]
            row = dict(model=name, pretrain_step=step, stage=stage, evaluation="full", decoder=run["decoder"],
                       decode_cap=run["decode_cap"], tool_examples=run["examples"]["tools"])
            for dataset, nll in run["nll"].items():
                row[dataset+"_nll"] = nll
            for dataset, metrics in run["metrics"].items():
                for metric, value in metrics.items():
                    row[dataset+"_"+metric] = value
            for metric, value in (run.get("oracle_arguments") or {}).items():
                row["given_function_"+metric] = value
            parts_path = folder/f"{label}-tool-parts.json"
            if parts_path.exists():
                for segment, info in json.loads(parts_path.read_text())["pieces"].items():
                    row["tool_"+segment+"_nll"] = info["mean_nll"]
                    row["tool_"+segment+"_tokens"] = info["tokens"]
            for metric, value in (run.get("ifeval") or {}).items():
                row["ifeval_"+metric] = value
            instruction.append(row)
    test_data = historical/"scaling-sft"
    reference_file = test_data/"full-base-sft-generation.jsonl"
    expected_ids = {(r["source"], r["id"]) for r in map(json.loads, reference_file.read_text().splitlines())}
    expected_hash = json.loads((test_data/"full-base-train.json").read_text())["data_sha256"]["test"]
    finished = {(r["model"], r["stage"]) for r in instruction}
    for receipt in sorted((raw/"sft-receipts").glob("*/*-generation.digest.json")):
        prediction = raw/"sft"/receipt.name.replace(".digest.json", ".jsonl")
        if not prediction.exists():
            continue
        name, stage = prediction.stem.removesuffix("-generation").rsplit("-", 1)
        if (name, stage) in finished:
            continue
        meta = json.loads(receipt.read_text())
        recipe = meta["recipe"]
        assert recipe["test_sha256"] == expected_hash
        assert hashlib.sha256(prediction.read_bytes()).hexdigest() == meta["sha256"]
        if stage == "sft":
            train = json.loads((raw/"sft"/f"{name}-train.json").read_text())
            assert (train["output_sha256"], train["base_sha256"]) == (recipe["model_sha256"], recipe["base_sha256"])
        else:
            assert stage == "base" and recipe["model_sha256"] == recipe["base_sha256"]
        examples = [json.loads(line) for line in prediction.read_text().splitlines()]
        assert len(examples) == len(expected_ids) == 384 and {(r["source"],r["id"]) for r in examples} == expected_ids
        step = next((int(s[4:]) for s in name.split("-") if s.startswith("step")), 6400)
        row = dict(model=name, pretrain_step=step, stage=stage, evaluation="generation",
                   decoder=recipe["decoder"], decode_cap=recipe["cap"], tool_examples=192)
        for source in ("tools", "dolly"):
            group = [r for r in examples if r["source"] == source]
            assert len(group) == 192
            for metric in sorted(group[0].keys() - {"completion", "id", "source"}):
                row[source+"_"+metric] = sum(r[metric] for r in group)/len(group)
        instruction.append(row)
    save("bpe-heldout.csv", heldout)
    save("tool-calling.csv", instruction)
    return instruction


def coverage(raw, save, instruction):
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
            row = dict(
                mode=mode, scale=scale, parameters=json.loads(cfg.read_text())["params"] if cfg.exists() else None,
                last_saved_update=step, target_updates=6400, pretrain_complete=step==6400,
                heldout=(raw/"heldout"/f"{name}-s723/step-006400.json").is_file(),
                performance=(raw/"performance"/f"{name}.json").is_file(),
                qa_before=(raw/"benchmarks"/f"{name}-run.json").is_file(),
                sft_train=(raw/"sft"/f"{name}-train.json").is_file(),
                sft_tool_eval=(raw/"sft"/f"{name}-sft-test.json").is_file(),
                qa_after=(raw/"benchmarks"/f"{name}-sft-run.json").is_file())
            for key, directory, suffix in (("qa_before", "benchmarks", "-run.json"), ("qa_after", "benchmarks", "-sft-run.json"),
                                           ("sft_train", "sft", "-train.json"), ("sft_tool_eval", "sft", "-sft-test.json"),
                                           ("performance", "performance", ".json")):
                steps = [6400] if row[key] else []
                for path in (raw/directory).glob(f"{name}-step*{suffix}"):
                    number = path.name.removeprefix(f"{name}-step").removesuffix(suffix)
                    if number.isdigit():
                        steps.append(int(number))
                row[key+"_steps"] = " ".join(str(s) for s in sorted(steps))
            inference = {int(s) for s in row["performance_steps"].split()}
            for path in (raw/"performance").glob(f"{name}*-inference.json"):
                measurement = json.loads(path.read_text())
                inference.add(int(Path(measurement["checkpoint"]).stem.removeprefix("step-")))
            row["inference_steps"] = " ".join(str(s) for s in sorted(inference))
            for stage, field in (("base","base_tool_generation_steps"), ("sft","tool_generation_steps")):
                scored = {int(r["pretrain_step"]) for r in instruction if r["stage"]==stage and r["model"].split("-step")[0]==name}
                row[field] = " ".join(map(str, sorted(scored)))
            result.append(row)
    save("bpe-coverage.csv", result)


def forecasts(results, old, save, records):
    import numpy as np
    from overnight.scaling_forecast import fit

    lookup = defaultdict(dict)
    for r in results:
        if r["mode"].startswith("team_"):
            key = r["mode"], r["scale"], r["step"]
            lookup[key][r["domain"]] = float(r["nll"])
    for values in lookup.values():
        values["mixture"] = .775*values["fineweb"] + .225*values["pg19"]
    prediction = records(old/"one-doubling-forecast.csv")
    comparison = records(old/"same-token-budget.csv")
    for mode, scale, step in sorted(lookup):
        for domain, value in lookup[mode, scale, step].items():
            if scale == "300m" and (mode, "base", step) in lookup:
                small = lookup[mode, "base", step][domain]
                comparison.append(dict(mode=mode, tokens=step*10240, domain=domain, nll_27m=small,
                                       nll_306m=value, larger_minus_smaller=value-small))
            if step == 6400:
                train = np.array([lookup[mode, scale, k][domain] for k in (400, 800, 1600, 3200)])
                pred, exponent = fit(train)
                prediction.append(dict(mode=mode, scale=scale, domain=domain, actual_65m=value,
                                       predicted_65m=pred, absolute_error=abs(pred-value),
                                       flat_baseline_abs_error=abs(train[-1]-value), exponent_grid_b=exponent))
    save("bpe-forecast.csv", prediction)
    save("matched-token-budget.csv", comparison)
