"""Freeze the validation examples and option order used by the overnight checks."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests

SEED = 20261204
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
SOURCES = {
    "ARC-Easy": (*ARC, "ARC-Easy"),
    "ARC-Challenge": (*ARC, "ARC-Challenge"),
    "OpenBookQA": ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", "main"),
    "SciQ": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", "data"),
    "WinoGrande": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "winogrande_xl"),
    "BoolQ": ("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", "data"),
    "HellaSwag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data"),
    "CommonsenseQA": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155", "data"),
    "SST-2": ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c", "sst2"),
    "COPA": ("aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646", "copa"),
}


def unpack(task, row):
    if task in ("ARC-Easy", "ARC-Challenge", "OpenBookQA", "CommonsenseQA"):
        return (row.get("question", row.get("question_stem")), row["choices"]["text"],
                row["choices"]["label"].index(row["answerKey"]))
    if task == "SciQ":
        return (row["support"] + "\n\n" + row["question"],
                [row["correct_answer"]] + [row[f"distractor{i}"] for i in range(1, 4)], 0)
    if task == "WinoGrande":
        return ("Fill in the blank.\n" + row["sentence"],
                [row["option1"], row["option2"]], int(row["answer"]) - 1)
    if task == "BoolQ":
        return row["passage"] + "\n\n" + row["question"] + "?", ["no", "yes"], int(row["answer"])
    if task == "HellaSwag":
        return "Choose the most plausible continuation.\n" + row["ctx"], row["endings"], int(row["label"])
    if task == "SST-2":
        return "What is the sentiment of this review?\n" + row["sentence"], ["negative", "positive"], row["label"]
    if task == "COPA":
        direction = {"cause": "most likely cause", "effect": "most likely effect"}[row["question"]]
        return f'{row["premise"]}\nWhat is the {direction}?', [row["choice1"], row["choice2"]], row["label"]
    raise KeyError(task)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    records, manifest = [], {}
    for task, (repo, rev, subset) in SOURCES.items():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{subset}/validation-00000-of-00001.parquet"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        rows = pq.read_table(io.BytesIO(response.content)).to_pylist()
        rng = random.Random(f"{SEED}/{task}")
        used = set()
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        for i in indices:
            stem, choices, answer = unpack(task, rows[i])
            if not stem or stem in used or len(set(choices)) != len(choices):
                continue
            assert 0 <= answer < len(choices) <= 6
            used.add(stem)
            order = list(range(len(choices)))
            rng.shuffle(order)
            records.append(dict(task=task, idx=i, question=stem, choices=[choices[j] for j in order],
                                gold=order.index(answer)))
            if len(used) == 128:
                break
        manifest[task] = dict(source=url, file_sha256=hashlib.sha256(response.content).hexdigest(),
                              n=len(used), available=len(rows))
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    (directory / "questions.jsonl").write_bytes(content)
    manifest["questions_sha256"] = hashlib.sha256(content).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
