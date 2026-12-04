"""Generate and score fixed IFEval and BFCL-v3 subsets with the Qwen template."""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import requests
import torch

BASE = Path("runs/overnight/sft/base")
DATA = Path("runs/overnight/bench/chat")
BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/"
IFEVAL = "https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
GRADER = "https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/"
CATEGORIES = ("simple", "multiple", "irrelevance")
EXCLUDE = re.compile(r"\b(weapon|bomb|explosive|malware|exploit|hacking|pathogen|toxin|firearm|nuclear|suicide)s?\b", re.I)


def fetch(url, path):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return dict(url=url, sha256=hashlib.sha256(response.content).hexdigest())


def lines(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    manifest["IFEval"] = fetch(IFEVAL, DATA / "ifeval.jsonl")
    for name in ("evaluation_lib", "instructions", "instructions_util", "instructions_registry"):
        path = DATA / "instruction_following_eval" / f"{name}.py"
        manifest[name] = fetch(GRADER + f"{name}.py", path)
    for category in CATEGORIES:
        filename = f"BFCL_v3_{category}.json"
        manifest[category] = fetch(BFCL + filename, DATA / filename)
        if category != "irrelevance":
            manifest[f"{category}_keys"] = fetch(BFCL + "possible_answer/" + filename, DATA / f"keys_{category}.json")
    (DATA / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


def schema(node):
    if not isinstance(node, dict):
        return node
    out = dict(node)
    if "type" in out:
        types = {"dict": "object", "float": "number", "list": "array", "tuple": "array",
                 "bool": "boolean", "int": "integer", "str": "string"}
        out["type"] = types.get(out["type"], out["type"])
    if "properties" in out:
        out["properties"] = {name: schema(value) for name, value in out["properties"].items()}
    if "items" in out:
        out["items"] = schema(out["items"])
    return out


def tasks():
    records = []
    for category in ("IFEval", *CATEGORIES):
        if category == "IFEval":
            rows = lines(DATA / "ifeval.jsonl")
        else:
            rows = lines(DATA / f"BFCL_v3_{category}.json")
            if category != "irrelevance":
                keys = {r["id"]: r["ground_truth"] for r in lines(DATA / f"keys_{category}.json")}
        rng = random.Random(f"20261204/{category}")
        rng.shuffle(rows)
        count = 0
        for row in rows:
            if EXCLUDE.search(json.dumps(row)):
                continue
            if category == "IFEval":
                rec = dict(task=category, idx=row["key"], turns=[dict(role="user", content=row["prompt"])],
                           tools=None, gold=row)
            else:
                functions = [dict(type="function", function={**fn, "parameters": schema(fn["parameters"])})
                             for fn in row["function"]]
                rec = dict(task=category, idx=row["id"], turns=row["question"][0], tools=functions,
                           gold=[] if category == "irrelevance" else keys[row["id"]])
            records.append(rec)
            count += 1
            if count == 96:
                break
    return records


def equal(value, candidate):
    if isinstance(value, bool) or isinstance(candidate, bool):
        return type(value) is type(candidate) and value == candidate
    return value == candidate


def tool_grade(text, gold, category):
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    objects = []
    for match in matches:
        try:
            objects.append(json.loads(match))
        except (ValueError, TypeError):
            pass
    valid = (len(objects) == len(matches) == 1 and isinstance(objects[0], dict)
             and isinstance(objects[0].get("arguments"), dict) and isinstance(objects[0].get("name"), str))
    if category == "irrelevance":
        # Conservative abstention also rejects an unwrapped JSON call or empty output.
        passed = bool(text.strip()) and not re.search(r'<\s*/?tool_call|["\']arguments["\']\s*:', text)
        return dict(correct=int(passed), valid_call=int(valid))
    if not valid or len(gold) != 1:
        return dict(correct=0, valid_call=int(valid), name_match=0)
    name, reference = next(iter(gold[0].items()))
    call = objects[0]
    args = call["arguments"]
    match = call["name"] == name
    # BFCL's empty-string alternative permits omitting an optional parameter.
    args_ok = set(args) <= set(reference) and all(
        any(equal(args[key], a) for a in allowed) if key in args else "" in allowed
        for key, allowed in reference.items()
    )
    return dict(correct=int(match and args_ok), valid_call=1, name_match=int(match))


@torch.inference_mode()
def evaluate(args):
    from langdetect import DetectorFactory
    from transformers import AutoModelForCausalLM, AutoTokenizer
    DetectorFactory.seed = 0
    sys.path.insert(0, str(DATA.resolve()))
    from instruction_following_eval import evaluation_lib as grader

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    records = tasks()
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as out:
        for i in range(0, len(records), 12):
            batch = records[i:i + 12]
            cap = 768 if batch[0]["task"] == "IFEval" else 128
            prompts = [tok.apply_chat_template(r["turns"], tools=r["tools"], tokenize=False,
                                               add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            output = model.generate(**inputs, do_sample=False, max_new_tokens=cap,
                                    pad_token_id=tok.pad_token_id)[:, inputs.input_ids.shape[1]:]
            for row, tokens in zip(batch, output):
                answer = tok.decode(tokens, skip_special_tokens=True)
                done = set(tokens.tolist()) & {tok.eos_token_id, tok.pad_token_id}
                if row["task"] == "IFEval":
                    gold = row["gold"]
                    item = grader.InputExample(**gold)
                    score = grader.test_instruction_following_strict(item, {item.prompt: answer})
                    metrics = dict(correct=int(score.follow_all_instructions), constraints=score.follow_instruction_list)
                else:
                    metrics = tool_grade(answer, row["gold"], row["task"])
                print(json.dumps(dict(task=row["task"], idx=row["idx"], truncated=int(not done and len(tokens)==cap),
                                      completion=answer, **metrics)), file=out)
            out.flush()
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.prepare:
        prepare()
    else:
        evaluate(a)
