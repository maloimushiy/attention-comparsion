"""Can changing one fact in a long register change one JSON tool argument?"""
import argparse
import json
from pathlib import Path
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_eval import LENGTHS, encode


def menu(name, param, description):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {param: {"type": "string"}},
                           "required": [param]}}}


def examples(tok, n):
    for i in range(n):
        rng = random.Random(f"20261204/parcel/{i}")
        depot = rng.randrange(10000, 20000)
        keys = rng.sample(range(30000, 60000), 50)
        code_a, code_b, *other = rng.sample(range(1000, 10000), 32)
        # Both candidate codes occur elsewhere, equally often.
        distractors = [f"Depot {rng.choice(keys)} has code {rng.choice(other)}.\n" for _ in range(125)]
        for code in (code_a, code_b):
            distractors.append(f"Depot {rng.choice(keys)} has code {code}.\n")
        rng.shuffle(distractors)
        filler = encode(tok, "".join(distractors) * 10)
        funcs = [menu("get_parcel_status", "depot_code", "Look up parcel status using its four-digit depot code."),
                 menu("get_weather", "city", "Fetch weather for a city."),
                 menu("get_train_schedule", "station", "Fetch arriving trains at a station.")]
        rng.shuffle(funcs)
        turns = [{"role": "user", "content": f"Use the official register below.\n<REGISTER>\n"
                  f"Check the parcel status for depot {depot} using the appropriate function."}]
        template = tok.apply_chat_template(turns, tools=funcs, add_generation_prompt=True, tokenize=False)
        before, after = [encode(tok, s) for s in template.split("<REGISTER>")]
        for length in LENGTHS:
            for location in ("far", "near"):
                for variant, code in enumerate((code_a, code_b)):
                    evidence = encode(tok, f"\nDepot {depot} has code {code}.\n")
                    available = length - len(before) - len(evidence) - len(after)
                    assert 0 < available <= len(filler)
                    offset = int(available * (0.10, 0.35, 0.60)[i % 3]) if location == "far" else available
                    ids = before + filler[:offset] + evidence + filler[offset:available] + after
                    assert len(ids) == length
                    yield dict(task="long_tool", idx=i, tokens=length, location=location, variant=variant,
                               evidence_end=len(before)+offset+len(evidence), gold=str(code)), ids


def score(text, gold):
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    try:
        call = json.loads(matches[0]) if len(matches) == 1 else None
    except (ValueError, RecursionError):
        call = None
    valid = isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)
    name = valid and call["name"] == "get_parcel_status"
    arguments = valid and call["arguments"] == {"depot_code": gold}
    return dict(valid=int(valid), name_match=int(name), arguments=int(arguments), correct=int(name and arguments))


@torch.inference_mode()
def evaluate(args):
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    entries = sorted(examples(tok, 24), key=lambda x: x[0]["tokens"])
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as out:
        for i in range(0, len(entries), args.batch_size):
            group = entries[i:i+args.batch_size]
            inputs = tok.pad({"input_ids": [x[1] for x in group]}, padding=True, return_tensors="pt").to(model.device)
            decoded = model.generate(**inputs, max_new_tokens=72, do_sample=False, pad_token_id=tok.pad_token_id)
            outputs = tok.batch_decode(decoded[:,inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for (row, _), text in zip(group, outputs):
                print(json.dumps(dict(**row, completion=text, **score(text, row["gold"]))), file=out)
            out.flush()
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/overnight/sft/base"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    evaluate(p.parse_args())
