"""Paired multiple-choice evaluation and a tokenizer-exact long-address probe."""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = "ABCDEF"
LENGTHS = (1024, 2048, 4096, 8192, 10240)
DEPTHS = (0.10, 0.35, 0.65, 0.90)
SEED = 20261204


def message(tok, user):
    turns = [{"role": "system", "content": "You are a helpful assistant."},
             {"role": "user", "content": user}]
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)


def options(tok, model, records, batch_size):
    label_ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(ids) == 1 for ids in label_ids)
    label_ids = [ids[0] for ids in label_ids]
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        prompts = []
        for row in batch:
            answers = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, row["choices"]))
            query = f'{row["question"]}\n{answers}\nRespond with the letter of the correct option.'
            prompts.append(message(tok, query) + "Answer:")
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        # Left padding needs explicit positions for identical single- and multi-item inference.
        pos = (inputs.attention_mask.cumsum(dim=1) - 1).clamp(min=0)
        logits = model(**inputs, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1]
        scores = logits[:, label_ids].float().cpu().tolist()
        for row, item_scores, mask in zip(batch, scores, inputs.attention_mask):
            scores_valid = item_scores[:len(row["choices"])]
            guess = max(range(len(scores_valid)), key=scores_valid.__getitem__)
            yield dict(task=row["task"], idx=row["idx"], gold=row["gold"], guess=guess,
                       correct=int(guess == row["gold"]), tokens=int(mask.sum()), logits=scores_valid)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def long_setup(tok, i):
    rng = random.Random(f"overnight/long/{SEED}/{i}")
    codes = rng.sample(range(1000, 10000), 18)
    keys = rng.sample(range(10000, 99999), 18)
    key, gold = keys[0], codes[0]
    # Other depots also use the target code. It cannot be inferred by eliminating
    # codes that already belong to an unrelated depot.
    filler = []
    for _ in range(800):
        k = rng.choice(keys[1:])
        c = rng.choice(codes)
        filler.append(f"Depot {k} has access code {c}.\n")
    template = message(tok, f"Read the register.\n<REGISTER>\nWhat is the access code for depot {key}? Reply with four digits only.")
    before, after = template.split("<REGISTER>")
    return (encode(tok, before), encode(tok, after + "The code is "), encode(tok, "".join(filler)),
            [encode(tok, f"\nDepot {k} has access code {gold}.\n") for k in (key, keys[1])], str(gold))


def long_inputs(tok, examples):
    for i in range(examples):
        before, after, filler, inserts, gold = long_setup(tok, i)
        for length in LENGTHS:
            for removed, insert in enumerate(inserts):
                available = length - len(before) - len(after) - len(insert)
                depth = DEPTHS[i % len(DEPTHS)]
                offset = int(available * depth)
                assert 0 < offset < available <= len(filler)
                tokens = before + filler[:offset] + insert + filler[offset:available] + after
                assert len(tokens) == length
                yield dict(task="long_register", idx=i, tokens=length, depth=depth,
                           removed=bool(removed), gold=gold, position=len(before) + offset), tokens


def long_probe(tok, model, size, batch_size):
    samples = sorted(long_inputs(tok, size), key=lambda x: x[0]["tokens"])
    for start in range(0, len(samples), batch_size):
        group = samples[start:start + batch_size]
        # Group size can straddle context lengths for custom CLI sample counts.
        rows, sequences = zip(*group)
        inputs = tok.pad({"input_ids": list(sequences)}, padding=True, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        then = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        out = model.generate(**inputs, do_sample=False, max_new_tokens=6, use_cache=True,
                             pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - then
        peak = torch.cuda.max_memory_allocated() / 2**20
        outputs = tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for row, answer in zip(rows, outputs):
            found = re.match(r"\s*([0-9]{4})(?![0-9])", answer)
            guess = found.group(1) if found else ""
            yield dict(**row, guess=guess, completion=answer, correct=int(guess == row["gold"]),
                       batch_seconds=seconds, batch_size=len(group), peak_mib=round(peak, 1))


@torch.inference_mode()
def run(args):
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, torch_dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval()
    if args.adapter:
        from peft import PeftModel
        mod = PeftModel.from_pretrained(mod, args.adapter).merge_and_unload().eval()
    if args.task == "qa":
        content = args.questions.read_bytes()
        manifest = json.loads((args.questions.parent / "manifest.json").read_text())
        assert hashlib.sha256(content).hexdigest() == manifest["questions_sha256"]
        records = [json.loads(line) for line in content.splitlines()]
        results = options(tok, mod, records, args.batch_size)
    else:
        results = long_probe(tok, mod, args.long_examples, args.batch_size)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as out:
        for i, row in enumerate(results, start=1):
            print(json.dumps(row), file=out)
            if i % 64 == 0:
                out.flush()
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/overnight/sft/base"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--task", choices=["qa", "long"], required=True)
    p.add_argument("--questions", type=Path, default=Path("runs/overnight/bench/questions.jsonl"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--long-examples", type=int, default=32)
    run(p.parse_args())
