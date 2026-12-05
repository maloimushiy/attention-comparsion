"""Rank full answer strings under question-conditioned and question-free prompts."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from scratch_lm import load_gpt


def load(args):
    if args.model == "scratch":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
        ckpt = torch.load(args.weights, map_location="cpu")
        model = load_gpt(ckpt, device="cuda")
        return model.eval(), lambda s: tok.encode(s).ids
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    return model, lambda s: tok.encode(s, add_special_tokens=False)


def get_examples(questions, encode):
    examples = []
    for i, row in enumerate(questions):
        for opt, choice in enumerate(row["choices"]):
            answer = encode(choice.strip())
            if not answer:
                raise ValueError(f"Empty answer at {row['task']} {row['idx']}")
            for neutral in (False, True):
                question = "" if neutral else row["question"]
                prefix = encode(f"Question: {question}\nAnswer:\n")
                examples.append((i, opt, neutral, prefix, answer))
    return sorted(examples, key=lambda x: len(x[-1]) + len(x[-2]))


@torch.inference_mode()
def run(args):
    model, encode = load(args)
    score(args, model, encode)


@torch.inference_mode()
def score(args, model, encode):
    rows = [json.loads(x) for x in Path("runs/overnight/bench/questions.jsonl").read_text().splitlines()]
    examples = get_examples(rows, encode)
    scores = {}
    for start in range(0, len(examples), 16):
        group = examples[start:start+16]
        longest = max(len(x[-1])+len(x[-2])-1 for x in group)
        width = math.ceil(longest / 64) * 64 if args.model == "scratch" else longest
        inputs = torch.zeros(len(group), width, dtype=torch.long)
        batch, positions, targets = [], [], []
        for j, (_, _, _, pre, ans) in enumerate(group):
            ids = pre + ans
            inputs[j, :len(ids)-1] = torch.tensor(ids[:-1])
            batch.extend([j] * len(ans))
            positions.extend(range(len(pre)-1, len(ids)-1))
            targets.extend(ans)
        inputs = inputs.cuda()
        ix = (torch.tensor(batch, device="cuda"), torch.tensor(positions, device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.model == "qwen":
                hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state[ix]
                logits = model.lm_head(hidden)
            else:
                logits = model(inputs)[ix]
            loss = F.cross_entropy(logits.float(), torch.tensor(targets, device="cuda"), reduction="none")
        values = loss.split([len(x[-1]) for x in group])
        means = torch.stack([x.mean() for x in values]).tolist()
        scores.update({x[:3]: -value for x, value in zip(group, means)})
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as out:
        for i, row in enumerate(rows):
            cond = [scores[i, j, False] for j in range(len(row["choices"]))]
            pmi = [c - scores[i, j, True] for j, c in enumerate(cond)]
            result = dict(task=row["task"], idx=row["idx"], gold=row["gold"])
            for name, vals in (("norm", cond), ("pmi", pmi)):
                guess = max(range(len(vals)), key=vals.__getitem__)
                result[name] = dict(guess=guess, correct=int(guess==row["gold"]), scores=vals)
            print(json.dumps(result), file=out)
    tmp.replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["scratch", "qwen"], required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
