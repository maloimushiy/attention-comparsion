"""Instruction tuning and heldout evaluation of a TinyStories-pretrained decoder."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scratch_lm import load_gpt, save

DATA = Path("runs/overnight/sft/data")
OUTPUT = Path("results/overnight/scratch-sft")
RUN = Path("runs/overnight/scratch-sft")
EOS = 0


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def encode(row, tokenizer):
    schema = ""
    if row["source"] == "tools":
        schema = "Available functions:\n" + json.dumps(row["tools"], ensure_ascii=False, separators=(",", ":")) + "\n"
        text = json.dumps(row["answer"], ensure_ascii=False, separators=(",", ":"))
    else:
        text = row["answer"]
    pre = tokenizer.encode(f'{schema}Question: {row["query"]}\nAnswer:\n').ids
    ans = tokenizer.encode(text).ids + [EOS]
    assert pre and ans and len(pre) + len(ans) <= 8192
    return dict(pre=pre, ans=ans, row=row)


def batches(data, batch, seed=None):
    if seed is None:
        data = sorted(data, key=lambda x: len(x["pre"]) + len(x["ans"]))
    else:
        rng = random.Random(seed)
        data = list(data)
        rng.shuffle(data)
        # Bucket nearby lengths to reduce padding, then shuffle the batch order.
        data = [item for i in range(0, len(data), 96) for item in
                sorted(data[i:i+96], key=lambda x: len(x["pre"]) + len(x["ans"]))]
    groups = [data[i:i+batch] for i in range(0, len(data), batch)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def loss_batch(model, group, train):
    seqs = [x["pre"] + x["ans"] for x in group]
    width = math.ceil((max(map(len, seqs)) - 1) / 64) * 64
    inputs = torch.full((len(group), width), EOS, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    for i, (row, ids) in enumerate(zip(group, seqs)):
        inputs[i, :len(ids)-1] = torch.tensor(ids[:-1])
        labels[i, len(row["pre"])-1:len(ids)-1] = torch.tensor(row["ans"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs.cuda())
        if train:
            return F.cross_entropy(logits.flatten(0, 1), labels.cuda().flatten())
        loss = F.cross_entropy(logits.flatten(0, 1), labels.cuda().flatten(), reduction="none")
    return loss.reshape_as(inputs).sum(-1).cpu().tolist()


@torch.inference_mode()
def evaluate(model, split):
    model.eval()
    totals, counts = Counter(), Counter()
    for group in batches(split, 8):
        for ex, loss in zip(group, loss_batch(model, group, False)):
            source = ex["row"]["source"]
            totals[source] += loss
            counts[source] += len(ex["ans"])
    return {k: totals[k] / counts[k] for k in sorted(counts)}


def token_f1(a, b):
    a, b = Counter(a.lower().split()), Counter(b.lower().split())
    return 2 * sum((a & b).values()) / max(1, a.total() + b.total())


@torch.inference_mode()
def generation(model, tokenizer, split):
    model.eval()
    all_rows = []
    for group in batches(split, 12):
        # Right pad, gather the logit at each actual prefix end. Each generated
        # token is written directly after its own prefix before the next step.
        positions = torch.tensor([len(ex["pre"]) for ex in group], device="cuda")
        cap = 96
        width = math.ceil((int(positions.max()) + cap) / 64) * 64
        ids = torch.zeros(len(group), width, dtype=torch.long, device="cuda")
        generated = torch.zeros(len(group), cap, dtype=torch.long, device="cuda")
        for i, ex in enumerate(group):
            ids[i, :len(ex["pre"])] = torch.tensor(ex["pre"], device="cuda")
        done = torch.zeros(len(group), dtype=torch.bool, device="cuda")
        indices = torch.arange(len(group), device="cuda")
        for step in range(cap):
            used = math.ceil(int(positions.max()) / 64) * 64
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids[:, :used])[indices, positions - 1]
            next_ids = torch.where(done, EOS, logits.argmax(-1))
            ids[indices, positions] = next_ids
            generated[:, step] = next_ids
            positions += 1
            done |= next_ids == EOS
            if done.all():
                break
        for ex, tokens in zip(group, generated.tolist()):
            truncated = EOS not in tokens
            answer = tokenizer.decode(tokens[:tokens.index(EOS)] if not truncated else tokens)
            answer = ex.get("forced_text", "") + answer
            row = ex["row"]
            result = dict(id=row["id"], source=row["source"], completion=answer, truncated=int(truncated))
            if row["source"] == "tools":
                try:
                    obj = json.loads(answer)
                except (ValueError, RecursionError):
                    obj = None
                valid = isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict)
                result.update(valid=int(valid), name=int(valid and obj["name"] == row["answer"]["name"]),
                              exact=int(valid and obj == row["answer"]))
            else:
                result["word_f1"] = token_f1(answer, row["answer"])
            all_rows.append(result)
    return all_rows


@torch.inference_mode()
def qa(model, tokenizer):
    questions = [json.loads(x) for x in Path("runs/overnight/bench/questions.jsonl").read_text().splitlines()]
    tokens = [tokenizer.encode(c).ids for c in "ABCDEF"]
    assert all(len(entry) == 1 for entry in tokens)
    tokens = [entry[0] for entry in tokens]
    records = []
    for start in range(0, len(questions), 12):
        rows = questions[start:start+12]
        prompts = []
        for r in rows:
            choices = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDEF", r["choices"]))
            prompts.append(tokenizer.encode(f'Question: {r["question"]}\n{choices}\nRespond with the letter of the correct option.\nAnswer:\n').ids)
        width = math.ceil(max(map(len, prompts)) / 64) * 64
        ids = torch.zeros(len(rows), width, device="cuda", dtype=torch.long)
        for i, item in enumerate(prompts):
            ids[i, :len(item)] = torch.tensor(item, device="cuda")
        pos = torch.tensor([len(x)-1 for x in prompts], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(ids)[torch.arange(len(rows), device="cuda"), pos][:, tokens].float().cpu()
        for row, logits in zip(rows, scores):
            pred = int(logits[:len(row["choices"])].argmax())
            records.append(dict(task=row["task"], idx=row["idx"], gold=row["gold"], guess=pred, correct=int(pred==row["gold"])))
    return records


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--phase", choices=["train", "score"], required=True)
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    torch.manual_seed(427)
    out = RUN / args.name
    out.mkdir(exist_ok=True, parents=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    tokenizer = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    state = torch.load(args.base, map_location="cpu")
    model = load_gpt(state, device="cuda")
    splits = {}
    for split in (["train", "val"] if args.phase == "train" else ["test"]):
        splits[split] = [encode(json.loads(s), tokenizer) for s in (DATA / f"{split}.jsonl").read_text().splitlines()]
    if args.phase == "train":
        initial = evaluate(model, splits["val"])
        history = [dict(epoch=0, val=initial)]
        best = sum(initial.values())
        save(out / "best.pt", dict(model=model.state_dict(), epoch=0, mode=state["mode"], scale=state.get("scale","base")))
        opt = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0.05, fused=True)
        groups_per_epoch = math.ceil(len(splits["train"]) / 8)
        steps = groups_per_epoch * args.epochs
        seen_tokens = 0
        then = time.perf_counter()
        for epoch in range(1, args.epochs+1):
            model.train()
            for j, group in enumerate(batches(splits["train"], 8, 427 + epoch)):
                t = (epoch-1) * groups_per_epoch + j+1
                rate = min(t / 40, 1.) * (0.25 + 0.75 * (1 + math.cos(math.pi * t / steps)) / 2)
                opt.param_groups[0]["lr"] = rate * 0.00015
                opt.zero_grad(set_to_none=True)
                loss = loss_batch(model, group, True)
                if not torch.isfinite(loss):
                    raise ValueError(f"non-finite loss at {t}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                seen_tokens += sum(len(ex["ans"]) for ex in group)
            val = evaluate(model, splits["val"])
            history.append(dict(epoch=epoch, val=val, target_tokens=seen_tokens, seconds=time.perf_counter()-then))
            print(args.name, history[-1], flush=True)
            if sum(val.values()) < best:
                best = sum(val.values())
                save(out / "best.pt", dict(model=model.state_dict(), epoch=epoch, mode=state["mode"], scale=state.get("scale","base")))
        info = dict(base=str(args.base), base_sha256=digest(args.base), base_step=state["step"], params=sum(x.numel() for x in model.parameters()),
                    history=history, output_sha256=digest(out / "best.pt"))
        (OUTPUT / f"{args.name}-train.json").write_text(json.dumps(info, indent=2)+"\n")
    else:
        for version in ("base", "sft"):
            if version == "sft":
                model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["model"])
            nll = evaluate(model, splits["test"])
            rows = generation(model, tokenizer, splits["test"])
            write_jsonl(OUTPUT / f"{args.name}-{version}-generation.jsonl", rows)
            write_jsonl(OUTPUT / f"{args.name}-{version}-qa.jsonl", qa(model, tokenizer))
            metrics = {source: {k: sum(r[k] for r in group)/len(group) for k in group[0] if k not in ("completion","id","source")}
                       for source in ("tools", "dolly") for group in [[r for r in rows if r["source"]==source]]}
            (OUTPUT / f"{args.name}-{version}-test.json").write_text(json.dumps(dict(nll=nll, metrics=metrics), indent=2)+"\n")


if __name__ == "__main__":
    main()
