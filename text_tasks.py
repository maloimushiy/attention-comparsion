"""Held-out next-line ranking, sample generation and an empirical character bigram control."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from text_lm import RESULTS, CharLM, corpus, run_folder


def save(name, rows):
    path = RESULTS / name
    with path.with_suffix(".tmp").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def questions(text):
    # All four options are dialogue lines, with the same punctuation class and similar length.
    lines = [
        (m.start(), m.group())
        for m in re.finditer(r"(?m)^[^\n]+$", text)
        if 16 <= len(m.group()) <= 85 and m.start() >= 2048 and not m.group().isupper()
    ]
    rng = np.random.default_rng(55019)
    picked = []
    for index in rng.permutation(len(lines)):
        start, gold = lines[index]
        pool = sorted(
            {
                line
                for _, line in lines
                if line != gold
                and line[-1] == gold[-1]
                and abs(len(line) - len(gold)) <= 5
                and line not in text[start - 2048 : start]
            }
        )
        if len(pool) < 3:
            continue
        options = [gold, *rng.choice(pool, 3, replace=False).tolist()]
        rng.shuffle(options)
        picked.append(dict(offset=start, options=options, answer=options.index(gold)))
        if len(picked) == 192:
            break
    return picked


@torch.inference_mode()
def rank(model, table, alphabet, test, items):
    targets = []
    model_answers = []
    bigram_answers = []
    context_length = model.position.num_embeddings
    ids = {c: i for i, c in enumerate(alphabet)}
    for j in range(0, len(items), 4):
        inputs = []
        spans = []
        for item in items[j : j + 4]:
            opts = item["options"]
            n = context_length - max(map(len, opts))
            context = test[item["offset"] - n : item["offset"]]
            targets.append(item["answer"])
            for candidate in opts:
                suffix = torch.tensor([ids[c] for c in candidate])
                inputs.append(
                    F.pad(
                        torch.cat((context, suffix)),
                        (0, context_length - n - len(suffix)),
                    )
                )
                spans.append((n - 1, len(suffix)))
        x = torch.stack(inputs).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[0]
        scores = (
            logits[:, :-1]
            .float()
            .log_softmax(-1)
            .gather(-1, x[:, 1:, None])
            .squeeze(-1)
        )
        bg = table[x[:, :-1], x[:, 1:]]
        for values, out in ((scores, model_answers), (bg, bigram_answers)):
            means = torch.stack(
                [row[a : a + n].mean() for row, (a, n) in zip(values, spans)]
            )
            out.extend(means.reshape(-1, 4).argmax(-1).tolist())
    return targets, model_answers, bigram_answers


@torch.inference_mode()
def generate(
    model, alphabet, prompt, chars=256, temperature=0.85, top_k=None, seed=8873
):
    if not prompt or any(c not in alphabet for c in prompt):
        raise ValueError("Provide a nonempty prompt using corpus characters")
    if chars < 0 or temperature <= 0 or (top_k is not None and top_k < 1):
        raise ValueError("Invalid sampling settings")
    device = model.token.weight.device
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = [alphabet.index(c) for c in prompt]
    for _ in range(chars):
        x = torch.tensor([ids[-model.position.num_embeddings :]], device=device)
        length = x.size(1)
        x = F.pad(x, (0, (-length) % 32))
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            scores = model(x)[0][0, length - 1].float() / temperature
        if top_k:
            threshold = scores.topk(min(top_k, len(scores))).values[-1]
            scores = scores.masked_fill(scores < threshold, -float("inf"))
        ids.append(torch.multinomial(scores.softmax(-1), 1, generator=gen).item())
    return "".join(alphabet[i] for i in ids)


def load_model(mode, width, seed=73, context=1024, device="cuda", checkpoint=None):
    alphabet, _ = corpus()
    path = checkpoint or (run_folder(mode, width, seed, context) / "best.pt")
    if checkpoint is None and not path.exists():
        path = Path("checkpoints") / f"shakespeare-{mode}-{context}-s{seed}.pt"
    state = torch.load(path, weights_only=True, map_location=device)
    config = state.get("config")
    if config is not None and (config["mode"], config["context"], config["width"]) != (
        mode,
        context,
        width,
    ):
        raise ValueError(f"Checkpoint expects {config}")
    model = CharLM(mode, len(alphabet), width, context).to(device).eval()
    model.load_state_dict(state["model"])
    return model


def main():
    from text_lm import evaluate

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("full", "sharp", "hybrid", "dsa"))
    parser.add_argument("--context", type=int, choices=(1024, 2048), required=True)
    args = parser.parse_args()
    alphabet, (train, _, test) = corpus()
    table = torch.bincount(
        train[:-1] * len(alphabet) + train[1:], minlength=len(alphabet) ** 2
    )
    counts = table.reshape(len(alphabet), -1).double() + 0.1
    logp = (counts / counts.sum(-1, keepdim=True)).log().cuda()
    ends = torch.arange(2048, len(test), 128)
    idx = (ends[:, None] + torch.arange(-127, 1)).reshape(-1)
    nll = -logp[test[idx - 1].cuda(), test[idx].cuda()].mean().item()
    test_text = "".join(alphabet[i] for i in test.tolist())
    items = questions(test_text)
    assert len(items) == 192 and len({i["offset"] for i in items}) == 192
    folder = run_folder(args.mode, 256, 73, args.context)
    model = load_model(args.mode, 256, context=args.context)
    gold, pred, bg = rank(model, logp, alphabet, test, items)
    rows = [
        dict(offset=q["offset"], answer=a, pred=b, bigram=c)
        for q, a, b, c in zip(items, gold, pred, bg)
    ]
    with (folder / "ranking.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tested = [
        evaluate(model, test.cuda(), length, 4, anchor=2048)
        for length in (256, 512, 1024, 2048)
        if length <= args.context
    ]
    metrics = dict(
        mode=args.mode,
        context=args.context,
        ranking=int((np.array(gold) == pred).sum()),
        n_questions=len(items),
        bigram_ranking=int((np.array(gold) == bg).sum()),
        bigram_bpc=nll / math.log(2),
        test=tested,
    )
    (folder / "sample.txt").write_text(generate(model, alphabet, "KING RICHARD III:\n"))
    (folder / "heldout.tmp").write_text(json.dumps(metrics, indent=2))
    (folder / "heldout.tmp").replace(folder / "heldout.json")


if __name__ == "__main__":
    main()
