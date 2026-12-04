"""Frozen held-out tests and functional checks for the TinyStories models."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scratch_lm import DATA, load_gpt, corpus

RESULT = Path("results/overnight/scratch")
CONTEXTS = (128, 512, 1024, 2048, 4096, 8192, 10240)
STRIDE, N = 128, 48
COLORS = (" red", " blue", " green", " yellow")


def write_csv(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gpu(ids):
    return torch.as_tensor(np.asarray(ids, dtype=np.int64), device="cuda").unsqueeze(0)


def predict(model, x, last=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, last).float()


def paired_ci(differences):
    diffs = np.asarray(differences)
    draws = np.random.default_rng(991).choice(diffs, (2000, len(diffs))).mean(axis=1)
    return dict(
        mean=float(diffs.mean()),
        lo=float(np.quantile(draws, 0.025)),
        hi=float(np.quantile(draws, 0.975)),
    )


def language(model, test):
    # 48 nonoverlapping 10k inputs at deterministic offsets. Score the same 128 target positions.
    ends = np.linspace(10240, len(test) - 1, num=N, dtype=int)
    if np.min(np.diff(ends)) <= 10240:
        raise ValueError("need nonoverlapping test windows")
    rows = []
    summary = []
    for label in [str(c) for c in CONTEXTS] + ["10240_replace"]:
        replace = label.endswith("_replace")
        length = 10240 if replace else int(label)
        for i, end in enumerate(ends):
            original = np.array(test[end - length : end])
            if replace:
                donor = ends[(i + len(ends) // 2) % len(ends)]
                original[:-1024] = test[donor - length : donor - 1024]
            target = gpu(test[end - STRIDE + 1 : end + 1])[0]
            pred = predict(model, gpu(original), STRIDE)[0]
            nll = F.cross_entropy(pred, target).item()
            correct = (pred.argmax(-1) == target).sum().item()
            rows.append(
                dict(context=label, window=i, end=int(end), nll=nll, correct=correct)
            )
        selected = rows[-len(ends) :]
        nll = statistics.mean(row["nll"] for row in selected)
        summary.append(
            dict(
                context=label,
                pred_tokens=N * STRIDE,
                nll=nll,
                ppl=math.exp(nll),
                accuracy=sum(row["correct"] for row in selected) / (N * STRIDE),
            )
        )

    def values(label):
        return np.array([row["nll"] for row in rows if row["context"] == label])

    delta = {
        "10240_minus_1024_nll": paired_ci(values("10240") - values("1024")),
        "replaced_minus_original_nll": paired_ci(
            values("10240_replace") - values("10240")
        ),
    }
    return rows, summary, delta


def passkey(model, tok, test):
    # Balanced color, distance and filler. Read next-token scores over the four stated candidates.
    options = [tok.encode(c).ids for c in COLORS]
    assert all(len(ids) == 1 for ids in options)
    option_ids = [ids[0] for ids in options]
    records = []
    for length in (1024, 2048, 10240):
        for near in (False, True):
            for i in range(32):
                target = i % len(COLORS)
                name = ("Emma", "Tom", "Lucy", "Sam")[i // 4 % 4]
                statement = tok.encode(
                    f" {name}'s favorite color was{COLORS[target]}. "
                ).ids
                question = tok.encode(f" {name}'s favorite color was").ids
                n = length - len(statement) - len(question)
                rng = np.random.default_rng([673, length, i // 4])
                begin = rng.integers(0, len(test) - n)
                filler = test[begin : begin + n].tolist()
                seq = filler + statement if near else statement + filler
                scores = predict(model, gpu(seq + question), 1)[0, 0, option_ids]
                pred = int(scores.argmax())
                records.append(
                    dict(
                        length=length,
                        placement="near" if near else "far",
                        item=i,
                        target=target,
                        prediction=pred,
                        correct=int(pred == target),
                        probability=scores.softmax(0)[target].item(),
                    )
                )
    scores = []
    for length in (1024, 2048, 10240):
        for placement in ("near", "far"):
            group = [
                r
                for r in records
                if r["length"] == length and r["placement"] == placement
            ]
            scores.append(
                dict(
                    length=length,
                    placement=placement,
                    n=len(group),
                    correct=sum(row["correct"] for row in group),
                    mean_probability=statistics.mean(r["probability"] for r in group),
                )
            )
    return records, scores


def continuation_score(model, prefix, ending):
    seq = prefix + ending[:-1]
    pad = (-len(seq)) % 64
    pred = predict(model, gpu(seq + [0] * pad))[0, len(prefix) - 1 : len(seq)]
    return -F.cross_entropy(pred, gpu(ending)[0], reduction="sum").item()


def endings(model, tok):
    docs = [
        tok.encode(doc).ids
        for doc in json.loads((DATA / "test_examples.json").read_text())
    ]
    docs = [ids for ids in docs if len(ids) >= 96][:128]
    rows = []
    for i in range(0, len(docs) - 1, 2):
        a, b = docs[i], docs[i + 1]
        a_pre, a_end = a[:-32], a[-32:]
        b_pre, b_end = b[:-32], b[-32:]
        joint = continuation_score(model, a_pre, a_end) + continuation_score(
            model, b_pre, b_end
        )
        swapped = continuation_score(model, a_pre, b_end) + continuation_score(
            model, b_pre, a_end
        )
        rows.append(
            dict(
                pair=i // 2,
                logp_correct=joint,
                logp_swapped=swapped,
                correct=int(joint > swapped),
            )
        )
    return rows


def sample(model, tok):
    gen = torch.Generator(device="cuda").manual_seed(385)
    samples = []
    for prompt in (
        "Once upon a time, there was a little girl named Lily.",
        "Tom found a box in the garden.",
    ):
        seq = tok.encode(prompt).ids
        for _ in range(96):
            pad = (-len(seq)) % 64
            logits = predict(model, gpu(seq + [0] * pad))[0, len(seq) - 1]
            values, idx = (logits / 0.8).topk(40)
            token = idx[torch.multinomial(values.softmax(0), 1, generator=gen)].item()
            if token == 0:
                break
            seq.append(token)
        samples.append(dict(prompt=prompt, text=tok.decode(seq)))
    return samples


def performance(model, test):
    rows = []
    for length in CONTEXTS:
        x = gpu(test[:length])
        for _ in range(3):
            predict(model, x, 1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(12):
            predict(model, x, 1)
        torch.cuda.synchronize()
        sec = (time.perf_counter() - start) / 12
        rows.append(
            dict(
                context=length,
                batch=1,
                ms=sec * 1000,
                tokens_per_second=length / sec,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    model = load_gpt(state, "cuda")
    del state["model"]
    test = corpus("test")
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    folder = RESULT / args.checkpoint.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    records, scores, delta = language(model, test)
    write_csv(folder / "lm_windows.csv", records)
    key_trials, key_scores = passkey(model, tok, test)
    write_csv(folder / "passkey.csv", key_trials)
    pairs = endings(model, tok)
    write_csv(folder / "endings.csv", pairs)
    bench = performance(model, test)
    output = dict(
        checkpoint=str(args.checkpoint),
        sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        checkpoint_info=state,
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        language=scores,
        paired_window_bootstrap=delta,
        passkey=key_scores,
        prefill=bench,
        ending_matching=dict(correct=sum(r["correct"] for r in pairs), n=len(pairs)),
        samples=sample(model, tok),
    )
    (folder / "test.json").write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k != "samples"}))


if __name__ == "__main__":
    main()
