"""Reproducible mixed-load training and paired MQAR evaluation on CUDA."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from recall_model import LENGTH, VOCAB, RecallModel
from upstream.tasks.kv_retrieval import KVRetrievalTask

LOADS = (8, 32, 128)
EVAL_SEED = 642017


def stream(keys, seed):
    task = KVRetrievalTask(vocab_size=VOCAB, input_seq_len=LENGTH, num_kv_pairs=keys, seed=seed)
    task.generate_val(0)  # Test streams have their own fixed RNG seeds.
    return task


def batch(task, n):
    items = task.sample_train(n)
    x = np.stack([i.prompt for i in items])
    label = np.stack([i.labels for i in items])
    pos = np.nonzero(label >= 0)[1].reshape(n, -1)
    target = np.take_along_axis(label, pos, axis=1)
    return [torch.as_tensor(a, device="cuda") for a in (x, pos, target)]


@torch.no_grad()
def evaluate(model, args, folder):
    model.eval()
    rows = []
    for keys in LOADS:
        task = stream(keys, EVAL_SEED + keys)
        for start in range(0, args.eval_size, args.batch):
            x, pos, target = batch(task, min(args.batch, args.eval_size - start))
            stored = x[:, :2 * keys:2]
            query = x.gather(1, pos)
            index = (stored[:, None] == query[:, :, None]).long().argmax(-1)
            lag = pos - (2 * index + 1)
            changed = x.clone()
            changed[:, 1:2 * keys:2] = x[:, 1:2 * keys:2].flip([1])
            new_target = changed[:, 1:2 * keys:2].gather(1, index)
            assert torch.equal(target, x[:, 1:2 * keys:2].gather(1, index))
            assert (target != new_target).all()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, pos)[0].argmax(-1)
                swapped = model(changed, pos)[0].argmax(-1)
            # One row per sequence and distance bin preserves the unit for paired resampling.
            correct, cf = pred == target, swapped == new_target
            data = torch.stack([lag, correct, cf, correct & cf, swapped == target], dim=-1).cpu().numpy()
            for j, example in enumerate(data):
                for lo, hi in ((0, 63), (64, 127), (128, 255), (256, 511)):
                    subset = example[(example[:, 0] >= lo) & (example[:, 0] <= hi)]
                    if len(subset):
                        rows.append([keys, start+j, lo, hi, len(subset), *subset[:, 1:].sum(0)])
    with (folder / "test.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["keys", "example", "lag_min", "lag_max", "queries", "correct",
                         "swap_correct", "both_correct", "swap_old_answer"])
        writer.writerows(rows)


def train_checkpoint(model, args, folder, next_batch, extra_meta):
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01, fused=True)
    meta = {**vars(args), **extra_meta, "test_seed": EVAL_SEED, "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "parameters": sum(p.numel() for p in model.parameters())}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (folder / "train.csv").open("w", buffering=1) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "keys", "ce", "accuracy", "seconds"])
        for i in range(args.steps):
            keys = LOADS[i % len(LOADS)]
            x, pos, target = next_batch(i, keys)
            lr = 0.0015 * min((i+1)/50, 1) * (0.25 + 0.75*(1+math.cos(math.pi*i/args.steps))/2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(x, pos, warm=i < 96)
                ce = F.cross_entropy(logits.flatten(0, 1), target.flatten())
                loss = ce + 0.1 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if i < 3 or i % 30 < 3 or i+1 == args.steps:
                if not torch.isfinite(ce):
                    raise RuntimeError("nonfinite cross entropy")
                writer.writerow([i+1, keys, ce.item(), (logits.argmax(-1)==target).float().mean().item(),
                                 round(time.perf_counter()-start, 3)])
    torch.cuda.synchronize()
    meta["train_seconds"] = time.perf_counter()-start
    meta["train_peak_alloc_mib"] = torch.cuda.max_memory_allocated()/2**20
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    checkpoint = folder / "final.pt"
    torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
    checkpoint.with_suffix(".tmp").replace(checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["linear", "decay", "dsa", "sharp"])
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-size", type=int, default=512)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    folder = Path("runs") / f"{args.model}-s{args.seed}-{args.steps}x{args.batch}"
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    model = RecallModel(args.model).cuda()
    checkpoint = folder / "final.pt"
    if args.evaluate:
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        tasks = {k: stream(k, 100000 + args.seed + k) for k in LOADS}
        train_checkpoint(model, args, folder, lambda i, k: batch(tasks[k], args.batch), {})
    evaluate(model, args, folder)


if __name__ == "__main__":
    main()
