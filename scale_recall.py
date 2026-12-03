"""Train or reload one model, then evaluate on materialized MQAR shards."""
import argparse
import csv
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from recall_data import DATA, LOADS, sha
from recall_model import RecallModel, SIZES
from recall_run import train_checkpoint


def load(shard):
    with np.load(DATA / shard["file"]) as f:
        return [torch.from_numpy(f[field].astype("int64")) for field in ("tokens", "positions", "targets")]


@torch.inference_mode()
def measure(model, shard, batch_size):
    model.eval()
    tensors = load(shard)
    matches = []
    for i in range(0, shard["examples"], batch_size):
        x, pos, y = [t[i:i+batch_size].cuda() for t in tensors]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            correct = model(x, pos)[0].argmax(-1) == y
        matches.append(correct.cpu())
    matches = torch.cat(matches)
    return dict(split=shard["split"], length=shard["length"], keys=shard["keys"],
                examples=matches.size(0), queries=matches.numel(), correct=matches.sum().item(),
                exact_sequences=matches.all(1).sum().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["linear", "decay", "sharp", "dsa", "window", "hybrid"])
    parser.add_argument("size", choices=SIZES)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    args.steps, args.batch = 1200, 16
    width, heads, depth = SIZES[args.size]
    torch.manual_seed(args.seed)
    model = RecallModel(args.model, width, heads, depth).cuda()
    manifest = json.loads((DATA / "manifest.json").read_text())
    for shard in manifest["shards"]:
        if sha(DATA / shard["file"]) != shard["sha256"]:
            raise ValueError(f"Checksum mismatch: {shard['file']}")
    folder = Path("runs/scale-v1") / f"{args.model}-{args.size}-s{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, folder, model, manifest, width, heads, depth)


def run(args, folder, model, manifest, width, heads, depth):
    checkpoint = folder / "final.pt"
    previous = Path("runs") / f"{args.model}-s73-1200x16" / "final.pt"
    if args.size == "base" and args.seed == 73 and previous.exists() and not checkpoint.exists():
        checkpoint = previous
    if checkpoint.exists():
        info = json.loads((checkpoint.parent / "meta.json").read_text())
        if "dataset" in info and info["dataset"] != sha(DATA / "manifest.json"):
            raise ValueError("Checkpoint belongs to another dataset")
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        train = {s["keys"]:load(s) for s in manifest["shards"] if s["split"] == "train"}
        def next_batch(i, keys):
            start = (i // len(LOADS)) * args.batch
            return [t[start:start+args.batch].cuda() for t in train[keys]]
        train_checkpoint(model, args, folder, next_batch, dict(width=width, heads=heads, depth=depth,
                         dataset=sha(DATA / "manifest.json")))
    rows = [dict(model=args.model, size=args.size, seed=args.seed,
                 parameters=sum(p.numel() for p in model.parameters()), **measure(model, s, args.batch))
            for s in manifest["shards"] if s["split"] != "train"]
    with (folder / "scores.tmp").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "scores.tmp").replace(folder / "scores.csv")


if __name__ == "__main__":
    main()
