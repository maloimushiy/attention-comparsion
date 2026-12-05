"""Train one MQAR model (full, DSA or QSA) by the results/scale Base protocol and evaluate it.

    python run.py qsa --block 4 --k 4 --seed 73
    python run.py dsa --seed 73
    python run.py full --seed 73

Training repeats recall_run.train_checkpoint (same optimizer, schedule, autocast, 96 dense steps,
aux weight 0.1) and scale_recall's data order; it additionally logs the indexer loss.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from qsa import ROOT, SparseRecallModel, readable

ARCHIVE = ROOT / "datasets/mqar-v1.zip"
MANIFEST = ROOT / "results/scale/dataset.json"
LOADS = (8, 32, 128)
WARM = 96
BINS = ((1, 15), (17, 63), (65, 127), (129, 255), (257, 511), (513, 767))


def load_shards():
    """All MQAR v1 shards from the archive, each checked against the published SHA-256."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    shards = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for row in manifest["shards"]:
            raw = z.read(f"data/mqar-v1/{row['file']}")
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch: {row['file']}")
            with np.load(io.BytesIO(raw)) as a:
                arrays = [torch.from_numpy(a[f].astype(np.int64)) for f in ("tokens", "positions", "targets")]
            shards[row["split"], row["length"], row["keys"]] = arrays
    return shards, hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def name(args):
    return f"qsa-r{args.block}" if args.model == "qsa" else args.model


def train(model, args, shards, folder):
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01, fused=True)
    train_sets = {k: shards["train", 512, k] for k in LOADS}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with (folder / "train.csv").open("w", buffering=1, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "keys", "ce", "aux", "accuracy", "seconds"])
        for i in range(args.steps):
            keys = LOADS[i % len(LOADS)]
            first = (i // len(LOADS)) * args.batch
            x, pos, target = (t[first:first + args.batch].cuda() for t in train_sets[keys])
            lr = 0.0015 * min((i + 1) / 50, 1) * (0.25 + 0.75 * (1 + math.cos(math.pi * i / args.steps)) / 2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(x, pos, warm=i < WARM)
                ce = F.cross_entropy(logits.flatten(0, 1), target.flatten())
                loss = ce + 0.1 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if i < 3 or i % 30 < 3 or i + 1 == args.steps or i + 1 == WARM:
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                writer.writerow([i + 1, keys, ce.item(), aux.item(),
                                 (logits.argmax(-1) == target).float().mean().item(),
                                 round(time.perf_counter() - start, 3)])
    torch.cuda.synchronize()
    return dict(train_seconds=time.perf_counter() - start,
                train_peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20)


@torch.inference_mode()
def evaluate(model, shards, batch):
    """Per-shard scores, per-distance scores and indexer recall on every non-training shard."""
    model.eval()
    scores, by_distance = [], []
    for (split, length, keys), arrays in shards.items():
        if split == "train":
            continue
        sparse, dense, hits, lags = [], [], [], []
        for s in range(0, arrays[0].size(0), batch):
            x, pos, y = (t[s:s + batch].cuda() for t in arrays)
            slot = (x[:, :2 * keys:2][:, None] == x.gather(1, pos)[..., None]).long().argmax(-1)
            value_pos = 2 * slot + 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sparse.append((model(x, pos)[0].argmax(-1) == y).cpu())
                dense.append((model(x, pos, warm=True)[0].argmax(-1) == y).cpu())
                hits.append(readable(model, x, pos, value_pos).cpu())
            lags.append((pos - value_pos).cpu())
        sparse, dense, hits, lags = torch.cat(sparse), torch.cat(dense), torch.cat(hits, 1), torch.cat(lags)
        row = dict(split=split, length=length, keys=keys, examples=sparse.size(0), queries=sparse.numel(),
                   correct=int(sparse.sum()), exact_sequences=int(sparse.all(1).sum()),
                   dense_correct=int(dense.sum()), dense_exact_sequences=int(dense.all(1).sum()))
        for layer, h in enumerate(hits):
            row[f"recall_layer{layer + 1}"] = int(h.sum())
            row[f"correct_when_missed_layer{layer + 1}"] = int((sparse & ~h).sum())
        row["recall_any"] = int(hits.any(0).sum())
        scores.append(row)
        for lo, hi in BINS:
            sel = (lags >= lo) & (lags <= hi)
            if sel.any():
                by_distance.append(dict(split=split, length=length, keys=keys, lag_min=lo, lag_max=hi,
                                        queries=int(sel.sum()), correct=int(sparse[sel].sum()),
                                        recall_layer1=int(hits[0][sel].sum()),
                                        recall_layer2=int(hits[-1][sel].sum())))
    return scores, by_distance


def write_rows(path, rows, extra):
    rows = [{**extra, **r} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["full", "dsa", "qsa"])
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--index-dim", type=int, default=16)
    parser.add_argument("--kl", choices=["selected", "full"], default="selected")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--evaluate", action="store_true", help="reload final.pt instead of training")
    args = parser.parse_args()
    label = name(args)
    if args.model == "qsa":
        label += ("" if args.index_dim == 16 else f"-d{args.index_dim}") + ("" if args.kl == "selected" else "-klfull")
    folder = ROOT / "runs/qsa" / f"{label}-s{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    shards, dataset = load_shards()
    torch.manual_seed(args.seed)
    model = SparseRecallModel(args.model, block=args.block, k=args.k, kl=args.kl, index_dim=args.index_dim).cuda()
    checkpoint = folder / "final.pt"
    meta = dict(model=label, kind=args.model, block=args.block if args.model == "qsa" else None,
                k=args.k if args.model == "qsa" else (16 if args.model == "dsa" else None), kl=args.kl,
                index_dim=args.index_dim if args.model == "qsa" else (16 if args.model == "dsa" else None),
                seed=args.seed, steps=args.steps, batch=args.batch, warm=WARM, dataset=dataset,
                parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda)
    if args.evaluate:
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        meta = {**json.loads((folder / "meta.json").read_text(encoding="utf-8")), **meta}
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        meta.update(train(model, args, shards, folder))
        torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        meta["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    scores, by_distance = evaluate(model, shards, args.batch)
    extra = dict(model=label, seed=args.seed)
    write_rows(folder / "scores.csv", scores, extra)
    write_rows(folder / "by-distance.csv", by_distance, extra)
    for r in scores:
        if r["split"] != "val":
            print(f"{label} s{args.seed} {r['split']} {r['length']}/{r['keys']}: "
                  f"{100 * r['correct'] / r['queries']:.3f}% (dense {100 * r['dense_correct'] / r['queries']:.3f}%, "
                  f"recall L1 {100 * r['recall_layer1'] / r['queries']:.1f}% L2 {100 * r['recall_layer2'] / r['queries']:.1f}%)")


if __name__ == "__main__":
    main()
