"""Matched FineWeb-Edu / PG-19 scaling on a single 16 GB GPU; run from repo root."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scratch_lm import GPT, TEAM_MODES, TOKENS_PER_STEP, VOCAB, save

RUN = Path("runs/overnight-scaling")
MILESTONES = (100, 200, 400, 800, 1600, 3200, 6400, 12800)
TOKENIZER = Path("results/overnight/scratch/tokenizer.json")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


class Source:
    def __init__(self, root, split, bound):
        self.ids = np.memmap(root / (split + ".bin"), dtype="<u2", mode="r")
        self.offsets = np.load(root / (split + ".offsets.npy"))
        if (
            self.offsets.ndim != 1
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.ids)
            or np.any(np.diff(self.offsets) < 0)
        ):
            raise ValueError(f"{root}/{split}: invalid document offsets")
        self.bound = bound
        self.counts = {}

    def starts(self, length, n, rng):
        if not self.bound:
            return rng.integers(0, len(self.ids) - length, size=n)
        if length not in self.counts:
            self.counts[length] = np.cumsum(
                np.maximum(np.diff(self.offsets) - length, 0)
            )
        c = self.counts[length]
        absolute = rng.integers(0, c[-1], size=n)
        doc = np.searchsorted(c, absolute, side="right")
        before = np.where(doc > 0, c[np.maximum(0, doc - 1)], 0)
        return self.offsets[doc] + absolute - before

    def windows(self, length, n, rng):
        starts = self.starts(length, n, rng)
        ids = np.stack([self.ids[s : s + length + 1] for s in starts])
        return torch.from_numpy(ids.astype(np.int64)), starts


def recipe(step):
    if step % 32 == 0:
        return "pg19", 10240
    return ("pg19" if step % 5 == 0 else "fineweb"), (2048 if step % 4 == 0 else 1024)


def update(model, optimizer, seqs, microbatch):
    batch, span = seqs.shape
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    for section in seqs.split(microbatch):
        ids = section.cuda()
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
            loss = F.cross_entropy(pred.float().flatten(0, 1), y.reshape(-1))
        weight = len(section) / batch
        (loss * weight).backward()
        total += loss.detach() * weight
        del pred, loss, x, y, ids
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return total.item(), norm.item()


@torch.inference_mode()
def evaluate(model, sources, data_seed):
    model.eval()
    out = {}
    for i, domain in enumerate(("fineweb", "pg19")):
        source = sources[(domain, "val")]
        batch, starts = source.windows(
            1024, 16, np.random.default_rng([data_seed, 3101, i])
        )
        total = correct = 0
        for seq in batch.split(1):
            ids = seq.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids[:, :-1]).float()[0]
            target = ids[0, 1:]
            total += F.cross_entropy(logits, target, reduction="sum").item()
            correct += (logits.argmax(-1) == target).sum().item()
        n = 16 * 1024
        out[domain] = dict(
            nll=total / n,
            ppl=math.exp(total / n),
            accuracy=correct / n,
            tokens=n,
            context=1024,
            starts=starts.tolist(),
        )
    model.train()
    return out


def smoke(model, optimizer, args, folder):
    rows = []
    for i, length in enumerate((1024, 1024, 2048, 10240)):
        seq = torch.randint(
            VOCAB,
            (TOKENS_PER_STEP // length, length + 1),
            generator=torch.Generator().manual_seed(411 + i),
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        loss, norm = update(model, optimizer, seq, args.microbatch)
        torch.cuda.synchronize()
        sec = time.monotonic() - start
        row = dict(
            context=length,
            seconds=sec,
            tokens_per_second=TOKENS_PER_STEP / sec,
            loss=loss,
            norm=norm,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(
        folder / "smoke.json",
        dict(
            args=vars(args),
            params=sum(p.numel() for p in model.parameters()),
            rows=rows,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        ),
    )


def publish(folder, payload, row, final_step):
    """Complete any missing derivatives of the atomically saved recovery checkpoint."""
    step = payload["step"]
    stem = f"step-{step:06d}"
    snapshot = folder / (stem + ".pt")
    metrics = folder / "metrics" / (stem + ".json")
    if (step in MILESTONES or step == final_step) and not snapshot.exists():
        save(snapshot, payload)
    if not metrics.exists():
        write_json(metrics, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("full", "hybrid", *TEAM_MODES))
    parser.add_argument("--scale", choices=("base", "300m"), required=True)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--data-seed", type=int, default=19073)
    parser.add_argument("--steps", type=int, default=6400)
    parser.add_argument("--stop-at", type=int, help="Save at this update and exit, preserving the original training recipe.")
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--checkpoint-from-length", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fineweb", default="runs/scaling-data/fineweb")
    parser.add_argument("--pg19", default="runs/overnight-scratch/pg19")
    parser.add_argument("--tag", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stop_at = vars(args).pop("stop_at")
    if stop_at is None:
        stop_at = args.steps
    if not 1 <= stop_at <= args.steps:
        raise ValueError("stop-at must fall within the training schedule")
    if args.microbatch < 1 or args.steps < 1 or args.lr <= 0:
        raise ValueError("invalid batch, steps or learning rate")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dirname = f"{args.mode}-{args.scale}-s{args.seed}{args.tag}"
    if args.smoke:
        dirname += f"-smoke-mb{args.microbatch}-gc{args.checkpoint_from_length}"
    folder = RUN / dirname
    folder.mkdir(parents=True, exist_ok=True)
    # Hold a single-writer lease on this run until process exit.
    lock = (folder / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    model = GPT(args.mode, args.scale).cuda()
    model.checkpoint_from_length = args.checkpoint_from_length
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim >= 2],
                "weight_decay": 0.1,
            },
            {
                "params": [p for p in model.parameters() if p.ndim < 2],
                "weight_decay": 0.0,
            },
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    print(
        json.dumps(
            dict(params=params, args=vars(args), gpu=torch.cuda.get_device_name())
        ),
        flush=True,
    )
    if args.smoke:
        smoke(model, optimizer, args, folder)
        return
    roots = {"fineweb": Path(args.fineweb), "pg19": Path(args.pg19)}
    sources = {
        (k, s): Source(root, s, k == "pg19")
        for k, root in roots.items()
        for s in ("train", "val")
    }
    manifest_hash = {
        k: hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        for k, root in roots.items()
    }
    config = {
        **vars(args),
        "sources": manifest_hash,
        "tokenizer_sha256": hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        "params": params,
        "tokens_per_step": TOKENS_PER_STEP,
    }
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError(
            "resume configuration or data manifest differs from the original run"
        )
    write_json(config_file, config)
    last = folder / "last.pt"
    step0 = 0
    elapsed = 0.0
    metrics = folder / "metrics"
    metrics.mkdir(exist_ok=True)
    if last.exists():
        saved = torch.load(last, map_location="cpu", mmap=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step0, elapsed = saved["step"], saved["seconds"]
        row = saved.pop("metric_row", None)
        del saved["optimizer"]
        if row is None:
            # Early checkpoints in this series predate the embedded recovery metrics.
            row = dict(
                step=step0,
                tokens=saved["predictions"],
                mode=saved["mode"],
                scale=saved["scale"],
                params=saved["params"],
                seconds=elapsed,
                validation=saved["validation"],
            )
        publish(folder, saved, row, stop_at)
        del saved
    if step0 == 0:
        write_json(
            metrics / "step-000000.json",
            dict(step=0, tokens=0, validation=evaluate(model, sources, args.data_seed)),
        )
    start = time.monotonic()
    for step in range(step0 + 1, stop_at + 1):
        domain, length = recipe(step)
        seq, starts = sources[domain, "train"].windows(
            length,
            TOKENS_PER_STEP // length,
            np.random.default_rng([args.data_seed, step]),
        )
        # Constant-rate plateau after a warmup makes all intermediate budgets comparable.
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1, step / 80)
        loss, norm = update(model, optimizer, seq, args.microbatch)
        if step == 1 or step % 32 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        length=length,
                        source=domain,
                        nll=loss,
                        seconds=elapsed + time.monotonic() - start,
                    )
                ),
                flush=True,
            )
        milestone = step in MILESTONES or step == stop_at
        if not milestone and step % 400 != 0:
            continue
        scores = evaluate(model, sources, args.data_seed)
        sec = elapsed + time.monotonic() - start
        row = dict(
            step=step,
            tokens=step * TOKENS_PER_STEP,
            mode=args.mode,
            scale=args.scale,
            params=params,
            seconds=sec,
            validation=scores,
            last_train_nll=loss,
            grad_norm=norm,
        )
        payload = dict(
            model=model.state_dict(),
            mode=args.mode,
            scale=args.scale,
            seed=args.seed,
            step=step,
            params=params,
            seconds=sec,
            predictions=step * TOKENS_PER_STEP,
            validation=scores,
        )
        # Write the optimizer and weights together before exposing derived files.
        # A retry can reconstruct a missing snapshot or JSON from this single state.
        save(last, {**payload, "optimizer": optimizer.state_dict(), "metric_row": row})
        publish(folder, payload, row, stop_at)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
