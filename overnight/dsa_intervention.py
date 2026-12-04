"""Intervene on all DSA routes of a fixed checkpoint on paired validation documents."""

import argparse
import csv
import hashlib
import itertools
import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from dsa_routing_probe import cases
from scratch_lm import load_gpt
from scratch_scaling_eval import RESULT, ROOTS, ci

from overnight import dsa_attention

POLICIES = ("native", "oracle8+8", "recent16")


def recent_indices(pos, count):
    idx = pos[:, None] - torch.arange(count, device=pos.device)
    return idx.clamp_min(-1)


def oracle_indices(q, k, chunk=128):
    """Maximize mean main-head probability subject to eight mandatory recent keys."""
    b, _, t, dim = q.shape
    pos = torch.arange(t, device=q.device)
    selections = []
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        rows = pos[start:end]
        # Crop keys at the tile end; later positions are causally impossible.
        logits = q[:, :, start:end] @ k[:, :, :end].transpose(-1, -2)
        lag = rows[:, None] - pos[None, :end]
        target = (logits.float() * dim**-0.5).masked_fill(lag < 0, -torch.inf)
        target = target.softmax(-1).mean(1).masked_fill(lag < 8, -torch.inf)
        score, best = target.topk(min(8, end), dim=-1)
        best = best.masked_fill(~score.isfinite(), -1)
        if best.shape[-1] < 8:
            best = F.pad(best, (0, 8 - best.shape[-1]), value=-1)
        recent = recent_indices(rows, 8).expand(b, -1, -1)
        selections.append(torch.cat((recent, best), dim=-1))
    return torch.cat(selections, dim=1).int()


def alternative(policy, indexer, u, q, k, v, cos, sin, phase, offset):
    if phase is not None:
        raise ValueError("route intervention is an inference-only diagnostic")
    if policy == "oracle8+8":
        selected = oracle_indices(q, k)
    else:
        pos = torch.arange(q.shape[2], device=q.device)
        selected = recent_indices(pos, 16).expand(q.shape[0], -1, -1).int()
    return dsa_attention.sparse(q, k, v, selected), u.new_zeros((), dtype=torch.float32)


def exact_signflip(diffs):
    weights = np.array(list(itertools.product([-1, 1], repeat=len(diffs))))
    return float(
        (np.abs((weights * diffs).mean(1)) >= abs(diffs.mean()) - 1e-12).mean()
    )


def panel_cases(replication):
    pilot = cases()
    if not replication:
        return pilot
    held_back = []
    for i, (domain, path) in enumerate(ROOTS.items()):
        offsets = np.load(path / "val.offsets.npy")
        exclude = {doc for name, doc, _ in pilot if name == domain}
        eligible = np.flatnonzero(np.diff(offsets) >= 10241)
        rng = np.random.default_rng([82219, i])
        for doc in eligible.tolist():
            if doc not in exclude:
                end = int(rng.integers(offsets[doc] + 10240, offsets[doc + 1]))
                held_back.append((domain, doc, end))
    return held_back


@torch.inference_mode()
def run(checkpoint, replication=False):
    model = load_gpt(checkpoint, "cuda")
    if model.mode != "dsa":
        raise ValueError("expected a DSA checkpoint")
    store = RESULT / checkpoint.parent.name
    store.mkdir(exist_ok=True, parents=True)
    label = "intervention-replication" if replication else "intervention"
    row_path = store / f"{label}-windows.csv"
    corpus = {
        name: np.memmap(root / "val.bin", dtype="<u2", mode="r")
        for name, root in ROOTS.items()
    }
    plan = panel_cases(replication)
    rows = []
    start = time.monotonic()
    for domain, doc, end in plan:
        arr = corpus[domain]
        targets = np.array(arr[end - 127 : end + 1], dtype=np.int64)
        target_hash = hashlib.sha256(targets.astype("<u2").tobytes()).hexdigest()
        labels = torch.from_numpy(targets).cuda()
        for length in (1024, 10240):
            x = torch.from_numpy(
                np.array(arr[end - length : end], dtype=np.int64)
            ).cuda()[None]
            for policy in POLICIES:
                changes = (
                    nullcontext()
                    if policy == "native"
                    else patch.object(
                        dsa_attention, "attention", partial(alternative, policy)
                    )
                )
                with changes, torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, last=128)[0].float()
                rows.append(
                    {
                        "domain": domain,
                        "doc": doc,
                        "end": end,
                        "context": length,
                        "policy": policy,
                        "target_sha256": target_hash,
                        "targets": len(labels),
                        "nll": F.cross_entropy(logits, labels).item(),
                        "correct": int((logits.argmax(-1) == labels).sum()),
                    }
                )
        print(
            json.dumps(
                {"doc": doc, "domain": domain, "seconds": time.monotonic() - start}
            ),
            flush=True,
        )
    with row_path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for domain in ROOTS:
        for length in (1024, 10240):
            subset = [
                r for r in rows if r["context"] == length and r["domain"] == domain
            ]
            native = {r["doc"]: r for r in subset if r["policy"] == "native"}
            for policy in POLICIES:
                data = [r for r in subset if r["policy"] == policy]
                if any(
                    r["target_sha256"] != native[r["doc"]]["target_sha256"]
                    for r in data
                ):
                    raise ValueError("target mismatch")
                diffs = np.array([r["nll"] - native[r["doc"]]["nll"] for r in data])
                groups = [r["doc"] for r in data]
                summary.append(
                    {
                        "domain": domain,
                        "context": length,
                        "policy": policy,
                        "documents": len(data),
                        "targets": sum(r["targets"] for r in data),
                        "nll": float(np.mean([r["nll"] for r in data])),
                        "delta_nll": ci(diffs, groups),
                        "p_exact_signflip": exact_signflip(diffs),
                    }
                )
    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    out = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha,
        "parameters": sum(p.numel() for p in model.parameters()),
        "cases": plan,
        "panel": "independent" if replication else "pilot",
        "thresholds": {
            "min_document_tokens": 10241,
            "target_tokens": 128,
            "mandatory_recent": 8,
            "extra_keys": 8,
            "oracle_chunk": 128,
        },
        "split": "validation",
        "summary": summary,
        "seconds": time.monotonic() - start,
    }
    out_path = store / f"{label}.json"
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    run(args.checkpoint, args.replication)
