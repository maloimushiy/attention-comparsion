"""Long-context NLL of one 27M decoder (dense, DSA or QSA) on the 16 manifest PG-19 test books.

    python experiments/qsa/lm_eval.py dense runs/overnight-scaling/full-base-s723-qsa-control/step-006400.pt
    python experiments/qsa/lm_eval.py qsa   runs/overnight-scaling/qsa-base-s723-r4k4d16/step-006400.pt
Appends one row per position bin to results/qsa/lm-long.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import lm  # sets up paths and the fcntl stub
from scratch_lm import load_gpt

ROOT = lm.ROOT
OUT = ROOT / "results/qsa/lm-long.csv"
BINS = ((1, 1023), (1024, 4095), (4096, 10239))
TOKENS = 10240


@torch.no_grad()
def main():
    kind, path = sys.argv[1], Path(sys.argv[2])
    torch.cuda.set_per_process_memory_fraction(0.6)
    model = lm.load_qsa(path) if kind == "qsa" else load_gpt(path, "cuda").eval()
    manifest = json.loads((ROOT / "results/overnight/scratch/pg19_manifest.json").read_text())["splits"]["test"]
    ids = np.memmap(ROOT / "runs/overnight-scratch/pg19/test.bin", dtype="<u2", mode="r")
    offsets = np.load(ROOT / "runs/overnight-scratch/pg19/test.offsets.npy")
    sums = {b: [0.0, 0] for b in BINS}
    for start in offsets[:-1][:len(manifest["books"])]:
        x = torch.as_tensor(np.asarray(ids[start:start + TOKENS + 1], dtype=np.int64), device="cuda")[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1]).float()[0]
        nll = F.cross_entropy(logits, x[0, 1:], reduction="none").double().cpu().numpy()
        for lo, hi in BINS:
            sums[lo, hi][0] += nll[lo - 1:hi].sum()      # nll[i] predicts token i + 1
            sums[lo, hi][1] += hi - lo + 1
    new = not OUT.exists()
    with OUT.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["model", "checkpoint", "books", "positions_from", "positions_to", "tokens", "nll"])
        for (lo, hi), (total, n) in sums.items():
            w.writerow([kind, path.as_posix(), len(manifest["books"]), lo, hi, n, total / n])
            print(kind, lo, hi, round(total / n, 4))


if __name__ == "__main__":
    main()
