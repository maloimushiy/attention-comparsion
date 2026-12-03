"""Disable the trained DSA selector at test time; keep weights, examples and labels fixed."""
import csv
from pathlib import Path

import torch

from recall_run import EVAL_SEED, LOADS, batch, stream
from recall_model import RecallModel


@torch.inference_mode()
def main():
    rows = []
    for seed in (73, 101, 137):
        model = RecallModel("dsa").cuda().eval()
        path = Path("runs") / f"dsa-s{seed}-1200x16" / "final.pt"
        model.load_state_dict(torch.load(path, weights_only=True))
        for keys in LOADS:
            task = stream(keys, EVAL_SEED + keys)
            total = torch.zeros(3, device="cuda", dtype=torch.long)
            for _ in range(512 // 16):
                x, pos, target = batch(task, 16)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sparse = model(x, pos)[0].argmax(-1)
                    dense = model(x, pos, warm=True)[0].argmax(-1)
                total += torch.stack([(sparse == target).sum(), (dense == target).sum(),
                                      (sparse == dense).sum()])
            rows.append([seed, keys, keys * 512, *total.tolist()])
    out = Path("results/recall")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "dsa-selector.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "keys", "queries", "top16_correct", "dense_correct", "same_prediction"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
