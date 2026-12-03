"""Measure the trained sequence forward pass, including the readout at query positions."""
import csv
from pathlib import Path

import numpy as np
import torch

from recall_run import EVAL_SEED, batch, stream
from recall_model import RecallModel


@torch.inference_mode()
def main():
    x, pos, _ = batch(stream(32, EVAL_SEED + 32), 16)
    rows = []
    for mode in ("linear", "decay", "sharp", "dsa"):
        model = RecallModel(mode).cuda().eval()
        path = Path("runs") / f"{mode}-s73-1200x16" / "final.pt"
        model.load_state_dict(torch.load(path, weights_only=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(20):
                model(x, pos)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings = []
            for _ in range(100):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                model(x, pos)
                end.record()
                end.synchronize()
                timings.append(start.elapsed_time(end))
        rows.append([mode, torch.cuda.get_device_name(), 16, 512, 32, 100,
                     *np.percentile(timings, [20, 50, 80]),
                     torch.cuda.max_memory_allocated() / 2**20])
        del model
    out = Path("results/recall")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "forward.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "gpu", "batch", "length", "keys", "repeats", "p20_ms", "p50_ms",
                         "p80_ms", "peak_allocated_mib"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
