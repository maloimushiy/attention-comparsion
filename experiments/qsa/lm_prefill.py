"""Time a complete 27M model forward to the next-token logits, without building a decode cache."""
import argparse
import csv
from pathlib import Path

import torch

from lm import load_qsa
from scaling_perf import timing
from scratch_lm import load_gpt


@torch.inference_mode()
def measure(kind, weights, output):
    loader = load_qsa if kind == "qsa" else load_gpt
    model = loader(weights, device="cuda").bfloat16().eval()
    rng = torch.Generator(device="cuda").manual_seed(7181)
    rows = []
    for context in (1024, 2048, 10240):
        ids = torch.randint(0, 4096, (1, context), device="cuda", generator=rng)
        stats = timing(lambda: model(ids, last=1), repeats=20, warmup=5)
        rows.append(dict(model=kind, batch=1, context=context, **stats))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("dense", "dsa", "qsa"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.kind, args.weights, args.output)
