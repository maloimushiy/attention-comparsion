"""Measure the teammate's Triton product-state update against its Torch reference."""
import argparse
import json
from pathlib import Path

import torch

from attention_lab.bench import product_kernel_bench


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for dim in (16, 32, 64):
        for batch in (1, 4, 8, 16):
            rows = product_kernel_bench(dim, batch, 4, torch.device("cuda"), 100, 20)
            path = args.output/f"d{dim}-b{batch}.json"
            path.with_suffix(".tmp").write_text(json.dumps(rows[0], indent=2)+"\n")
            path.with_suffix(".tmp").replace(path)
