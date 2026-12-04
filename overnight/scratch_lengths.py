"""Measure how much naturally contiguous evidence the TinyStories split contains."""

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scratch_lm import DATA, corpus


def main():
    out = Path("results/overnight/scratch/lengths.json")
    eos = Tokenizer.from_file(str(DATA / "tokenizer.json")).token_to_id("<|endoftext|>")
    stats = {}
    for split in ("train", "val", "test"):
        ids = corpus(split)
        ends = np.flatnonzero(ids == eos)
        assert ends[-1] == len(ids) - 1
        length = np.diff(np.r_[-1, ends]) - 1
        non_eos = int(length.sum())
        stats[split] = dict(
            documents=len(ends),
            non_eos_tokens=non_eos,
            min=int(length.min()),
            median=float(np.median(length)),
            p95=float(np.quantile(length, 0.95)),
            p99=float(np.quantile(length, 0.99)),
            max=int(length.max()),
            thresholds={},
        )
        for limit in (128, 512, 1024, 2048, 4096, 8192, 10240):
            stats[split]["thresholds"][limit] = dict(
                documents_with_more_than_k=int(np.sum(length > limit)),
                target_fraction_with_k_earlier_tokens_in_same_story=float(
                    np.maximum(length - limit, 0).sum() / non_eos
                ),
            )
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
