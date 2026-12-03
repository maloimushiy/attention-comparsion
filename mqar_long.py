"""Paired MQAR extension. Add 256 or 1280 reproducible distractors to each frozen 768-token example."""

import csv

import numpy as np
import torch

from scale_bench import model_for
from scale_recall import load
from text_lm import RESULTS


@torch.inference_mode()
def main():
    rows = []
    for keys in (32, 128, 192):
        x, pos, y = load(dict(file=f"long-768-{keys}.npz"))
        gen = torch.Generator().manual_seed(5191024 + keys)
        fill = torch.randint(0, 1024, (len(x), 256), generator=gen)
        start = 2 * keys
        extended = torch.cat((x[:, :start], fill, x[:, start:]), 1)
        extra = torch.randint(0, 1024, (len(x), 1024), generator=gen)
        longest = torch.cat((x[:, :start], fill, extra, x[:, start:]), 1)
        cases = ((x, pos), (extended, pos + 256), (longest, pos + 1280))
        for seq, at in cases:
            assert torch.equal(seq.gather(1, at), x.gather(1, pos))
        for mode in ("sharp", "hybrid", "dsa"):
            for size in ("large", "xl"):
                model = model_for(mode, size)
                totals = np.zeros((len(cases), 2), dtype=np.int64)
                for j, (seq, at) in enumerate(cases):
                    for i in range(0, len(x), 8):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(seq[i : i + 8].cuda(), at[i : i + 8].cuda())[
                                0
                            ]
                        ok = logits.argmax(-1) == y[i : i + 8].cuda()
                        totals[j] += [ok.sum().item(), ok.all(1).sum().item()]
                    rows.append(
                        dict(
                            mode=mode,
                            size=size,
                            seed=73,
                            length=seq.size(1),
                            keys=keys,
                            examples=len(x),
                            queries=y.numel(),
                            correct=totals[j, 0],
                            exact_sequences=totals[j, 1],
                            pct=100 * totals[j, 0] / y.numel(),
                        )
                    )
                del model
    with (RESULTS / "mqar.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
