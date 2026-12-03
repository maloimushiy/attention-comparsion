"""Model-level timings and a paired distraction benchmark on trained weights."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from recall_model import RecallModel, SIZES
from scale_recall import load

OUT = Path("results/scale")
MODES = ("linear", "decay", "sharp", "window", "hybrid", "dsa")


def model_for(mode, size):
    dims = SIZES[size]
    model = RecallModel(mode, *dims).cuda().eval()
    checkpoint = Path(f"runs/scale-v1/{mode}-{size}-s73/final.pt")
    if size == "base" and not checkpoint.exists():
        checkpoint = Path(f"runs/{mode}-s73-1200x16/final.pt")
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    return model


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / name
    with path.with_suffix(".tmp").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def latency(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(50):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(p20_ms=np.percentile(samples,20), p50_ms=np.median(samples),
                p80_ms=np.percentile(samples,80), peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20)


@torch.inference_mode()
def timing(xl_only=False):
    rows = []
    for length, split in ((512,"test"), (768,"long")):
        x, pos, _ = load(dict(file=f"{split}-{length}-32.npz"))
        x, pos = x[:16].cuda(), pos[:16].cuda()
        for size in (("xl",) if xl_only else ("base", "large")):
            for mode in (("sharp", "hybrid", "dsa") if xl_only else MODES):
                model = model_for(mode, size)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rows.append(dict(size=size, model=mode, batch=16, length=length, **latency(lambda:model(x,pos))))
                del model
    if xl_only:
        save("forward-xl.csv", rows)
        return
    save("forward.csv", rows)
    # End-to-end known-token processing after a 128-token prefill, same FP32 weights.
    model = model_for("sharp", "large")
    rows = []
    for b in (1, 16):
        tokens = x[:b]
        cache = None
        for chunk in tokens[:, :128].split(32, dim=1):
            _, cache = model.decode(chunk, cache)
        for t in (1, 4, 16):
            block = tokens[:, 128:128+t]
            def serial():
                current, logits = cache, []
                for token in block.split(1, dim=1):
                    y, current = model.decode(token, current)
                    logits.append(y)
                return (logits[0] if t == 1 else torch.cat(logits, 1)), current
            def chunked():
                return model.decode(block, cache)
            torch.testing.assert_close(serial()[0], chunked()[0], rtol=2e-4, atol=6e-4)
            for backend, fn in (("single_steps", serial), ("chunk", chunked)):
                rows.append(dict(model="sharp", size="large", batch=b, prefix=128, tokens=t,
                                 backend=backend, **latency(fn)))
        del cache, tokens
    save("cached-model.csv", rows)


@torch.inference_mode()
def gaps():
    rows = []
    for keys in (8, 32, 128):
        x, pos, y = load(dict(file=f"test-512-{keys}.npz"))
        gen = torch.Generator().manual_seed(519000+keys)
        distractors = torch.randint(0, 1024, (x.size(0),256), generator=gen)
        start = 2*keys
        for mode in MODES:
            model = model_for(mode, "large")
            observations = []
            for i in range(0, len(x), 16):
                batch, query, target, noise = [a[i:i+16].cuda() for a in (x,pos,y,distractors)]
                accuracy = []
                for filler in (None, torch.zeros_like(noise), noise):
                    if filler is None:
                        seq, at = batch, query
                    else:
                        seq = torch.cat((batch[:, :start], filler, batch[:, start:]), 1)
                        at = query + filler.size(1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(seq, at)[0].argmax(-1)
                    accuracy.append((pred == target).float().mean(-1))
                observations.append(torch.stack(accuracy, 1).cpu().numpy())
            observations = np.concatenate(observations)
            for condition, column in (("original",0), ("blank_gap",1), ("random_gap",2)):
                diff = 100*(observations[:,column] - observations[:,0])
                rng = np.random.default_rng(216)
                means = diff[rng.integers(len(diff), size=(2000,len(diff)))].mean(axis=1)
                rows.append(dict(model=mode, size="large", seed=73, keys=keys, condition=condition,
                                 examples=len(diff), accuracy_pct=100*observations[:,column].mean(),
                                 delta_pp=diff.mean(), ci025=np.percentile(means,2.5), ci975=np.percentile(means,97.5)))
            del model
    save("paired-gap.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["timing","xl-timing","gaps"])
    args = parser.parse_args()
    if args.suite == "gaps":
        gaps()
    else:
        timing(xl_only=args.suite == "xl-timing")
