"""Issue #8: a causal local + strided mask against a pure window with the same budget on MQAR v1.

Every sparse pattern lets a query read at most 47 positions: the window covers distances 0..46,
the strided patterns cover 0..w-1 and 47-w multiples of the stride starting from w.

In MQAR v1 a value sits at an odd position and a query at an even one, so the distance between
them is always odd. An even stride can never reach a value outside its window; strided32 is kept
as a control for this, strided31 and strided15 use odd strides.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import (ROOT, SEEDS, HintModel, device, limit_resources, half_dtype, heads, merge, metadata, mqar_v1, parameters,
                    plt, timed, train, write_csv, write_json)

BUDGET = 47
# name -> (window, stride); stride None means a pure window, both None means full attention.
PATTERNS = {"full": (None, None), "window47": (47, None), "strided32": (32, 32),
            "strided31": (31, 31), "strided15": (15, 15)}
LOADS = (8, 32, 128)
LENGTH = 512


def offsets(window, stride):
    """Relative distances a query may read, sorted. Independent of the sequence length."""
    near = np.arange(window)
    if stride is None:
        return near
    far = stride * np.arange(math.ceil(window / stride), math.ceil(window / stride) + BUDGET - window)
    return np.r_[near, far]


def mask(t, window, stride, device=None):
    """Boolean [t, t] mask, True where the query may read the key.

    Filled diagonal by diagonal (distance d = i - j is the diagonal -d), so building it needs
    only the [t, t] booleans: at T = 32768 that is 1 GiB instead of an 8 GiB distance matrix.
    """
    if window is None:
        return torch.ones(t, t, dtype=torch.bool, device=device).tril()
    allowed = torch.zeros(t, t, dtype=torch.bool, device=device)
    for d in offsets(window, stride):
        if d < t:
            allowed.diagonal(-int(d)).fill_(True)
    return allowed


def gather_index(t, window, stride, device=None):
    """Indices [t, n] of readable keys and their validity, n = number of offsets."""
    off = torch.as_tensor(offsets(window, stride), device=device)
    idx = torch.arange(t, device=device)[:, None] - off
    return idx.clamp_min(0), idx >= 0


def explicit_attention(q, k, v, allowed):
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    return scores.masked_fill(~allowed, float("-inf")).softmax(-1) @ v


def gather_attention(q, k, v, idx, valid):
    """O(t · n) attention over gathered keys; softmax in FP32."""
    kk, vv = k[:, :, idx], v[:, :, idx]                        # [b, h, t, n, d]
    scores = (q.unsqueeze(-2) @ kk.transpose(-1, -2)).squeeze(-2) / math.sqrt(q.size(-1))
    probs = scores.to(torch.promote_types(scores.dtype, torch.float32)).masked_fill(~valid, float("-inf"))
    probs = probs.softmax(-1).to(v.dtype)
    return (probs.unsqueeze(-2) @ vv).squeeze(-2)


def flex_mask(window, stride):
    off = set(int(d) for d in offsets(window, stride))
    far = sorted(d for d in off if d >= window)

    def mask_mod(b, h, q_idx, kv_idx):
        dist = q_idx - kv_idx
        near = (dist >= 0) & (dist < window)
        if not far:
            return near
        return near | ((dist % stride == 0) & (dist >= far[0]) & (dist <= far[-1]))

    return mask_mod


class MaskedAttention(nn.Module):
    """Training path: SDPA with an explicit boolean mask (exact, dense O(t²))."""

    def __init__(self, window, stride, heads=4, backend="sdpa"):
        super().__init__()
        self.window, self.stride, self.h, self.backend = window, stride, heads, backend
        self.cache = {}

    def forward(self, q, k, v):
        q, k, v = heads(q, self.h), heads(k, self.h), heads(v, self.h)
        t = q.size(2)
        if self.window is None:
            return merge(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        if self.backend == "gather":
            key = ("gather", t, q.device)
            if key not in self.cache:
                self.cache[key] = gather_index(t, self.window, self.stride, q.device)
            return merge(gather_attention(q, k, v, *self.cache[key]))
        key = ("mask", t, q.device)
        if key not in self.cache:
            self.cache[key] = mask(t, self.window, self.stride, q.device)
        return merge(F.scaled_dot_product_attention(q, k, v, attn_mask=self.cache[key]))


def build(name, seed):
    torch.manual_seed(seed)
    window, stride = PATTERNS[name]
    return HintModel(lambda i: MaskedAttention(window, stride), order=1)


def train_batches(seed, batch=16):
    """Repository order: loads alternate 8/32/128; seed 73 reads shards in order, others permute."""
    data = mqar_v1()
    shards = {k: data["train", LENGTH, k] for k in LOADS}
    orders = {k: np.arange(len(a[0])) if seed == 73 else np.random.default_rng(seed + k).permutation(len(a[0]))
              for k, a in shards.items()}
    used = {k: 0 for k in LOADS}

    def get(i):
        keys = LOADS[i % len(LOADS)]
        ids = orders[keys][(np.arange(batch) + used[keys]) % len(orders[keys])]
        used[keys] += batch
        return tuple(a[ids] for a in shards[keys])

    return get


def query_geometry(tokens, positions, keys):
    """Distance from the written value to the query position for every query."""
    written = tokens[:, :2 * keys:2]
    asked = np.take_along_axis(tokens, positions, 1)
    slot = (written[:, None, :] == asked[..., None]).argmax(-1)
    return positions - (2 * slot + 1)


def readable(distance, window, stride):
    if window is None:
        return np.ones_like(distance, dtype=bool)
    return np.isin(distance, offsets(window, stride))


def accessible(position, window, stride):
    """Number of keys a query at this position can read."""
    if window is None:
        return position + 1
    return int((offsets(window, stride) <= position).sum())


@torch.inference_mode()
def predictions(model, dev, batch=64):
    """Per-query rows for the archived 512-token test: load, distance, query position, correctness."""
    data = mqar_v1()
    out = []
    for keys in LOADS:
        x, pos, y = data["test", LENGTH, keys]
        correct = []
        for s in range(0, len(x), batch):
            xb, pb = (torch.as_tensor(a[s:s + batch], device=dev) for a in (x, pos))
            correct.append((model(xb, pb).argmax(-1).cpu().numpy() == y[s:s + batch]))
        out.append(dict(keys=keys, distance=query_geometry(x, pos, keys), position=pos,
                        correct=np.concatenate(correct)))
    return out


# ---------------------------------------------------------------- experiment

def _checks():
    import checks  # checks imports this module, so import it lazily
    return checks

DISTANCE_BINS = (1, 16, 32, 47, 64, 128, 256, 512)
PREFILL = ((512, 16), (2048, 4), (8192, 1), (32768, 1))


def run_strided(out, seeds=SEEDS, steps=1200, dev=None, log=print, prefill=PREFILL, mask_limit=8192):
    out, dev = Path(out), dev or device()
    write_json(out / "checks.json", dict(fp64_cpu=_checks().check_strided_mask(), flex=_checks().check_flex(dev)))
    counts, runs = [], []
    for seed in seeds:
        for name, (window, stride) in PATTERNS.items():
            log(f"[issue 8] {name}, seed {seed}")
            model = build(name, seed).to(dev)
            info = train(model, train_batches(seed), steps, dev, log)
            for row in predictions(model, dev):
                d, ok = row["distance"].ravel(), row["correct"].ravel()
                total = np.bincount(d, minlength=LENGTH)
                right = np.bincount(d, weights=ok, minlength=LENGTH)
                for dist in np.nonzero(total)[0]:
                    counts.append(dict(pattern=name, seed=seed, keys=row["keys"], distance=int(dist),
                                       readable=bool(readable(np.array([dist]), window, stride)[0]),
                                       queries=int(total[dist]), correct=int(right[dist])))
            runs.append(dict(pattern=name, seed=seed, window=window, stride=stride, parameters=parameters(model),
                             **info))
            torch.save(model.state_dict(), out / f"{name}-s{seed}.pt")
            write_csv(out / "by-distance.csv", counts)
    write_json(out / "runs.json", dict(meta=metadata(), budget=BUDGET, patterns=PATTERNS, runs=runs))
    write_csv(out / "accessible.csv", accessible_rows())
    summary = summarize_strided(counts)
    write_csv(out / "summary.csv", summary)
    plot_strided(out, counts)
    write_csv(out / "prefill.csv", prefill_timings(dev, out, seeds[0], prefill, log, mask_limit))
    return summary


def accessible_rows():
    data = mqar_v1()
    rows = []
    for name, (window, stride) in PATTERNS.items():
        all_positions = [accessible(t, window, stride) for t in range(LENGTH)]
        query_positions = np.concatenate([data["test", LENGTH, k][1].ravel() for k in LOADS])
        at_queries = [accessible(int(t), window, stride) for t in query_positions]
        off = None if window is None else offsets(window, stride)
        odd_far = None if window is None else int(((off >= window) & (off % 2 == 1)).sum())
        rows.append(dict(pattern=name, window=window, stride=stride,
                         max_keys=max(all_positions), mean_keys_all_positions=float(np.mean(all_positions)),
                         mean_keys_test_queries=float(np.mean(at_queries)),
                         odd_far_offsets=odd_far,
                         farthest=None if window is None else int(off.max())))
    return rows


def summarize_strided(counts):
    rows = []
    for name in PATTERNS:
        for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
            for readable in (True, False):
                group = [c for c in counts if c["pattern"] == name and lo <= c["distance"] < hi
                         and c["readable"] == readable]
                if not group:
                    continue
                seeds = sorted({c["seed"] for c in group})
                acc = [100 * sum(c["correct"] for c in group if c["seed"] == s)
                       / sum(c["queries"] for c in group if c["seed"] == s) for s in seeds]
                rows.append(dict(pattern=name, distance_from=lo, distance_to=hi - 1, readable=readable,
                                 seeds=len(seeds), queries_per_seed=sum(c["queries"] for c in group) // len(seeds),
                                 accuracy_mean_pct=float(np.mean(acc)), accuracy_min_pct=min(acc),
                                 accuracy_max_pct=max(acc)))
    return rows


def plot_strided(out, counts):
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(12, 4.2))
    centers = [f"{lo}–{hi - 1}" for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:])]
    for name in PATTERNS:
        acc = []
        for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
            group = [c for c in counts if c["pattern"] == name and lo <= c["distance"] < hi]
            acc.append(100 * sum(c["correct"] for c in group) / max(1, sum(c["queries"] for c in group)))
        axes[0].plot(centers, acc, marker="o", label=name)
        stride = PATTERNS[name][1]
        if stride is None:
            continue
        # Beyond every window: accuracy by the offset from the pattern's own stride.
        far = [c for c in counts if c["pattern"] == name and c["distance"] >= BUDGET]
        mod = np.arange(stride)
        q = np.array([sum(c["queries"] for c in far if c["distance"] % stride == m) for m in mod])
        r = np.array([sum(c["correct"] for c in far if c["distance"] % stride == m) for m in mod])
        # Offsets without any query (e.g. even ones, see the module docstring) stay empty.
        acc = np.where(q > 0, 100 * r / np.maximum(q, 1), np.nan)
        axes[1].plot(mod, acc, marker=".", label=f"{name} (stride {stride})")
    axes[0].set(xlabel="Distance from value to query, tokens", ylabel="Accuracy, % (all seeds)")
    axes[1].set(xlabel="Distance mod stride (distance ≥ 47)", ylabel="Accuracy, % (all seeds)")
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150)


def prefill_timings(dev, out, seed, lengths=PREFILL, log=print, mask_limit=8192):
    """Attention operator alone (heads 4 × 32) and the trained model forward at T=512, batch 16."""
    dtype = half_dtype(dev)
    rows = []
    flex = None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        # One compiled kernel per length and mask: 16 here. The default limit of 8 recompilations
        # sent the T4 run to the unfused fallback, which is why its FlexAttention times were invalid.
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 64)
        flex = torch.compile(flex_attention)
    except Exception as e:  # noqa: BLE001
        log(f"FlexAttention unavailable: {e}")
    def measure(name, impl, t, b, make):
        """Build the case (not timed), time it, free it; an over-limit allocation is recorded as oom."""
        row = dict(scope="attention", pattern=name, implementation=impl, length=t, batch=b, dtype=str(dtype))
        try:
            fn = make()
            with torch.inference_mode():
                row.update(timed(fn, dev, reps=30, warmup=5))
        except torch.OutOfMemoryError:
            row["status"] = "oom"
        except Exception as e:  # noqa: BLE001 - e.g. a FlexAttention compile failure
            row["status"] = f"{type(e).__name__}"[:60]
            log(f"{impl} {name} T={t}: {type(e).__name__}")
        rows.append(row)
        fn = None
        torch.cuda.empty_cache()

    for t, b in lengths:
        q, k, v = (torch.randn(b, 4, t, 32, device=dev, dtype=dtype) for _ in range(3))
        sdpa = torch.nn.functional.scaled_dot_product_attention
        measure("full", "sdpa_causal", t, b, lambda: (lambda: sdpa(q, k, v, is_causal=True)))
        for name, (window, stride) in PATTERNS.items():
            if window is None:
                continue
            if t <= mask_limit:  # a dense [t, t] boolean mask; 8192 was the T4 memory limit
                measure(name, "sdpa_bool_mask", t, b,
                        lambda: (lambda m=mask(t, window, stride, dev): sdpa(q, k, v, attn_mask=m)))
            measure(name, "gather", t, b,
                    lambda: (lambda idx=gather_index(t, window, stride, dev): gather_attention(q, k, v, *idx)))
            if flex is not None:
                measure(name, "flex", t, b, lambda: (
                    lambda block=create_block_mask(flex_mask(window, stride), None, None, t, t, device=dev,
                                                   _compile=True):  # no dense [t, t] mask
                    flex(q, k, v, block_mask=block)))
        del q, k, v
        torch.cuda.empty_cache()
    data = mqar_v1()
    x, pos, _ = (torch.as_tensor(a[:16], device=dev) for a in data["test", LENGTH, 32])
    for name in PATTERNS:
        model = build(name, seed).to(dev).eval()
        model.load_state_dict(torch.load(Path(out) / f"{name}-s{seed}.pt", map_location=dev))
        for impl in ("sdpa", "gather") if PATTERNS[name][0] is not None else ("sdpa",):
            for block in model.blocks:
                block.attention.backend = impl
            with torch.inference_mode(), torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                stats = timed(lambda: model(x, pos), dev, reps=30, warmup=5)
            rows.append(dict(scope="model_forward", pattern=name, implementation=impl, length=LENGTH, batch=16,
                             dtype=str(dtype), **stats))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Issue #8: local + strided mask against a window with the same budget.")
    parser.add_argument("--out", type=Path, default=ROOT / "results/strided-mask")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--mask-limit", type=int, default=8192,
                        help="longest length timed with SDPA and a dense boolean mask")
    parser.add_argument("--prefill-only", action="store_true",
                        help="reuse the checkpoints in --out and only redo the timings into prefill.csv")
    parser.add_argument("--gpu-fraction", type=float, default=0.6, help="cap on this process's GPU memory")
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = device()
    if args.prefill_only:
        write_csv(args.out / "prefill.csv", prefill_timings(dev, args.out, args.seeds[0], mask_limit=args.mask_limit))
    else:
        run_strided(args.out, args.seeds, args.steps, dev, mask_limit=args.mask_limit)


if __name__ == "__main__":
    main()
