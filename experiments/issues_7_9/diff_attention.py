"""Issue #7: differential attention against a softmax control on MQAR with similar keys.

Each key is K tokens "t1 … tK", written as "t1 … tK v"; token i of a key comes from its own vocabulary
range. A similar distractor differs from a queried key in exactly one token, the position cycling from
the last one. Test sequences keep the target writes, queries and noise fixed and only fill reserved
write slots with 0, 1, 2, 4 or 8 distractors per key. The stress test reserves room for 24 distractors
per key, three times the training maximum, and lengthens the write region accordingly; the models have
no positional encoding, so only the content changes.

K = 2 is the first setup (both models at the ceiling). K = 4 makes a distractor share three of the four
key tokens, so the summed address of a distractor matches the query by 3/4. The generator draws the
random numbers in the same order for every K, so K = 2 reproduces the first training streams bit for bit.

    python diff_attention.py                 # K = 2 -> results/differential-attention
    python diff_attention.py --key-len 4     # K = 4 -> results/differential-attention/key4
"""
import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import (ROOT, SEEDS, HintModel, device, limit_resources, heads, merge, metadata, parameters, plt, sha256,
                    train, write_csv, write_json)

VOCAB = 1024
KEYS = 16
LEVELS = (0, 1, 2, 4, 8)
DMAX = max(LEVELS)
VALUES = np.arange(512, 1024)
PLACES = 40                            # places for the K-token queries after the write region
TEST_SEED = 905771
TEST_SIZE = 512
STRESS_SEED = 905772
STRESS_DMAX = 24
STRESS_LEVELS = (0, 8, 16, 24)


@dataclass(frozen=True)
class Task:
    key_len: int = 2

    @property
    def ranges(self):
        """Vocabulary of each key position: 1–511 split into key_len ranges (K = 2: 1–255, 256–511)."""
        k = self.key_len
        return [np.arange(max(1, j * 512 // k), (j + 1) * 512 // k) for j in range(k)]

    @property
    def noise(self):
        """Noise never contains a last-position key token, so it cannot form a whole key."""
        return np.concatenate([*self.ranges[:-1], VALUES])

    @property
    def query_region(self):
        return self.key_len * PLACES

    def geometry(self, dmax):
        """End of the write region and total length for a given distractor capacity per key."""
        write_end = (self.key_len + 1) * KEYS * (1 + dmax)
        return write_end, write_end + self.query_region

    def differs_at(self, dmax):
        """Key position each distractor changes: the last one first (K = 2: even -> 2nd, odd -> 1st)."""
        return self.key_len - 1 - np.arange(dmax) % self.key_len


def base_examples(task, n, seed, dmax=DMAX):
    """Target keys, distractor keys, slots, queries and noise. Rendering adds a distractor level."""
    rng = np.random.default_rng(seed)
    k = task.key_len
    where = task.differs_at(dmax)
    counts = [int((where == j).sum()) for j in range(k)]
    slots_total = KEYS * (1 + dmax)
    out = {name: np.zeros(shape, np.int64) for name, shape in dict(
        key=(n, KEYS, k), value=(n, KEYS), slot=(n, KEYS), order=(n, KEYS), place=(n, KEYS),
        dkey=(n, KEYS, dmax, k), dvalue=(n, KEYS, dmax), dslot=(n, KEYS, dmax),
        noise=(n, task.query_region)).items()}
    for i in range(n):
        key = np.stack([rng.choice(r, KEYS, replace=False) for r in task.ranges], -1)
        values = rng.choice(VALUES, KEYS * (1 + dmax), replace=False)
        new = [rng.choice(np.setdiff1d(r, key[:, j]), KEYS * counts[j], replace=False).reshape(KEYS, counts[j])
               for j, r in enumerate(task.ranges)]
        dkey = np.repeat(key[:, None, :], dmax, 1)
        for j in range(k):
            dkey[:, where == j, j] = new[j]
        slots = rng.permutation(slots_total)
        out["key"][i], out["value"][i] = key, values[:KEYS]
        out["dkey"][i], out["dvalue"][i] = dkey, values[KEYS:].reshape(KEYS, dmax)
        out["slot"][i], out["dslot"][i] = slots[:KEYS], slots[KEYS:].reshape(KEYS, dmax)
        out["order"][i] = rng.permutation(KEYS)
        out["place"][i] = np.sort(rng.choice(PLACES, KEYS, replace=False))
        out["noise"][i] = rng.choice(task.noise, task.query_region)
    return out


def render(task, base, levels):
    """tokens, prediction positions, targets and the queried key index for the given levels."""
    n, k = len(levels), task.key_len
    write_end, length = task.geometry(base["dkey"].shape[2])
    x = np.zeros((n, length), np.int64)
    rows = np.arange(n)[:, None]
    for j in range(k):
        x[rows, (k + 1) * base["slot"] + j] = base["key"][..., j]
    x[rows, (k + 1) * base["slot"] + k] = base["value"]
    for level in np.unique(levels):
        if level == 0:
            continue
        sel = np.nonzero(levels == level)[0]
        r = sel[:, None, None]
        slot = (k + 1) * base["dslot"][sel, :, :level]
        for j in range(k):
            x[r, slot + j] = base["dkey"][sel, :, :level, j]
        x[r, slot + k] = base["dvalue"][sel, :, :level]
    x[:, write_end:] = base["noise"][:n]
    start = write_end + k * base["place"]
    order = base["order"]
    for j in range(k):
        x[rows, start + j] = np.take_along_axis(base["key"][..., j], order, 1)
    return x, start + k - 1, np.take_along_axis(base["value"], order, 1), order


def train_set(task, seed, examples):
    """Training stream shared by both models of a seed; the level is drawn per sequence."""
    base = base_examples(task, examples, 100000 + seed)
    levels = np.random.default_rng(200000 + seed).choice(LEVELS, examples)
    x, pos, y, _ = render(task, base, levels)
    return x.astype(np.int16), pos, y


def lambda_init(layer):
    """Ye et al. (2024): 0.8 - 0.6 exp(-0.3 (l - 1)) with a 1-based layer index."""
    return 0.8 - 0.6 * math.exp(-0.3 * layer)


def diff_sdpa(q1, k1, q2, k2, v, lam):
    """softmax(q1 k1ᵀ/√d) v - λ softmax(q2 k2ᵀ/√d) v with two fused causal SDPA calls."""
    return (F.scaled_dot_product_attention(q1, k1, v, is_causal=True)
            - lam * F.scaled_dot_product_attention(q2, k2, v, is_causal=True))


def diff_reference(q1, k1, q2, k2, v, lam):
    """The direct formula: one explicit attention matrix A = S1 - λ S2, then A v."""
    t, d = q1.shape[-2:]
    future = torch.ones(t, t, dtype=torch.bool, device=q1.device).triu(1)

    def probs(q, k):
        return ((q @ k.transpose(-2, -1)) / math.sqrt(d)).masked_fill(future, float("-inf")).softmax(-1)

    return (probs(q1, k1) - lam * probs(q2, k2)) @ v


class DiffAttention(nn.Module):
    """Multi-head differential attention (Ye et al., 2024, arXiv:2410.05258).

    With width 128 and two heads every head has two 32-dimensional query/key halves and a
    64-dimensional value, so the projections match the 4 × 32 softmax control.
    """

    def __init__(self, layer, width=128, heads=2, reference=False):
        super().__init__()
        self.h, self.d = heads, width // (2 * heads)
        self.init = lambda_init(layer)
        self.lq1, self.lk1, self.lq2, self.lk2 = (nn.Parameter(torch.randn(self.d) * 0.1) for _ in range(4))
        self.subln = nn.RMSNorm(2 * self.d, eps=1e-5)
        self.reference = reference

    def lam(self):
        return (torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum())
                + self.init)

    def forward(self, q, k, v):
        b, t, _ = q.shape
        q = q.view(b, t, self.h, 2, self.d).permute(3, 0, 2, 1, 4)
        k = k.view(b, t, self.h, 2, self.d).permute(3, 0, 2, 1, 4)
        v = heads(v, self.h)
        attend = diff_reference if self.reference else diff_sdpa
        y = attend(q[0], k[0], q[1], k[1], v, self.lam().to(v.dtype))
        return merge(self.subln(y) * (1 - self.init))


class SoftmaxAttention(nn.Module):
    def __init__(self, heads=4):
        super().__init__()
        self.h = heads

    def forward(self, q, k, v):
        return merge(F.scaled_dot_product_attention(heads(q, self.h), heads(k, self.h), heads(v, self.h),
                                                    is_causal=True))


def build(arch, seed, task=Task()):
    """The address sums projections of the key_len tokens of a key (the MQAR hint generalised)."""
    torch.manual_seed(seed)
    if arch == "softmax":
        return HintModel(lambda i: SoftmaxAttention(), order=task.key_len)
    if arch == "diff":
        return HintModel(lambda i: DiffAttention(i), order=task.key_len)
    raise ValueError(arch)


@torch.inference_mode()
def evaluate(model, dev, task, base, batch=32, levels=LEVELS):
    """Counts per distractor level: correct, value of a similar key, value of another key, other."""
    rows = []
    for level in levels:
        x, pos, y, order = render(task, base, np.full(len(base["key"]), level))
        counts = dict(level=level, queries=y.size, correct=0, similar=0, other_key=0, other=0, exact=0)
        for s in range(0, len(x), batch):
            xb, pb = (torch.as_tensor(a[s:s + batch], device=dev) for a in (x, pos))
            pred = model(xb, pb).argmax(-1).cpu().numpy()
            yb = y[s:s + batch]
            ok = pred == yb
            similar = np.zeros_like(ok)
            if level:
                dv = np.take_along_axis(base["dvalue"][s:s + batch, :, :level], order[s:s + batch, :, None], 1)
                similar = (pred[..., None] == dv).any(-1)
            other_key = (pred[..., None] == base["value"][s:s + batch, None, :]).any(-1) & ~ok
            counts["correct"] += int(ok.sum())
            counts["similar"] += int(similar.sum())
            counts["other_key"] += int(other_key.sum())
            counts["other"] += int((~ok & ~similar & ~other_key).sum())
            counts["exact"] += int(ok.all(-1).sum())
        counts["accuracy_pct"] = 100 * counts["correct"] / counts["queries"]
        rows.append(counts)
    return rows


# ---------------------------------------------------------------- experiment

def _checks():
    import checks  # checks imports this module, so import it lazily
    return checks


def run_differential(out, task=Task(), seeds=SEEDS, steps=1200, batch=16, dev=None, log=print):
    out, dev = Path(out), dev or device()
    write_json(out / "checks.json", dict(attention=_checks().check_diff_attention(),
                                         data=_checks().check_diff_data(task)))
    test = base_examples(task, TEST_SIZE, TEST_SEED)
    length = task.geometry(DMAX)[1]
    rows, runs = [], []
    for seed in seeds:
        x, pos, y = train_set(task, seed, steps * batch)
        for arch in ("softmax", "diff"):
            log(f"[issue 7] K={task.key_len} {arch}, seed {seed}")
            model = build(arch, seed, task).to(dev)
            info = train(model, lambda i: (x[batch * i:batch * (i + 1)].astype(np.int64),
                                           pos[batch * i:batch * (i + 1)], y[batch * i:batch * (i + 1)]),
                         steps, dev, log)
            rows += [dict(arch=arch, seed=seed, **r) for r in evaluate(model, dev, task, test)]
            runs.append(dict(arch=arch, seed=seed, parameters=parameters(model), batch=batch,
                             train_tokens=steps * batch * length, supervised_queries=steps * batch * KEYS,
                             train_stream_sha256=sha256(x, pos, y),
                             lambda_final=[float(b.attention.lam()) for b in model.blocks] if arch == "diff" else None,
                             **info))
            torch.save(model.state_dict(), out / f"{arch}-s{seed}.pt")
            write_csv(out / "by-seed.csv", rows)
    write_json(out / "runs.json", dict(meta=metadata(), key_len=task.key_len, length=length, keys=KEYS,
                                       levels=LEVELS, test_seed=TEST_SEED, test_sequences=TEST_SIZE, runs=runs))
    summary = level_summary(rows, LEVELS)
    write_csv(out / "summary.csv", summary)
    plot_levels(summary, LEVELS, out / "accuracy.png", f"Keys of {task.key_len} tokens, length {length}, "
                "levels seen in training")
    return summary


def run_differential_stress(out, task=Task(), seeds=SEEDS, dev=None):
    """The trained checkpoints on up to 24 similar distractors per key; training saw at most 8."""
    out, dev = Path(out), dev or device()
    write_json(out / "stress-checks.json", _checks().check_diff_data(task, 16, STRESS_DMAX, STRESS_LEVELS))
    base = base_examples(task, TEST_SIZE, STRESS_SEED, STRESS_DMAX)
    length = task.geometry(STRESS_DMAX)[1]
    rows = []
    for seed in seeds:
        for arch in ("softmax", "diff"):
            model = build(arch, seed, task).to(dev)
            model.load_state_dict(torch.load(out / f"{arch}-s{seed}.pt", map_location=dev))
            model.eval()
            rows += [dict(arch=arch, seed=seed, length=length, **r)
                     for r in evaluate(model, dev, task, base, levels=STRESS_LEVELS)]
    write_csv(out / "stress-by-seed.csv", rows)
    summary = level_summary(rows, STRESS_LEVELS)
    write_csv(out / "stress-summary.csv", summary)
    plot_levels(summary, STRESS_LEVELS, out / "stress.png", f"Keys of {task.key_len} tokens, length {length}, "
                "up to 3× the training level")
    return summary


def level_summary(rows, levels):
    summary = []
    for arch in ("softmax", "diff"):
        for level in levels:
            group = [r for r in rows if r["arch"] == arch and r["level"] == level]
            total = {k: sum(r[k] for r in group) for k in ("queries", "correct", "similar", "other_key", "other", "exact")}
            acc = [r["accuracy_pct"] for r in group]
            summary.append(dict(arch=arch, level=level, seeds=len(group), accuracy_mean_pct=float(np.mean(acc)),
                                accuracy_min_pct=min(acc), accuracy_max_pct=max(acc), **total))
    return summary


def plot_levels(summary, levels, path, title):
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(11, 4))
    for arch, label in (("softmax", "Softmax 4×32"), ("diff", "Differential 2×(2×32)")):
        s = [r for r in summary if r["arch"] == arch]
        axes[0].errorbar(levels, [r["accuracy_mean_pct"] for r in s],
                         yerr=[[r["accuracy_mean_pct"] - r["accuracy_min_pct"] for r in s],
                               [r["accuracy_max_pct"] - r["accuracy_mean_pct"] for r in s]],
                         marker="o", capsize=3, label=label)
        axes[1].plot(levels, [100 * r["similar"] / r["queries"] for r in s], marker="o", label=label)
    axes[0].set(xlabel="Similar distractors per key", ylabel="Accuracy, % (mean, min–max over seeds)",
                xticks=levels)
    axes[1].set(xlabel="Similar distractors per key", ylabel="Answered with a similar key's value, %",
                xticks=levels)
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description="Issue #7: differential attention against softmax on MQAR with similar keys.")
    parser.add_argument("--key-len", type=int, default=2, help="tokens per key (2: the first setup)")
    parser.add_argument("--out", type=Path, help="default results/differential-attention, /key<K> for K != 2")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--stress-only", action="store_true", help="reuse the checkpoints in --out, run the stress test")
    parser.add_argument("--gpu-fraction", type=float, default=0.6, help="cap on this process's GPU memory")
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    task = Task(args.key_len)
    out = args.out or ROOT / "results/differential-attention" / ("" if args.key_len == 2 else f"key{args.key_len}")
    out.mkdir(parents=True, exist_ok=True)
    if not args.stress_only:
        run_differential(out, task, args.seeds, args.steps)
    run_differential_stress(out, task, args.seeds)


if __name__ == "__main__":
    main()
