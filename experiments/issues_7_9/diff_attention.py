"""Issue #7: differential attention against a softmax control on MQAR with similar keys.

Each key is a pair of tokens "a b" written as "a b v". A similar distractor shares one of the two
tokens with a queried key: "a b' v'" or "a' b v'". Test sequences keep the target writes, queries and
noise fixed and only fill reserved write slots with 0, 1, 2, 4 or 8 distractors per key. The stress
test reserves room for 24 distractors per key, three times the training maximum, and lengthens the
write region accordingly; the models have no positional encoding, so only the content changes.
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import HintModel, heads, merge

VOCAB = 1024
LENGTH = 512
KEYS = 16
LEVELS = (0, 1, 2, 4, 8)
DMAX = max(LEVELS)
SLOTS = KEYS * (1 + DMAX)            # three-token write slots
WRITE_END = 3 * SLOTS                # 432
PAIRS = (LENGTH - WRITE_END) // 2    # places for two-token queries
FIRST = np.arange(1, 256)
SECOND = np.arange(256, 512)
VALUES = np.arange(512, 1024)
# Noise never contains a second key token, so it cannot form a key bigram.
NOISE = np.r_[np.arange(1, 256), np.arange(512, 1024)]
QUERY_REGION = LENGTH - WRITE_END
TEST_SEED = 905771
TEST_SIZE = 512
STRESS_SEED = 905772
STRESS_DMAX = 24
STRESS_LEVELS = (0, 8, 16, 24)


def geometry(dmax):
    """End of the write region and total length for a given distractor capacity per key."""
    write_end = 3 * KEYS * (1 + dmax)
    return write_end, write_end + QUERY_REGION


def base_examples(n, seed, dmax=DMAX):
    """Target keys, distractor keys, slots, queries and noise. Rendering adds a distractor level."""
    rng = np.random.default_rng(seed)
    half = dmax // 2
    slots_total = KEYS * (1 + dmax)
    out = {k: np.zeros(shape, np.int64) for k, shape in dict(
        a=(n, KEYS), b=(n, KEYS), value=(n, KEYS), slot=(n, KEYS), order=(n, KEYS), pair=(n, KEYS),
        da=(n, KEYS, dmax), db=(n, KEYS, dmax), dvalue=(n, KEYS, dmax), dslot=(n, KEYS, dmax),
        noise=(n, QUERY_REGION)).items()}
    for i in range(n):
        a = rng.choice(FIRST, KEYS, replace=False)
        b = rng.choice(SECOND, KEYS, replace=False)
        values = rng.choice(VALUES, KEYS * (1 + dmax), replace=False)
        new_a = rng.choice(np.setdiff1d(FIRST, a), KEYS * half, replace=False).reshape(KEYS, half)
        new_b = rng.choice(np.setdiff1d(SECOND, b), KEYS * half, replace=False).reshape(KEYS, half)
        # Even distractors share the first token, odd ones the second token.
        da = np.empty((KEYS, dmax), np.int64)
        db = np.empty((KEYS, dmax), np.int64)
        da[:, 0::2], db[:, 0::2] = a[:, None], new_b
        da[:, 1::2], db[:, 1::2] = new_a, b[:, None]
        slots = rng.permutation(slots_total)
        out["a"][i], out["b"][i], out["value"][i] = a, b, values[:KEYS]
        out["da"][i], out["db"][i], out["dvalue"][i] = da, db, values[KEYS:].reshape(KEYS, dmax)
        out["slot"][i], out["dslot"][i] = slots[:KEYS], slots[KEYS:].reshape(KEYS, dmax)
        out["order"][i] = rng.permutation(KEYS)
        out["pair"][i] = np.sort(rng.choice(PAIRS, KEYS, replace=False))
        out["noise"][i] = rng.choice(NOISE, QUERY_REGION)
    return out


def render(base, levels):
    """tokens, prediction positions, targets and the queried key index for the given levels."""
    n = len(levels)
    write_end, length = geometry(base["da"].shape[2])
    x = np.zeros((n, length), np.int64)
    rows = np.arange(n)[:, None]
    for name, offset in (("a", 0), ("b", 1), ("value", 2)):
        x[rows, 3 * base["slot"] + offset] = base[name]
    for level in np.unique(levels):
        if level == 0:
            continue
        sel = np.nonzero(levels == level)[0]
        r = sel[:, None, None]
        for name, offset in (("da", 0), ("db", 1), ("dvalue", 2)):
            x[r, 3 * base["dslot"][sel, :, :level] + offset] = base[name][sel, :, :level]
    x[:, write_end:] = base["noise"][:n]
    start = write_end + 2 * base["pair"]
    order = base["order"]
    x[rows, start] = np.take_along_axis(base["a"], order, 1)
    x[rows, start + 1] = np.take_along_axis(base["b"], order, 1)
    return x, start + 1, np.take_along_axis(base["value"], order, 1), order


def train_set(seed, examples):
    """Training stream shared by both models of a seed; the level is drawn per sequence."""
    base = base_examples(examples, 100000 + seed)
    levels = np.random.default_rng(200000 + seed).choice(LEVELS, examples)
    x, pos, y, _ = render(base, levels)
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


def build(arch, seed):
    torch.manual_seed(seed)
    if arch == "softmax":
        return HintModel(lambda i: SoftmaxAttention(), order=2)
    if arch == "diff":
        return HintModel(lambda i: DiffAttention(i), order=2)
    raise ValueError(arch)


@torch.inference_mode()
def evaluate(model, dev, base, batch=32, levels=LEVELS):
    """Counts per distractor level: correct, value of a similar key, value of another key, other."""
    rows = []
    for level in levels:
        x, pos, y, order = render(base, np.full(len(base["a"]), level))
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
