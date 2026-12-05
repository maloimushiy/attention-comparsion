"""Issue #8: a causal local + strided mask against a pure window with the same budget on MQAR v1.

Every sparse pattern lets a query read at most 47 positions: the window covers distances 0..46,
the strided patterns cover 0..w-1 and 47-w multiples of the stride starting from w.

In MQAR v1 a value sits at an odd position and a query at an even one, so the distance between
them is always odd. An even stride can never reach a value outside its window; strided32 is kept
as a control for this, strided31 and strided15 use odd strides.
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common import HintModel, heads, merge, mqar_v1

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
    """Boolean [t, t] mask, True where the query may read the key."""
    dist = torch.arange(t, device=device)[:, None] - torch.arange(t, device=device)
    if window is None:
        return dist >= 0
    allowed = torch.zeros(t, t, dtype=torch.bool, device=device)
    for d in offsets(window, stride):
        allowed |= dist == int(d)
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
