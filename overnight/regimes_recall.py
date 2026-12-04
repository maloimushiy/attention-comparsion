"""MQAR full-softmax and positive-kernel models on identical archived training streams."""

import argparse
import functools
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recall_model import RecallModel
from recall_run import LOADS, batch, stream, train_checkpoint
from upstream.tasks.kv_retrieval import KVRetrievalTask

RUN = Path("runs/attention-regimes-recall")
RESULT = Path("results/attention-regimes/recall")
ARCHIVED = {"sharp", "linear", "dsa"}
SEEDS = (73, 101, 137)
VAL = ((512, 128, 128), (1024, 256, 128))
TEST = (
    (512, 8, 256),
    (512, 32, 256),
    (512, 128, 256),
    (1024, 256, 128),
    (1536, 384, 128),
    (2048, 384, 128),
)


def features(x, variant):
    dim = x.shape[-1]
    if variant == "hot8":
        return (8 * dim**0.5 * F.normalize(x.float(), dim=-1)).softmax(-1)
    if variant == "product":
        a, b = x.float().chunk(2, dim=-1)

        def phi(z):
            return (4 * z.shape[-1] ** 0.5 * F.normalize(z, dim=-1)).softmax(-1)

        return (phi(a).unsqueeze(-1) * phi(b).unsqueeze(-2)).flatten(-2)
    raise ValueError(variant)


def positive_attention(q, k, v, variant):
    b, h, t, d = q.shape
    c = 32
    assert t % c == 0
    q, k = [features(z, variant).reshape(b, h, t // c, c, -1) for z in (q, k)]
    v = v.reshape(b, h, t // c, c, d)
    local_weights = (q @ k.transpose(-2, -1)).tril()
    local = local_weights @ v
    writes = k.transpose(-2, -1) @ v
    state = F.pad(writes.float().cumsum(2)[:, :, :-1], (0, 0, 0, 0, 1, 0)).to(
        writes.dtype
    )
    key_state = F.pad(k.sum(-2).cumsum(2)[:, :, :-1], (0, 0, 1, 0))
    num = local.float() + (q @ state).float()
    den = local_weights.float().sum(-1, keepdim=True) + (
        q * key_state.unsqueeze(-2)
    ).sum(-1, keepdim=True)
    return (num / den.clamp_min(1e-6)).reshape(b, h, t, d)


def check():
    torch.manual_seed(3)
    for variant in ("hot8", "product"):
        q, k, v = [torch.randn(1, 2, 96, 32, requires_grad=True) for _ in range(3)]
        actual = positive_attention(q, k, v, variant)
        raw = (features(q, variant) @ features(k, variant).transpose(-2, -1)).tril()
        expected = (raw @ v) / raw.sum(-1, keepdim=True).clamp_min(1e-6)
        g = torch.randn_like(actual)
        a = torch.autograd.grad((actual * g).sum(), (q, k, v), retain_graph=True)
        b = torch.autograd.grad((expected * g).sum(), (q, k, v))
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-5)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=1e-3, atol=7e-5)
        print(
            variant,
            "output/gradient parity",
            float((actual.detach() - expected.detach()).abs().max()),
            flush=True,
        )


def model_for(mode, seed, device="cuda"):
    torch.manual_seed(seed)
    model = RecallModel(mode if mode in ARCHIVED else "sharp")
    if mode == "full":
        for block in model.blocks:
            block.mode = "full"
    elif mode in ("hot8", "product"):
        for block in model.blocks:
            block.sharp_attention = functools.partial(positive_attention, variant=mode)
    return model.to(device)


def folder_for(mode, seed):
    return (
        Path("runs") / f"{mode}-s{seed}-1200x16"
        if mode in ARCHIVED
        else RUN / f"{mode}-s{seed}"
    )


def train(mode, seed):
    folder = folder_for(mode, seed)
    if mode in ARCHIVED:
        if not (folder / "final.pt").exists():
            raise FileNotFoundError(folder / "final.pt")
        return
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "final.pt").exists():
        meta = json.loads((folder / "meta.json").read_text())
        if (meta["model"], meta["seed"], meta["steps"], meta["batch"]) != (
            mode,
            seed,
            1200,
            16,
        ):
            raise ValueError("Existing checkpoint mismatch")
        return
    model = model_for(mode, seed)
    tasks = {k: stream(k, 100000 + seed + k) for k in LOADS}
    args = SimpleNamespace(model=mode, seed=seed, steps=1200, batch=16)
    torch.cuda.reset_peak_memory_stats()
    train_checkpoint(
        model,
        args,
        folder,
        lambda _, k: batch(tasks[k], 16),
        dict(
            width=128,
            heads=4,
            layers=2,
            shared_address_projection=True,
            previous_token_keys=True,
            fresh_test_base_seed=905771,
        ),
    )
    print(
        "trained",
        mode,
        seed,
        json.loads((folder / "meta.json").read_text())["train_seconds"],
        flush=True,
    )


def split_data(split, length, keys, n):
    base = {"val": 801301, "test": 905771}[split]
    seed = base + length + keys
    # The upstream constructor couples alphabet size to total length. Only
    # the number of unique pairs constrains the sampled key and value sets.
    task = KVRetrievalTask(max(1024, length + 2), length, keys, seed=seed)
    if length >= 1024:
        alphabet = KVRetrievalTask(1024, 512, 128)
        task.n_vocab = alphabet.vocab_size
        task.key_choices = alphabet.key_choices
        task.value_choices = alphabet.value_choices
    task.generate_val(0)
    x, p, y = [], [], []
    for item in task.sample_train(n):
        pos = np.flatnonzero(item.labels >= 0)
        x.append(item.prompt)
        p.append(pos)
        y.append(item.labels[pos])
    arrays = [np.asarray(z, dtype="<u2") for z in (x, p, y)]
    h = hashlib.sha256()
    for z in arrays:
        h.update(z.tobytes())
    return arrays, dict(
        split=split,
        length=length,
        keys=keys,
        examples=n,
        seed=seed,
        sha256=h.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "train"))
    parser.add_argument(
        "mode", nargs="?", choices=("full", "sharp", "dsa", "linear", "hot8", "product")
    )
    parser.add_argument("seed", type=int, nargs="?", default=73)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "check":
        check()
    else:
        train(args.mode, args.seed)


if __name__ == "__main__":
    main()
