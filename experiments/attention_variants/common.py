"""Shared pieces of the differential attention, strided mask and streaming cache experiments: the repository MQAR model, training loop, timing and I/O."""
import csv
import hashlib
import io
import json
import math
import platform
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SEEDS = (73, 101, 137)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def half_dtype(dev):
    """BF16 on Ampere and newer, FP16 on older GPUs such as the Colab T4."""
    if dev.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16


def metadata():
    info = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                    cuda=torch.version.cuda)
    return info


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed(fn, dev, reps=50, warmup=10):
    """Median and 20/80 percentiles in milliseconds; CUDA events on GPU."""
    for _ in range(warmup):
        fn()
    sync(dev)
    times = []
    for _ in range(reps):
        if dev.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            times.append(1000 * (time.perf_counter() - t0))
    p20, p50, p80 = np.percentile(times, [20, 50, 80])
    return dict(median_ms=float(p50), p20_ms=float(p20), p80_ms=float(p80), reps=reps, warmup=warmup)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def sha256(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "datasets/mqar-v1.zip"
COURSE = "https://github.com/On-Point-RND/transformer-architecture-generalization.git"
COURSE_COMMIT = "30922c4100992a245a23103a790ad737ea8ede4c"
# split, keys -> (generator seed, SHA-256 of uint16 tokens, positions and targets) from mqar-v1.zip.
MQAR_V1 = {
    ("train", 8): (100081, "94e1a43ebe9bab44a260ad72f79c31296f709fc40743de42f42ed0286376fe92"),
    ("train", 32): (100105, "77cf10c3aec15494c2fec2aaeebce833ce783882837dff610b52be132805929a"),
    ("train", 128): (100201, "b10e943badf23bfc9ab8a389b8f76d6596a7c482f5c2c5e5543b520335340b22"),
    ("test", 8): (642025, "fe594ce2fcce329ebf2214dd56bdae3bf89664e7c34780621eecb77e58a52568"),
    ("test", 32): (642049, "bcfa39748a8ebae4957d2054d7adfe2a4bb2027116119f083c567864e356c5a8"),
    ("test", 128): (642145, "0549292e991a1b6c8397cebc6abd453ce461af1e1e4a86d5275ca79f07d830fb"),
}
EXAMPLES = {"train": 6400, "test": 512}


def course_generator(folder=Path("course")):
    """The public course repository at the pinned generator revision."""
    import subprocess
    import sys
    if not (folder / "tasks/kv_retrieval.py").exists():
        subprocess.run(["git", "clone", "-q", COURSE, str(folder)], check=True)
    subprocess.run(["git", "-C", str(folder), "checkout", "-q", COURSE_COMMIT], check=True)
    if str(folder.resolve()) not in sys.path:
        sys.path.insert(0, str(folder.resolve()))
    from tasks.kv_retrieval import KVRetrievalTask
    return KVRetrievalTask


@lru_cache(maxsize=1)
def mqar_v1():
    """MQAR v1 train and test shards of length 512 as int64 (tokens, positions, targets).

    Read from datasets/mqar-v1.zip when the repository is at hand. Otherwise (Colab: the
    repository is private) regenerated with the course generator exactly as recall_data.py
    built the archive. Either way the content must match the archive's SHA-256.
    """
    data = {}
    if ARCHIVE.exists():
        with zipfile.ZipFile(ARCHIVE) as z:
            for split, keys in MQAR_V1:
                with np.load(io.BytesIO(z.read(f"data/mqar-v1/{split}-512-{keys}.npz"))) as a:
                    data[split, 512, keys] = tuple(a[k] for k in ("tokens", "positions", "targets"))
    else:
        task_class = course_generator()
        for (split, keys), (seed, _) in MQAR_V1.items():
            task = task_class(1024, 512, keys, seed=seed)
            task.generate_val(0)
            n = EXAMPLES[split]
            x = np.empty((n, 512), np.uint16)
            pos = np.empty((n, keys), np.uint16)
            y = np.empty_like(pos)
            for i in range(n):
                item = task.sample_train(1)[0]
                x[i] = item.prompt
                pos[i] = np.flatnonzero(item.labels >= 0)
                y[i] = item.labels[pos[i]]
            data[split, 512, keys] = (x, pos, y)
    for (split, keys), (_, digest) in MQAR_V1.items():
        arrays = data[split, 512, keys]
        if sha256(*(a.astype(np.uint16) for a in arrays)) != digest:
            raise ValueError(f"MQAR v1 {split}/{keys} does not match the archive")
        data[split, 512, keys] = tuple(a.astype(np.int64) for a in arrays)
    return data


class Block(nn.Module):
    """The repository MQAR block with a shared address projection.

    With order=1 this is `recall_model.Block`: the query is addressed by the current token,
    the key by the previous one and the value by the current one. With order=2 the address
    sums projections of two consecutive tokens, so a two-token key "a b" stored before its value
    matches a query "a b".
    """

    def __init__(self, attention, width=128, order=1):
        super().__init__()
        self.order = order
        self.norm = nn.LayerNorm(width)
        self.address = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(order))
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))
        self.attention = attention

    def forward(self, x):
        u = self.norm(x)
        shifted = [u] + [F.pad(u[:, :-s], (0, 0, s, 0)) for s in range(1, self.order + 1)]
        q = sum(a(shifted[i]) for i, a in enumerate(self.address))
        k = sum(a(shifted[i + 1]) for i, a in enumerate(self.address))
        y = self.attention(q, k, self.value(u))
        x = x + self.out(y)
        return x + self.ff(x)


class HintModel(nn.Module):
    def __init__(self, make_attention, layers=2, width=128, vocab=1024, order=1):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(make_attention(i), width, order) for i in range(layers))
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens, positions):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        row = torch.arange(x.size(0), device=x.device)[:, None]
        return self.classifier(self.norm(x[row, positions]))


def heads(z, h):
    b, t, w = z.shape
    return z.view(b, t, h, w // h).transpose(1, 2)


def merge(y):
    b, h, t, d = y.shape
    return y.transpose(1, 2).reshape(b, t, h * d)


def lr_at(i, steps, peak=1.5e-3, warmup=50):
    """Repository schedule: linear warmup, cosine decay to 25% of the peak."""
    return peak * min((i + 1) / warmup, 1.0) * (0.25 + 0.75 * (1 + math.cos(math.pi * i / steps)) / 2)


def train(model, batch, steps, dev, log=print):
    """AdamW in FP32 with the repository hyperparameters. `batch(i)` returns (tokens, positions, targets)."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    losses = []
    sync(dev)
    start = time.perf_counter()
    for i in range(steps):
        x, pos, y = (torch.as_tensor(a, device=dev, dtype=torch.long) for a in batch(i))
        for group in opt.param_groups:
            group["lr"] = lr_at(i, steps)
        loss = F.cross_entropy(model(x, pos).flatten(0, 1).float(), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite training loss")
            losses.append(dict(step=i + 1, loss=value))
            log(f"  step {i + 1}/{steps}: loss={value:.4f}")
    sync(dev)
    model.eval()
    return dict(train_seconds=time.perf_counter() - start, steps=steps, losses=losses)


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def plt():
    """matplotlib.pyplot with the non-interactive backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    return pyplot


def limit_resources(gpu_fraction=0.6, threads=4):
    """Keep a laptop usable while experiments run.

    Caps this process at `gpu_fraction` of the GPU memory (an over-limit allocation raises a Python
    OutOfMemoryError instead of pushing the display driver into paging), limits CPU threads and,
    on Windows, lowers the process priority.
    """
    import os
    import sys
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    if sys.platform == "win32":
        import ctypes
        below_normal = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
    else:
        os.nice(5)
    return dict(gpu_fraction=gpu_fraction, threads=threads)
