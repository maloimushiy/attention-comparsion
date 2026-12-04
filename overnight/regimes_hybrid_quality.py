"""Select a local window for two heads while six sharp-linear heads keep their recurrence."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from regimes_dsa import digest, evaluate, load_regime, objective, pick_end
from scratch_cache import qkv, residual
from scratch_lm import GPT, TOKENS_PER_STEP, prefix_attention, save
from scratch_scaling import Source, recipe, update, write_json
from scratch_scaling_eval import ROOTS, ci, split_hashes

from recall_model import window_attention

OUT = Path("results/attention-regimes/hybrid-quality")
RUN = Path("runs/attention-regimes/hybrid-quality")
PARENT = Path("runs/overnight-scaling/hybrid-base-s723")
DSA = Path("results/attention-regimes/dsa")
DENSE = Path("runs/attention-regimes/dsa/dense.pt")
FINAL = 6720


def local_linear(self, x, cos, sin):
    q, k, v = qkv(self, x, cos, sin)
    h = self.heads // 4
    local = window_attention(q[:, :h], k[:, :h], v[:, :h], window=self.local_window)
    t = x.size(1)
    padding = (-t) % 64
    linear_qkv = [
        F.pad(y[:, h:], (0, 0, 0, padding)) if padding else y[:, h:] for y in (q, k, v)
    ]
    if self.half_life is None:
        linear = prefix_attention(*linear_qkv)[:, :, :t]
    else:
        from regimes_hybrid_quality_decay import decayed_prefix

        linear = decayed_prefix(*linear_qkv, half_life=self.half_life)[:, :, :t]
    return residual(self, x, torch.cat((local, linear), dim=1))


def load_windowed(checkpoint, device="cpu", width=None, half_life=None):
    """Restore the window from this checkpoint for uncached forward/backward and generation."""
    state = (
        checkpoint
        if isinstance(checkpoint, dict)
        else torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    )
    if state["mode"] not in ("hybrid", "windowed_hybrid"):
        raise ValueError("expected a hybrid checkpoint")
    saved_width = state.get("local_window", 64)
    stored_decay = state.get("memory_half_life")
    if half_life is None:
        half_life = stored_decay
    if half_life not in (None, 1024) or (
        stored_decay is not None and half_life != stored_decay
    ):
        raise ValueError("unsupported or inconsistent checkpoint decay")
    width = saved_width if width is None else width
    if width not in (64, 128, 256, 512):
        raise ValueError("unsupported local width")
    model = GPT("hybrid", "base")
    weights = state["model"]
    if "local_window_tokens" in weights:
        if int(weights["local_window_tokens"]) != saved_width or width != saved_width:
            raise ValueError("checkpoint local window differs")
        model.register_buffer("local_window_tokens", torch.tensor(width))
        model.load_state_dict(weights)
    else:
        model.load_state_dict(weights)
        model.register_buffer("local_window_tokens", torch.tensor(width))
    model.mode = "windowed_hybrid"
    for layer in model.blocks:
        layer.half_life = half_life
        layer.local_window = width
        layer.forward = MethodType(local_linear, layer)
    return model.to(device).eval()


def panel(split):
    result = []
    past = json.loads(
        (
            DSA / ("validation-panel.json" if split == "val" else "test-panel.json")
        ).read_text()
    )
    previous = (
        json.loads(Path("results/overnight/scaling-heldout/protocol.json").read_text())[
            "cases"
        ]
        if split == "test"
        else {}
    )
    for i, (dom, root) in enumerate(ROOTS.items()):
        data = np.memmap(root / f"{split}.bin", dtype="<u2", mode="r")
        off = np.load(root / f"{split}.offsets.npy")
        eligible = np.flatnonzero(np.diff(off) >= 10241)
        rules = [c["end"] for c in past if c["domain"] == dom] + [
            r["end"]
            for k, rr in previous.items()
            if k.startswith(dom + "_")
            for r in rr
        ]
        rng = np.random.default_rng([941321 if split == "val" else 958123, i])
        docs = sorted(
            rng.choice(eligible, 12, replace=False).tolist()
            if split == "val"
            else eligible.tolist()
        )
        for doc in docs:
            for _ in range(1 if split == "val" else 2):
                end = pick_end(int(off[doc]) + 10240, int(off[doc + 1]) - 1, rules, rng)
                if end is None:
                    break
                assert all(abs(end - e) >= 128 for e in rules)
                rules.append(end)
                result.append(
                    {
                        "domain": dom,
                        "doc": doc,
                        "end": end,
                        "target_sha256": hashlib.sha256(
                            data[end - 127 : end + 1].tobytes()
                        ).hexdigest(),
                    }
                )
    return result


def save_csv(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def smoke():
    path = PARENT / "step-006400.pt"
    orig = load_regime(path, "cuda")
    m = load_windowed(path, "cuda", 64)
    gen = torch.Generator(device="cuda").manual_seed(91561)
    x = torch.randint(4096, (2, 192), generator=gen, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = (orig(x) - m(x)).abs().max().item()
        assert delta == 0
    rows = []
    for width in (64, 128, 256, 512):
        t = width + 73
        q, k, v = [
            torch.randn(1, 2, t, 16, device="cuda", generator=gen) for _ in range(3)
        ]
        pos = torch.arange(t, device="cuda")
        lag = pos[:, None] - pos[None, :]
        mask = (lag >= 0) & (lag < width)
        reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = window_attention(q, k, v, width)
        torch.testing.assert_close(y, reference, atol=5e-6, rtol=3e-5)
        m = load_windowed(path, "cuda", width)
        x2 = x.clone()
        x2[:, 91:] = (x2[:, 91:] + 519) % 4096
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = m(x)
            b = m(x2)
        causal = (a[:, :91] - b[:, :91]).abs().max().item()
        assert causal == 0
        rows.append(
            {
                "width": width,
                "masked_reference_max_abs": (y - reference).abs().max().item(),
                "causal_prefix_max_abs": causal,
            }
        )
    write_json(
        OUT / "smoke.json",
        {"native_original_max_abs": delta, "policies": rows, "seed": 91561},
    )


def fit(width, half_life=None):
    tag = f"w{width}" if half_life is None else f"decay{half_life}"
    cfg = json.loads((PARENT / "config.json").read_text())
    assert (
        cfg["sources"] == split_hashes()
        and cfg["data_seed"] == 19073
        and cfg["microbatch"] == 5
    )
    state = torch.load(
        PARENT / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    immutable = torch.load(
        PARENT / "step-006400.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert (
        state["step"] == 6400
        and state["predictions"] == 65_536_000
        and all(
            torch.equal(v, immutable["model"][k]) for k, v in state["model"].items()
        )
    )
    del immutable
    model = load_windowed(state, "cuda", width, half_life)
    model.train()
    model.checkpoint_from_length = cfg["checkpoint_from_length"]
    ps = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in ps if p.ndim >= 2], "weight_decay": 0.1},
            {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=3e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    optimizer.load_state_dict(state["optimizer"])
    assert all(int(slot["step"]) == 6400 for slot in optimizer.state.values())
    del state
    src = {d: Source(root, "train", d == "pg19") for d, root in ROOTS.items()}
    h = hashlib.sha256()
    s0 = time.monotonic()
    metrics = []
    for step in range(6401, FINAL + 1):
        dom, t = recipe(step)
        seq, _ = src[dom].windows(
            t, TOKENS_PER_STEP // t, np.random.default_rng([19073, step])
        )
        h.update(seq.numpy().astype("<u2").tobytes())
        loss, norm = update(model, optimizer, seq, cfg["microbatch"])
        if step == 6401 or step % 32 == 0:
            metrics.append(
                {
                    "step": step,
                    "domain": dom,
                    "context": t,
                    "train_nll": loss,
                    "grad_norm": norm,
                }
            )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - s0
    path = RUN / f"{tag}.pt"
    state = {
        "mode": "windowed_hybrid",
        "model": model.state_dict(),
        "scale": "base",
        "params": sum(p.numel() for p in ps),
        "local_window": width,
        "memory_half_life": half_life,
        "step": FINAL,
        "predictions": FINAL * TOKENS_PER_STEP,
    }
    save(path, state)
    val = {
        "local_window": width,
        "memory_half_life": half_life,
        "params": state["params"],
        "parent_weights_sha256": digest(PARENT / "step-006400.pt"),
        "parent_adam_sha256": digest(PARENT / "last.pt"),
        "checkpoint": str(path),
        "checkpoint_sha256": digest(path),
        "batch_sha256": h.hexdigest(),
        "additional_predictions": 320 * TOKENS_PER_STEP,
        "predictions": state["predictions"],
        "training_seconds": elapsed,
        "progress": metrics,
    }
    write_json(OUT / f"train-{tag}.json", val)
    print("trained", width, elapsed, flush=True)


def choose():
    vp = panel("val")
    write_json(OUT / "validation-panel.json", vp)
    rows = []
    initial = {}
    for w in (64, 128, 256, 512):
        m = load_windowed(PARENT / "step-006400.pt", "cuda", w)
        r = evaluate(m, f"w{w}", "val", vp, (1024, 10240))
        rows += r
        initial[w] = objective(r)
        del m
    chosen = sorted((128, 256, 512), key=lambda w: (initial[w], w))[:2]
    write_json(OUT / "screen.json", {"objectives": initial, "continued": chosen})
    save_csv("screen-windows.csv", rows)
    print("screen", initial, chosen, flush=True)
    rows = []
    scores = {}
    hashes = set()
    for w in [64, *chosen]:
        if not (OUT / f"train-w{w}.json").exists():
            fit(w)
        info = json.loads((OUT / f"train-w{w}.json").read_text())
        assert info["checkpoint_sha256"] == digest(Path(info["checkpoint"]))
        hashes.add(info["batch_sha256"])
        m = load_windowed(Path(info["checkpoint"]), "cuda")
        r = evaluate(m, f"w{w}", "val", vp, (1024, 10240))
        rows += r
        scores[w] = objective(r)
        del m
    assert hashes == {
        json.loads((DSA / "train-dense.json").read_text())["batch_sha256"]
    }
    winner = min(chosen, key=lambda w: (scores[w], w))
    save_csv("continued-validation-windows.csv", rows)
    write_json(
        OUT / "selection.json",
        {"winner": winner, "objectives": scores, "batch_sha256": next(iter(hashes))},
    )
    print("selection", winner, scores, flush=True)


def test():
    sel = json.loads((OUT / "selection.json").read_text())
    width = sel["winner"]
    tp = panel("test")
    write_json(OUT / "test-panel.json", tp)
    arms = {
        "winner": RUN / f"w{width}.pt",
        "continued-native": RUN / "w64.pt",
        "original-native": PARENT / "step-006400.pt",
        "dense-reference": DENSE,
    }
    data = {}
    scores = {}
    times = []
    for arm, path in arms.items():
        m = (
            load_regime(path, "cuda")
            if arm == "dense-reference"
            else load_windowed(path, "cuda")
        )
        res = evaluate(m, arm, "test", tp, (1024, 2048, 10240))
        data[arm] = res
        scores[arm] = {
            d: {
                t: math.exp(
                    np.mean(
                        [
                            r["nll"]
                            for r in res
                            if r["context"] == t and r["domain"] == d
                        ]
                    )
                )
                for t in (1024, 2048, 10240)
            }
            for d in ROOTS
        }
        if arm != "original-native":
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for t in (1024, 2048, 10240):
                    seq = torch.randint(
                        4096,
                        (1, t),
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(51951 + t),
                    )
                    ls = []
                    for i in range(12):
                        torch.cuda.synchronize()
                        s = time.perf_counter()
                        m(seq, last=128)
                        torch.cuda.synchronize()
                        if i >= 3:
                            ls.append((time.perf_counter() - s) * 1000)
                    times.append(
                        {
                            "arm": arm,
                            "context": t,
                            "batch": 1,
                            "warmup": 3,
                            "samples_ms": ls,
                            "median_ms": float(np.median(ls)),
                        }
                    )
        del m
    save_csv(
        "test-windows.csv", [row for arm_rows in data.values() for row in arm_rows]
    )
    paired = {}
    for ctrl in list(arms)[1:]:
        paired[ctrl] = {}
        for d in ROOTS:
            paired[ctrl][d] = {}
            for t in (1024, 2048, 10240):
                a = [
                    r for r in data["winner"] if r["domain"] == d and r["context"] == t
                ]
                b = [r for r in data[ctrl] if r["domain"] == d and r["context"] == t]
                assert [r["target_sha256"] for r in a] == [
                    r["target_sha256"] for r in b
                ]
                paired[ctrl][d][t] = ci(
                    [x["nll"] - y["nll"] for x, y in zip(a, b, strict=True)],
                    [x["doc"] for x in a],
                )
    p = paired["continued-native"]
    success = (
        all(s[10240]["hi"] < 0 for s in p.values())
        and np.mean([s[1024]["mean"] for s in p.values()]) < 0.02
    )
    write_json(
        OUT / "prefill.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "method": "End-to-end prefill, BF16, last 128 logits, synchronized wall clock.",
            "rows": times,
        },
    )
    write_json(
        OUT / "test.json",
        {
            "winner": width,
            "success": bool(success),
            "ppl": scores,
            "paired_nll": paired,
            "model_sha256": {k: digest(v) for k, v in arms.items()},
            "selection_sha256": digest(OUT / "selection.json"),
            "test_panel_sha256": digest(OUT / "test-panel.json"),
            "documents": {
                d: len({c["doc"] for c in tp if c["domain"] == d}) for d in ROOTS
            },
            "windows": {d: sum(c["domain"] == d for c in tp) for d in ROOTS},
        },
    )
    print("test", success, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "choose", "test"])
    a = ap.parse_args()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    RUN.mkdir(exist_ok=True, parents=True)
    if a.stage in ("all", "choose"):
        smoke()
        choose()
    if a.stage in ("all", "test"):
        test()
    print("elapsed", time.monotonic() - start, flush=True)
