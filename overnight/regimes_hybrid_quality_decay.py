"""Test a fixed 1,024-token half-life for the six sharp-linear heads of the 27M hybrid."""

import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from regimes_dsa import digest, evaluate, objective
from regimes_hybrid_quality import OUT, PARENT, RUN, fit, load_windowed, save_csv
from scratch_scaling import write_json
from scratch_scaling_eval import ROOTS, ci


def decayed_prefix(q, k, v, half_life=1024, chunk=64):
    """Normalize the same positive Q/K features, weighting writes by 2**(-age/half_life)."""
    b, h, t, d = q.shape
    if t % chunk or half_life != 1024:
        raise ValueError("64-aligned input and a 1024-token half-life are required")

    def feature(x):
        return (
            (F.normalize(x.float(), dim=-1) * (4 * math.sqrt(d)))
            .softmax(-1)
            .to(v.dtype)
            .reshape(b, h, -1, chunk, d)
        )

    q, k = feature(q), feature(k)
    v = v.reshape_as(q)
    p = torch.arange(chunk, device=q.device)
    lag = p[:, None] - p[None, :]
    local_decay = torch.exp2(-lag.clamp_min(0).float() / half_life).tril().to(q.dtype)
    local = (q @ k.transpose(-1, -2)) * local_decay
    weights = torch.exp2(-(chunk - 1 - p).float() / half_life).to(k.dtype)
    weighted = k * weights[:, None]
    # Append a unit value to accumulate normalization in the same recurrent state.
    writes = weighted.transpose(-1, -2) @ F.pad(v, (0, 1), value=1.0)
    age = torch.exp2(-(p + 1).float() / half_life)
    carry = torch.zeros_like(writes[:, :, :1], dtype=torch.float32)
    prefixes = []
    # Reset rescaling every 32 chunks so arbitrarily long inputs cannot overflow 1/decay.
    for tape in writes.float().split(32, dim=2):
        n = tape.shape[2]
        powers = torch.exp2(
            -chunk * torch.arange(n, device=q.device).float() / half_life
        )[None, None, :, None, None]
        at_end = (tape / powers).cumsum(2) * powers + carry * (
            powers * (2 ** (-chunk / half_life))
        )
        prefixes.append(torch.cat((carry, at_end[:, :, :-1]), dim=2))
        carry = at_end[:, :, -1:]
    prefix = torch.cat(prefixes, dim=2).to(v.dtype)
    historical = (q @ prefix).float() * age[:, None]
    numerator = (local @ v).float() + historical[..., :-1]
    denominator = local.float().sum(-1, keepdim=True) + historical[..., -1:]
    return (numerator / denominator.clamp_min(1e-8)).to(v.dtype).reshape(b, h, t, d)


def check():
    torch.manual_seed(7742)
    rows = []
    for t in (64, 192, 2176):
        x = [
            torch.randn(1, 1, t, 16, device="cuda", requires_grad=True)
            for _ in range(3)
        ]
        q, k, v = x
        f = lambda a: (F.normalize(a, dim=-1) * (4 * math.sqrt(16))).softmax(-1)
        idx = torch.arange(t, device="cuda")
        lag = idx[:, None] - idx[None, :]
        weights = (f(q) @ f(k).transpose(-1, -2)) * torch.exp2(
            -lag.clamp_min(0).float() / 1024
        ).tril()
        ref = (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        y = decayed_prefix(q, k, v)
        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, x, dy)
        rg = torch.autograd.grad(ref, x, dy)
        err = []
        for a, b in zip((y, *grads), (ref, *rg), strict=True):
            torch.testing.assert_close(a, b, rtol=4e-4, atol=2e-5)
            err.append(float((a - b).abs().max().detach()))
        rows.append({"length": t, "forward_dq_dk_dv_max_abs": err})
    write_json(
        OUT / "decay-smoke.json",
        {
            "seed": 7742,
            "device": "cuda",
            "dtype": "float32",
            "reference": "Explicit normalized positive-feature causal attention with exponential distance weights",
            "rows": rows,
        },
    )


def run():
    check()
    tag = "decay1024"
    info_path = OUT / f"train-{tag}.json"
    vp = json.loads((OUT / "validation-panel.json").read_text())
    m = load_windowed(PARENT / "step-006400.pt", "cuda", 64, 1024)
    cold = evaluate(m, tag, "val", vp, (1024, 10240))
    del m
    if not info_path.exists():
        fit(64, half_life=1024)
    info = json.loads(info_path.read_text())
    native = json.loads((OUT / "train-w64.json").read_text())
    assert info["batch_sha256"] == native["batch_sha256"] and info[
        "checkpoint_sha256"
    ] == digest(RUN / f"{tag}.pt")
    m = load_windowed(RUN / f"{tag}.pt", "cuda")
    val = evaluate(m, tag, "val", vp, (1024, 10240))
    save_csv("decay-validation-windows.csv", val)
    write_json(
        OUT / "decay-validation.json",
        {
            "cold": objective(cold),
            "continued": objective(val),
            "selection": "fixed before primary test",
        },
    )
    tp = json.loads((OUT / "test-panel.json").read_text())
    res = evaluate(m, tag, "test", tp, (1024, 2048, 10240))
    save_csv("decay-test-windows.csv", res)
    ref = list(csv.DictReader((OUT / "test-windows.csv").open()))
    paired = {}
    scores = {}
    for dom in ROOTS:
        paired[dom] = {}
        scores[dom] = {}
        for t in (1024, 2048, 10240):
            target = {
                r["target_sha256"]: r
                for r in res
                if r["context"] == t and r["domain"] == dom
            }
            scores[dom][t] = math.exp(np.mean([r["nll"] for r in target.values()]))
            paired[dom][t] = {}
            for ctrl in (
                "continued-native",
                "winner",
                "original-native",
                "dense-reference",
            ):
                rows = [
                    r
                    for r in ref
                    if r["domain"] == dom
                    and int(r["context"]) == t
                    and r["arm"] == ctrl
                ]
                assert len(rows) == len(target)
                paired[dom][t][ctrl] = ci(
                    [target[r["target_sha256"]]["nll"] - float(r["nll"]) for r in rows],
                    [int(r["doc"]) for r in rows],
                )
    write_json(
        OUT / "decay-test.json",
        {
            "ppl": scores,
            "paired_nll": paired,
            "success": all(
                paired[d][10240]["continued-native"]["hi"] < 0 for d in ROOTS
            ),
            "checkpoint_sha256": info["checkpoint_sha256"],
        },
    )
    times = []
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
                    "arm": tag,
                    "context": t,
                    "batch": 1,
                    "warmup": 3,
                    "samples_ms": ls,
                    "median_ms": float(np.median(ls)),
                }
            )
    write_json(
        OUT / "decay-prefill.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "method": "Uncached full-model BF16 prefill, final 128 logits",
            "rows": times,
        },
    )


if __name__ == "__main__":
    run()
