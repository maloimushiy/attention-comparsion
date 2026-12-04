"""DSA with a deduplicated recent-48 / learned-top-16 union on each query."""

import csv
import json
import math
import time
from types import MethodType

import numpy as np
import torch
from scratch_lm import rotary
from scratch_scaling import write_json
from scratch_scaling_eval import ROOTS, ci

from overnight import dsa_attention
from overnight.dsa_selector import tiled_select


def global_positions(q, k, g):
    if q.is_cuda and q.dtype == torch.bfloat16:
        return tiled_select(q, k, g, recent=0)
    t = q.shape[1]
    p = torch.arange(t, device=q.device)
    parts = []
    for query in p.split(64):
        scores = (q[:, query].transpose(1, 2) @ k.transpose(-1, -2)[:, None]).relu()
        scores = (scores * g[:, query].transpose(1, 2)[..., None]).sum(1).float()
        scores = scores.masked_fill(p[None, :] > query[:, None], -torch.inf)
        idx = (t - 1 - scores.flip(-1).argsort(descending=True, stable=True))[
            ..., : min(t, 16)
        ]
        parts.append(idx.masked_fill(idx > query[None, :, None], -1))
    return torch.cat(parts, dim=1).int()


def union_positions(top):
    b, t, _ = top.shape
    p = torch.arange(t, device=top.device, dtype=torch.int32)
    recent = (p[:, None] - torch.arange(48, device=p.device, dtype=p.dtype)).clamp_min(
        -1
    )
    extra = top.masked_fill(top >= p[None, :, None] - 47, -1)
    return torch.cat((recent.expand(b, -1, -1), extra), dim=-1).int()


def wide_forward(self, x, cos, sin, phase, offset):
    b, t, d = x.shape
    u = self.ln1(x)
    q, k, v = (
        self.qkv(u).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
    )
    q, k = rotary(q, cos, sin), rotary(k, cos, sin)
    iq, ik, gate = self.indexer.project(u.detach(), cos, sin)
    if phase not in (None, "sparse"):
        raise ValueError("the wide continuation uses sparse LM attention")
    aux = u.new_zeros((), dtype=torch.float32)
    if phase is not None:
        stride = max(1, (t + 31) // 32)
        pos = torch.arange(t, device=x.device)
        rr = pos[offset % stride :: stride]
        bad = pos[None, :] > rr[:, None]
        with torch.no_grad():
            target = (
                ((q[:, :, rr] @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5)
                .float()
                .masked_fill(bad, -torch.inf)
                .softmax(-1)
                .mean(1)
            )
        scores = (iq[:, rr].transpose(1, 2) @ ik.transpose(-2, -1)[:, None]).relu()
        scores = (scores * gate[:, rr].transpose(1, 2)[..., None]).sum(1).float()
        aux = -(target * scores.masked_fill(bad, -1e9).log_softmax(-1)).sum(-1).mean()
    with torch.no_grad():
        indices = union_positions(
            global_positions(iq.detach(), ik.detach(), gate.detach())
        )
    counts = getattr(self, "route_counts", None)
    if counts is not None:
        n = indices.ge(0).sum(-1)
        tail = n[:, -128:]
        available = torch.arange(t - tail.shape[1] + 1, t + 1, device=x.device)
        stats = torch.stack(
            (
                n.sum(),
                n.new_tensor(n.numel()),
                tail.sum(),
                tail.new_tensor(tail.numel()),
                (tail.double() / available).sum(),
            )
        )
        counts[t] = counts.get(t, 0) + stats
    y = dsa_attention.sparse(q, k, v, indices)
    x = x + self.out(y.transpose(1, 2).reshape_as(x))
    return x + self.mlp(self.ln2(x)), aux


def install_wide(model):
    for layer in model.blocks:
        layer.forward_dsa = MethodType(wide_forward, layer)
    return model


def benchmark(arms):
    from regimes_dsa import OUT, load_regime

    rows = []
    for name, path in arms.items():
        model = load_regime(path, "cuda")
        for length in (1024, 2048, 10240):
            ids = torch.randint(
                4096,
                (1, length),
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(51951 + length),
            )
            times = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(12):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    model(ids, last=128)
                    torch.cuda.synchronize()
                    if i >= 3:
                        times.append((time.perf_counter() - start) * 1000)
            rows.append(
                {
                    "arm": name,
                    "context": length,
                    "batch": 1,
                    "warmup": 3,
                    "measured": 9,
                    "median_ms": float(np.median(times)),
                    "p10_ms": float(np.percentile(times, 10)),
                    "p90_ms": float(np.percentile(times, 90)),
                    "samples_ms": times,
                }
            )
        del model
    write_json(
        OUT / "prefill.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "method": "End-to-end prefill, final 128 LM logits, BF16, synchronized wall clock.",
            "rows": rows,
        },
    )


def check_union_and_gradient():
    from regimes_dsa import OUT

    from overnight.dsa_grad import SparseRead
    from overnight.dsa_long import selected_attention

    torch.manual_seed(59113)
    t = 127
    pos = torch.arange(t, device="cuda")
    score = torch.randn(1, t, t, device="cuda").masked_fill(
        pos[None, :] > pos[:, None], -torch.inf
    )
    top = score.topk(16).indices.int()
    top = top.masked_fill(top > pos[None, :, None], -1)
    idx = union_positions(top)
    for i, row in enumerate(idx[0].tolist()):
        selected = [x for x in row if x >= 0]
        expected = set(range(max(0, i - 47), i + 1)) | {
            x for x in top[0, i].tolist() if x >= 0
        }
        assert len(selected) == len(set(selected)) and set(selected) == expected
    q, k, v = [
        torch.randn(
            1, 2, t, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for _ in range(3)
    ]
    y = SparseRead.apply(q, k, v, idx)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (q, k, v), dy)
    qf, kf, vf = [e.detach().float().requires_grad_() for e in (q, k, v)]
    ref, _ = selected_attention(qf, kf, vf, idx)
    refgrads = torch.autograd.grad(ref, (qf, kf, vf), dy.float())
    errors = []
    for a, b in zip((y, *grads), (ref, *refgrads), strict=True):
        torch.testing.assert_close(a.float(), b, rtol=0.015, atol=0.04)
        errors.append(float((a.float() - b).abs().max().detach()))
    write_json(
        OUT / "wide-smoke.json",
        {
            "seed": 59113,
            "shape": [1, 2, t, 64],
            "selection_width": 64,
            "causal_and_unique": True,
            "forward_dq_dk_dv_max_abs": errors,
            "reference": "PyTorch FP32 gather and autograd",
        },
    )


def run():
    from regimes_dsa import (
        OUT,
        WEIGHTS,
        csv_write,
        digest,
        evaluate,
        fit,
        load_regime,
        objective,
    )

    name = "wide64"
    check_union_and_gradient()
    if not (OUT / f"train-{name}.json").exists():
        fit(name)
    info = json.loads((OUT / f"train-{name}.json").read_text())
    native = json.loads((OUT / "train-native.json").read_text())
    assert info["batch_sha256"] == native["batch_sha256"]
    assert digest(WEIGHTS / f"{name}.pt") == info["checkpoint_sha256"]
    model = load_regime(WEIGHTS / f"{name}.pt", "cuda")
    vp = json.loads((OUT / "validation-panel.json").read_text())
    val = evaluate(model, name, "val", vp, (1024, 10240))
    csv_write("wide-validation-windows.csv", val)
    write_json(
        OUT / "wide-validation.json",
        {"objective": objective(val), "selection": "fixed secondary candidate"},
    )
    for layer in model.blocks:
        layer.route_counts = {}
    panel = json.loads((OUT / "test-panel.json").read_text())
    res = evaluate(model, name, "test", panel, (1024, 2048, 10240))
    csv_write("wide-test-windows.csv", res)
    counts = {}
    for t in (1024, 2048, 10240):
        total = sum(layer.route_counts[t] for layer in model.blocks).tolist()
        counts[t] = {
            "mean_all_queries": total[0] / total[1],
            "mean_last128": total[2] / total[3],
            "fraction_of_causal_positions_last128": total[4] / total[3],
            "queries_across_layers": int(total[1]),
        }
    del model
    with (OUT / "test-windows.csv").open() as f:
        refs = list(csv.DictReader(f))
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
            for ctrl in [
                "continued-native",
                "continued-dense",
                "original-native",
                "original-dense",
                "selected",
            ]:
                rows = [
                    r
                    for r in refs
                    if r["arm"] == ctrl
                    and r["domain"] == dom
                    and int(r["context"]) == t
                ]
                assert len(rows) == len(target)
                paired[dom][t][ctrl] = ci(
                    [target[r["target_sha256"]]["nll"] - float(r["nll"]) for r in rows],
                    [int(r["doc"]) for r in rows],
                )
    write_json(
        OUT / "wide-test.json",
        {
            "ppl": scores,
            "paired_nll": paired,
            "actual_key_counts": counts,
            "success": all(
                paired[d][10240]["continued-native"]["hi"] < 0 for d in ROOTS
            ),
            "checkpoint_sha256": info["checkpoint_sha256"],
        },
    )
    winner = json.loads((OUT / "selection.json").read_text())["winner"]
    benchmark({a: WEIGHTS / f"{a}.pt" for a in ("native", "dense", winner, name)})


if __name__ == "__main__":
    run()
