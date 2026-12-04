"""Select, continue and independently test a mostly sparse 27M decoder on FineWeb and PG19."""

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
from dsa_transfer import digest, optimizers
from dsa_transfer import update as dsa_update
from scratch_lm import GPT, TOKENS_PER_STEP, Layer, save
from scratch_scaling import Source, recipe, write_json
from scratch_scaling import update as dense_update
from scratch_scaling_eval import ROOTS, ci, split_hashes

OUT = Path("results/attention-regimes/dsa")
WEIGHTS = Path("runs/attention-regimes/dsa")
PARENTS = {
    name: Path("runs/overnight-scaling") / folder
    for name, folder in [
        ("native", "dsa-base-s723"),
        ("dense", "full-base-s723-dsa-control"),
    ]
}
PROTOCOL = Path("results/overnight/scaling-heldout/protocol.json")
FAMILIES = {
    "native": (),
    "last-8": (8,),
    "periodic-48": (4, 8),
    "periodic-258": (2, 5, 8),
    "late-678": (6, 7, 8),
    "early-147": (1, 4, 7),
}
FINAL = 6720


def dense_with_router(self, x, cos, sin, phase, offset):
    return Layer.forward_dsa(self, x, cos, sin, "dense", offset)


def load_regime(checkpoint, device="cpu", layers=None, wide=False):
    """Restore the recorded full layers as well as weights; accepts standard DSA/full parents."""
    state = (
        checkpoint
        if isinstance(checkpoint, dict)
        else torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    )
    mode = state["mode"]
    base = "dsa" if mode in {"mixed_dsa", "wide_dsa"} else mode
    if layers is None:
        layers = tuple(state.get("dense_layers", ()))
    if layers and (base != "dsa" or not set(layers) <= set(range(1, 9))):
        raise ValueError("invalid dense layers")
    model = GPT(base, "base")
    model.load_state_dict(state["model"])
    for i in layers:
        block = model.blocks[i - 1]
        block.mode = "full"
        block.forward_dsa = MethodType(dense_with_router, block)
    if wide or mode == "wide_dsa":
        from regimes_dsa_wide import install_wide

        install_wide(model)
    return model.to(device).eval()


def pick_end(lo, hi, forbidden, rng):
    # Excluding [old-127,old+127] forbids any overlap of two 128-token target intervals.
    cursor = lo
    spans = []
    for b in sorted(forbidden):
        if b + 127 < cursor:
            continue
        if b - 127 > hi:
            break
        if cursor < b - 127:
            spans.append((cursor, b - 128))
        cursor = max(cursor, b + 128)
    if cursor <= hi:
        spans.append((cursor, hi))
    lengths = [b - a + 1 for a, b in spans]
    if not lengths:
        return None
    n = int(rng.integers(sum(lengths)))
    for (a, b), size in zip(spans, lengths, strict=True):
        if n < size:
            return a + n
        n -= size
    raise AssertionError("sampling over valid spans failed")


def cases(split):
    previous = json.loads(PROTOCOL.read_text())["cases"] if split == "test" else {}
    result = []
    for i, (dom, root) in enumerate(ROOTS.items()):
        ids = np.memmap(root / f"{split}.bin", dtype="<u2", mode="r")
        offs = np.load(root / f"{split}.offsets.npy")
        eligible = np.flatnonzero(np.diff(offs) >= 10241)
        forbid = [
            r["end"]
            for name, suite in previous.items()
            if name.startswith(dom + "_")
            for r in suite
        ]
        rng = np.random.default_rng([585119 if split == "test" else 573118, i])
        docs = sorted(
            eligible.tolist()
            if split == "test"
            else rng.choice(eligible, 12, replace=False).tolist()
        )
        for doc in docs:
            for _ in range(2 if split == "test" else 1):
                end = pick_end(
                    int(offs[doc]) + 10240, int(offs[doc + 1]) - 1, forbid, rng
                )
                if end is None:
                    break
                assert all(abs(end - e) >= 128 for e in forbid)
                forbid.append(end)
                target = ids[end - 127 : end + 1]
                result.append(
                    {
                        "domain": dom,
                        "doc": doc,
                        "end": end,
                        "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
                    }
                )
    return result


def csv_write(name, rows):
    tmp = (OUT / name).with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT / name)


@torch.inference_mode()
def evaluate(model, name, split, panel, lengths):
    model.eval()
    rows = []
    for dom, root in ROOTS.items():
        ids = np.memmap(root / f"{split}.bin", dtype="<u2", mode="r")
        for case in (c for c in panel if c["domain"] == dom):
            end = case["end"]
            tags = ids[end - 127 : end + 1]
            assert hashlib.sha256(tags.tobytes()).hexdigest() == case["target_sha256"]
            labels = torch.from_numpy(np.array(tags, dtype=np.int64)).cuda()
            for t in lengths:
                x = torch.from_numpy(
                    np.array(ids[end - t : end], dtype=np.int64)
                ).cuda()[None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, last=128)[0].float()
                rows.append(
                    dict(
                        arm=name,
                        **case,
                        context=t,
                        targets=len(labels),
                        nll=F.cross_entropy(logits, labels).item(),
                    )
                )
    return rows


def objective(rows):
    total = 0.0
    for d in ROOTS:
        for t, w in [(1024, 0.25), (10240, 0.75)]:
            total += (
                0.5
                * w
                * np.mean(
                    [r["nll"] for r in rows if r["domain"] == d and r["context"] == t]
                )
            )
    return float(total)


def screen():
    panel = cases("val")
    write_json(OUT / "validation-panel.json", panel)
    result = []
    scores = {}
    for name, layers in FAMILIES.items():
        model = load_regime(PARENTS["native"] / "step-006400.pt", "cuda", layers)
        rows = evaluate(model, name, "val", panel, (1024, 10240))
        result += rows
        scores[name] = objective(rows)
        del model
    csv_write("screen-windows.csv", result)
    order = sorted(
        (k for k in scores if k != "native"),
        key=lambda k: (scores[k], len(FAMILIES[k]), FAMILIES[k]),
    )
    write_json(
        OUT / "screen.json",
        {"objectives": scores, "selected": order[:2], "layers": FAMILIES},
    )
    print("Screen", scores, order[:2], flush=True)


def fit(name):
    dense = name == "dense"
    parent = PARENTS["dense" if dense else "native"]
    layers = FAMILIES.get(name, ())
    cfg = json.loads((parent / "config.json").read_text())
    assert (
        cfg["sources"] == split_hashes()
        and cfg["data_seed"] == 19073
        and cfg["microbatch"] == 10
    )
    state = torch.load(
        parent / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    immutable = torch.load(
        parent / "step-006400.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert (
        state["step"] == 6400
        and state["predictions"] == 65_536_000
        and all(
            torch.equal(v, immutable["model"][k]) for k, v in state["model"].items()
        )
    )
    del immutable
    model = load_regime(state, "cuda", layers, wide=name == "wide64")
    model.checkpoint_from_length = cfg["checkpoint_from_length"]
    model.train()
    if dense:
        ps = list(model.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in ps if p.ndim >= 2], "weight_decay": 0.1},
                {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=3e-4,
            betas=(0.9, 0.95),
            fused=True,
        )
        opt.load_state_dict(state["optimizer"])
        opts = [opt]
    else:
        main, router, opt, ropt = optimizers(model)
        opt.load_state_dict(state["optimizer"])
        ropt.load_state_dict(state["router_optimizer"])
        opts = [opt, ropt]
    assert all(int(s["step"]) == 6400 for opt0 in opts[:1] for s in opt0.state.values())
    del state
    src = {d: Source(root, "train", d == "pg19") for d, root in ROOTS.items()}
    batch_hash = hashlib.sha256()
    rows = []
    s0 = time.monotonic()
    for step in range(6401, FINAL + 1):
        dom, t = recipe(step)
        seq, _starts = src[dom].windows(
            t, TOKENS_PER_STEP // t, np.random.default_rng([19073, step])
        )
        batch_hash.update(seq.numpy().astype("<u2").tobytes())
        if dense:
            loss, norm = dense_update(model, opt, seq, 10)
            metrics = {"train_nll": loss, "main_grad_norm": norm}
        else:
            metrics = dsa_update(
                model, main, router, opt, ropt, seq, 10, "sparse", step
            )
        if step == 6401 or step % 32 == 0:
            rows.append(dict(step=step, domain=dom, context=t, **metrics))
    torch.cuda.synchronize()
    elapsed = time.monotonic() - s0
    path = WEIGHTS / (name + ".pt")
    state = {
        "model": model.state_dict(),
        "mode": (
            "wide_dsa"
            if name == "wide64"
            else "full"
            if dense
            else "mixed_dsa"
            if layers
            else "dsa"
        ),
        "scale": "base",
        "dense_layers": layers,
        "step": FINAL,
        "predictions": FINAL * TOKENS_PER_STEP,
        "params": sum(p.numel() for p in model.parameters()),
    }
    save(path, state)
    ref = digest(parent / "step-006400.pt")
    info = {
        "arm": name,
        "params": state["params"],
        "dense_layers": list(range(1, 9)) if dense else layers,
        "extra_predictions": 320 * TOKENS_PER_STEP,
        "total_predictions": state["predictions"],
        "batch_sha256": batch_hash.hexdigest(),
        "parent_sha256": ref,
        "parent_adam_sha256": digest(parent / "last.pt"),
        "checkpoint": str(path),
        "checkpoint_sha256": digest(path),
        "training_seconds": elapsed,
        "progress": rows,
    }
    write_json(OUT / f"train-{name}.json", info)
    print("Trained", name, elapsed, flush=True)


def train_select():
    screen_result = json.loads((OUT / "screen.json").read_text())
    names = ["native", *screen_result["selected"], "dense"]
    hashes = set()
    scores = {}
    allrows = []
    panel = json.loads((OUT / "validation-panel.json").read_text())
    for name in names:
        if not (OUT / f"train-{name}.json").exists():
            fit(name)
        info = json.loads((OUT / f"train-{name}.json").read_text())
        assert digest(Path(info["checkpoint"])) == info["checkpoint_sha256"]
        hashes.add(info["batch_sha256"])
        model = load_regime(Path(info["checkpoint"]), "cuda")
        rows = evaluate(model, name, "val", panel, (1024, 10240))
        scores[name] = objective(rows)
        allrows += rows
        del model
    assert len(hashes) == 1
    winner = min(
        screen_result["selected"],
        key=lambda k: (scores[k], len(FAMILIES[k]), FAMILIES[k]),
    )
    csv_write("continued-validation-windows.csv", allrows)
    write_json(
        OUT / "selection.json",
        {
            "winner": winner,
            "objectives": scores,
            "shared_train_sha256": next(iter(hashes)),
            "dense_layers": FAMILIES[winner],
        },
    )
    print("Selection", winner, scores, flush=True)


def test():
    selection = json.loads((OUT / "selection.json").read_text())
    winner = selection["winner"]
    panel = cases("test")
    write_json(OUT / "test-panel.json", panel)
    rows = []
    scores = {}
    by_arm = {}
    arms = {
        "selected": WEIGHTS / (winner + ".pt"),
        "continued-native": WEIGHTS / "native.pt",
        "continued-dense": WEIGHTS / "dense.pt",
        "original-native": PARENTS["native"] / "step-006400.pt",
        "original-dense": PARENTS["dense"] / "step-006400.pt",
    }
    for arm, path in arms.items():
        model = load_regime(path, "cuda")
        res = evaluate(model, arm, "test", panel, (1024, 2048, 10240))
        del model
        rows += res
        by_arm[arm] = res
        scores[arm] = {}
        for dom in ROOTS:
            scores[arm][dom] = {
                str(t): math.exp(
                    np.mean(
                        [
                            r["nll"]
                            for r in res
                            if r["context"] == t and r["domain"] == dom
                        ]
                    )
                )
                for t in (1024, 2048, 10240)
            }
    csv_write("test-windows.csv", rows)
    paired = {}
    for ref, rr in list(by_arm.items())[1:]:
        paired[ref] = {}
        for dom in ROOTS:
            paired[ref][dom] = {}
            for t in (1024, 2048, 10240):
                a = [
                    r
                    for r in by_arm["selected"]
                    if r["domain"] == dom and r["context"] == t
                ]
                b = [r for r in rr if r["domain"] == dom and r["context"] == t]
                assert [(r["doc"], r["target_sha256"]) for r in a] == [
                    (r["doc"], r["target_sha256"]) for r in b
                ]
                paired[ref][dom][str(t)] = ci(
                    [x["nll"] - y["nll"] for x, y in zip(a, b, strict=True)],
                    [x["doc"] for x in a],
                )
    p = paired["continued-native"]
    success = (
        all(v["10240"]["hi"] < 0 for v in p.values())
        and np.mean([v["1024"]["mean"] for v in p.values()]) < 0.02
    )
    write_json(
        OUT / "test.json",
        {
            "winner": winner,
            "success": bool(success),
            "ppl": scores,
            "paired_nll": paired,
            "model_sha256": {k: digest(v) for k, v in arms.items()},
            "selection_sha256": digest(OUT / "selection.json"),
            "test_panel_sha256": digest(OUT / "test-panel.json"),
            "documents": {
                d: len({c["doc"] for c in panel if c["domain"] == d}) for d in ROOTS
            },
            "windows": {d: sum(c["domain"] == d for c in panel) for d in ROOTS},
        },
    )
    print("Independent test", success, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "train", "test", "all"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    if args.stage in ("screen", "all"):
        screen()
    if args.stage in ("train", "all"):
        train_select()
    if args.stage in ("test", "all"):
        test()
    print("Elapsed", time.monotonic() - start, flush=True)
