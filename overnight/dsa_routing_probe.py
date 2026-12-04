"""Measure learned DSA mass against the exact constrained oracle on matched validation suffixes."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from scratch_lm import load_gpt, rotary
from scratch_scaling_eval import ROOTS
from overnight.dsa_selector import tiled_select

RESULT = Path("results/overnight/scaling-heldout")


def cases():
    chosen = []
    for i, (name, root) in enumerate(ROOTS.items()):
        off = np.load(root / "val.offsets.npy")
        eligible = np.flatnonzero(np.diff(off) >= 10241)
        rng = np.random.default_rng([47211, i])
        for doc in sorted(
            rng.choice(eligible, size=min(4, len(eligible)), replace=False).tolist()
        ):
            end = int(rng.integers(off[doc] + 10240, off[doc + 1]))
            chosen.append((name, doc, end))
    return chosen


@torch.inference_mode()
def run(path):
    model = load_gpt(path, "cuda")
    if model.mode != "dsa":
        raise ValueError("the routing probe requires a DSA checkpoint")
    arrays = {
        name: np.memmap(root / "val.bin", dtype="<u2", mode="r")
        for name, root in ROOTS.items()
    }
    plan = cases()
    rows = []
    start = time.monotonic()
    for name, doc, end in plan:
        for t in (1024, 10240):
            ids = torch.from_numpy(
                np.array(arrays[name][end - t : end], dtype=np.int64)
            ).cuda()[None, :]
            pos = torch.arange(t, device="cuda")
            query = pos[-128::4]
            lag = query[:, None] - pos[None, :]
            local = (lag >= 0) & (lag < 8)
            hooks = []
            for depth, block in enumerate(model.blocks, 1):

                def inspect(layer, args, depth=depth):
                    x, cos, sin = args
                    u = layer.ln1(x)
                    q, k, _ = (
                        layer.qkv(u)
                        .reshape(1, t, 3, layer.heads, -1)
                        .permute(2, 0, 3, 1, 4)
                    )
                    q, k = rotary(q, cos, sin)[:, :, query], rotary(k, cos, sin)
                    logits = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
                    target = (
                        logits.float()
                        .masked_fill(lag < 0, -torch.inf)
                        .softmax(-1)
                        .mean(1)[0]
                    )
                    iq, ik, gate = layer.indexer.project(u, cos, sin)
                    selected = tiled_select(iq, ik, gate, recent=8)[0, query].long()
                    assert (selected >= 0).all() and (selected <= query[:, None]).all()
                    mass = target.gather(-1, selected).sum(-1)
                    local_mass = (target * local).sum(-1)
                    extra, ideal = target.masked_fill(local, -torch.inf).topk(8)
                    bound = local_mass + extra.sum(-1)
                    oracle = target.topk(16).values.sum(-1)
                    matches = (
                        (selected[:, :, None] == ideal[:, None, :])
                        .any(1)
                        .float()
                        .mean(-1)
                    )
                    if (mass > bound + 1e-5).any():
                        raise AssertionError("selected mass exceeds constrained oracle")
                    vals = torch.stack(
                        [
                            a.mean()
                            for a in (
                                mass,
                                bound,
                                oracle,
                                local_mass,
                                mass / bound,
                                matches,
                            )
                        ]
                    ).tolist()
                    rows.append(
                        dict(
                            domain=name,
                            doc=doc,
                            end=end,
                            context=t,
                            layer=depth,
                            queries=len(query),
                            retained_mass=vals[0],
                            constrained_oracle_mass=vals[1],
                            global_oracle_mass=vals[2],
                            recent_mass=vals[3],
                            retained_over_constrained=vals[4],
                            nonlocal_overlap=vals[5],
                        )
                    )

                hooks.append(block.register_forward_pre_hook(inspect))
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(ids, last=1)
            finally:
                for hook in hooks:
                    hook.remove()
    dest = RESULT / path.parent.name
    dest.mkdir(exist_ok=True, parents=True)
    label = "routing-mass" if path.stem == "step-006400" else f"routing-mass-{path.stem}"
    with (dest / f"{label}-windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for name in ROOTS:
        for t in (1024, 10240):
            subset = [r for r in rows if r["domain"] == name and r["context"] == t]
            if not subset:
                continue
            summary.append(
                dict(
                    domain=name,
                    context=t,
                    documents=len({r["doc"] for r in subset}),
                    queries_per_layer=sum(
                        r["queries"] for r in subset if r["layer"] == 1
                    ),
                    layers=len(model.blocks),
                    **{
                        k: float(np.mean([r[k] for r in subset]))
                        for k in (
                            "retained_mass",
                            "constrained_oracle_mass",
                            "global_oracle_mass",
                            "recent_mass",
                            "retained_over_constrained",
                            "nonlocal_overlap",
                        )
                    },
                )
            )
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(
        checkpoint=str(path),
        checkpoint_sha256=sha,
        split="validation",
        cases=plan,
        query_offsets=list(range(-128, 0, 4)),
        summary=summary,
        seconds=time.monotonic() - start,
    )
    out = dest / f"{label}.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(out)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    run(p.parse_args().checkpoint)
