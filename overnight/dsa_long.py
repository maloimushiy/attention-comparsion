"""Fit and evaluate the Shakespeare DSA at a true context of 10,240 characters."""

import argparse
import json
import math
import time
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from overnight.dsa import RESULT, RUNS, save_table, sha
from text_lm import CharLM, DIGEST, corpus, windows

LENGTH = 10240


def selected_attention(q, k, v, indices):
    """Autograd reference for sparse attention. Each row has at least one valid key."""
    b, heads, t, d = q.shape
    row = torch.arange(b, device=q.device)[:, None, None]
    idx = indices.long().clamp_min(0)
    keys = k.transpose(1, 2)[row, idx]
    values = v.transpose(1, 2)[row, idx]
    query = q.transpose(1, 2)[:, :, None]
    score = ((query.float() * keys.float()).sum(-1) * d**-0.5).masked_fill(
        indices[:, :, :, None] < 0, -torch.inf
    )
    prob = score.softmax(2)
    y = (prob[:, :, :, :, None] * values).sum(2).transpose(1, 2).to(v.dtype)
    return y, prob.detach().mean(-1)


def sparse_forward(self, x, warm=False):
    from overnight.dsa_selector import tiled_select
    from sparse_read import sparse_read

    u, _, q, k, v = self.project(x)
    b, t, _ = u.shape
    u = u.detach()
    iq = self.index_query(u).reshape(b, t, 2, 16)
    ik, g = self.index_key(u), self.gate(u)
    with torch.no_grad():
        idx = tiled_select(iq, ik, g, recent=self.recent)
    if not self.training:
        return self.finish(x, sparse_read(q, k, v, idx)), x.new_zeros(())
    y, target = selected_attention(q, k, v, idx)
    row = torch.arange(b, device=x.device)[:, None, None]
    keys = ik[row, idx.long().clamp_min(0)]
    sim = (iq[:, :, None].float() * keys[:, :, :, None].float()).sum(-1).relu()
    scores = (sim * g[:, :, None].float()).sum(-1).masked_fill(idx < 0, -1e9)
    aux = -(target * scores.log_softmax(-1)).sum(-1).mean()
    return self.finish(x, y), aux


def check_gradient():
    torch.manual_seed(249)
    q, k, v = [
        torch.randn(2, 2, 19, 8, device="cuda", requires_grad=True) for _ in range(3)
    ]
    p = torch.arange(19, device="cuda")
    s = torch.rand(2, 19, 19, device="cuda").masked_fill(
        p[None, :] > p[:, None], -torch.inf
    )
    idx = s.topk(6).indices
    idx = idx.masked_fill(idx > p[None, :, None], -1)
    y, _ = selected_attention(q, k, v, idx)
    mask = torch.zeros(2, 19, 20, dtype=torch.bool, device="cuda")
    mask.scatter_(-1, idx.masked_fill(idx < 0, 19), True)
    yref = ((q @ k.transpose(-1, -2)) * (8**-0.5)).masked_fill(
        ~mask[:, None, :, :19], -torch.inf
    ).softmax(-1) @ v
    # FP32 reference GEMMs may use TF32 depending on runtime defaults.
    torch.testing.assert_close(y, yref, atol=1e-4, rtol=1e-4)
    dy = torch.randn_like(y)
    for a, b in zip(
        torch.autograd.grad(y, (q, k, v), dy), torch.autograd.grad(yref, (q, k, v), dy)
    ):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def prepare(seed, alphabet):
    spec = min(
        (
            json.loads(
                (RESULT / f"summary-{route}-c1024-s73-w160-j560.json").read_text()
            )
            for route in ("mixed", "learned")
        ),
        key=lambda s: s["val_bpc"],
    )
    route = spec["route"]
    parent = json.loads(
        (RESULT / f"summary-{route}-c1024-s{seed}-w160-j560.json").read_text()
    )
    path = Path(parent["checkpoint"])
    if sha(path) != parent["checkpoint_sha256"]:
        raise ValueError("unexpected parent checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    state["position.weight"] = state["position.weight"].repeat(LENGTH // 1024, 1)
    model = CharLM("dsa", len(alphabet), 256, LENGTH).cuda()
    model.load_state_dict(state)
    for block in model.blocks:
        block.recent = 8 if route == "mixed" else 0
        block.forward = MethodType(sparse_forward, block)
    return model, parent


@torch.inference_mode()
def measure(model, split, train, stage, which, seconds):
    rows = []
    model.eval()
    stride = 128
    details = []
    # Thin to 45 windows and score identical 128-target suffixes at all lengths.
    ends = torch.arange(LENGTH, len(split), 1024, device=split.device)
    for length, swap in [
        (1024, False),
        (2048, False),
        (4096, False),
        (10240, False),
        (10240, True),
    ]:
        losses = []
        correct = 0
        for i, end in enumerate(ends):
            x, y = windows(split, (end - length).reshape(1), length)
            if swap:
                # The last 2,048 characters and the absolute positions stay unchanged.
                off = (7919 * i + 10333) % (len(train) - LENGTH)
                x[:, :-2048] = train[off : off + length - 2048]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)[0][:, -stride:].float().flatten(0, 1)
            target = y[:, -stride:].flatten()
            losses.append(
                F.cross_entropy(logits, target, reduction="mean").item() / math.log(2)
            )
            ncorrect = (logits.argmax(-1) == target).sum().item()
            correct += ncorrect
            details.append(
                dict(
                    stage=stage,
                    split=which,
                    lookback=length,
                    substitute_prefix=swap,
                    end=int(end),
                    bpc=losses[-1],
                    targets=stride,
                    correct=ncorrect,
                )
            )
        rows.append(
            dict(
                stage=stage,
                split=which,
                lookback=length,
                substitute_prefix=swap,
                bpc=sum(losses) / len(losses),
                accuracy=correct / (len(ends) * stride),
                windows=len(ends),
                targets=len(ends) * stride,
                train_seconds=seconds,
            )
        )
    return rows, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--steps", type=int, default=320)
    args = parser.parse_args()
    check_gradient()
    alphabet, parts = corpus()
    train, val, test = [p.cuda() for p in parts]
    model, parent = prepare(args.seed, alphabet)
    path = RUNS / f"long-c{LENGTH}-s{args.seed}-j{args.steps}"
    path.mkdir(exist_ok=True, parents=True)
    tag = path.name
    rows, details = measure(model, test, train, 0, "test", 0.0)
    save_table(RESULT / f"windows-{tag}.csv", details)
    save_table(RESULT / f"long-{tag}.csv", rows)
    gen = torch.Generator(device="cuda").manual_seed(41004)
    indexer, core = [], []
    for name, p in model.named_parameters():
        (indexer if ".index_" in name or ".gate." in name else core).append(p)
    opt = torch.optim.AdamW(
        [{"params": core}, {"params": indexer}],
        lr=0.00015,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=True,
    )
    start = time.perf_counter()
    for i in range(args.steps):
        model.train()
        pos = torch.randint(len(train) - LENGTH, (1,), generator=gen, device="cuda")
        x, y = windows(train, pos, LENGTH)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, aux = model(x)
            lm = F.cross_entropy(pred.flatten(0, 1), y.flatten())
        (lm + aux).backward()
        torch.nn.utils.clip_grad_norm_(indexer, 1.0)
        torch.nn.utils.clip_grad_norm_(core, 1.0)
        scale = 0.2 + 0.8 * (1 + math.cos(math.pi * i / args.steps)) / 2
        for g, lr in zip(opt.param_groups, [0.00015, 0.0004]):
            g["lr"] = scale * lr
        opt.step()
        if (i + 1) % 40 == 0:
            print(
                "step",
                i + 1,
                "train_nll",
                lm.item(),
                "seconds",
                time.perf_counter() - start,
                flush=True,
            )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    state_path = path / "end.pt"
    config = dict(
        context=LENGTH,
        width=256,
        mode="dsa",
        route=parent["route"],
        seed=args.seed,
        corpus=DIGEST,
        steps=args.steps,
    )
    torch.save(dict(model=model.state_dict(), config=config), state_path)
    for split, name in [(val, "validation"), (test, "test")]:
        metrics, windows_scored = measure(
            model, split, train, args.steps, name, elapsed
        )
        rows.extend(metrics)
        details.extend(windows_scored)
        save_table(RESULT / f"windows-{tag}.csv", details)
        save_table(RESULT / f"long-{tag}.csv", rows)
    meta = dict(
        **config,
        parent_sha256=parent["checkpoint_sha256"],
        checkpoint=str(state_path),
        checkpoint_sha256=sha(state_path),
        params=sum(p.numel() for p in model.parameters()),
        train_chars=args.steps * LENGTH,
        train_seconds=elapsed,
        peak_mib=peak,
    )
    print(meta, flush=True)
    (RESULT / f"long-{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
