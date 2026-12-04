"""Diagnose and retrofit the existing DSA character models on identical text splits."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from text_lm import CharLM, DIGEST, corpus, evaluate, run_folder, windows
from text_tasks import load_model

RESULT = Path("results/overnight/dsa")
RUNS = Path("runs/overnight-dsa")


def save_table(path, rows):
    with path.with_suffix(".tmp").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def routed_forward(self, x, warm=False):
    u, _, q, k, v = self.project(x)
    n, t, _ = u.shape
    pos = torch.arange(t, device=x.device)
    future = pos[None, :] > pos[:, None]
    logits = (q @ k.transpose(-2, -1)) * self.dim**-0.5
    logits = logits.masked_fill(future, -1e4)
    if self.route == "dense":
        return self.finish(x, logits.softmax(-1) @ v), x.new_zeros(())
    # Indexer supervision must not change the main-model features.
    u = u.detach()
    iq = self.index_query(u).reshape(n, t, 2, 16).transpose(1, 2)
    ik = self.index_key(u).transpose(-1, -2)[:, None]
    raw = ((iq @ ik).relu() * self.gate(u).transpose(1, 2)[..., None]).sum(1)
    raw = raw.float().masked_fill(future, -1e9)
    target = None
    if warm or self.route == "oracle" or self.measure:
        target = logits.detach().float().softmax(-1).mean(1)
    if warm:
        aux = -(target * raw.log_softmax(-1)).sum(-1).mean()
        return self.finish(x, logits.softmax(-1) @ v), aux
    selection = target.masked_fill(future, -1e9) if self.route == "oracle" else raw
    if self.route in {"recent", "mixed"}:
        recent = self.budget if self.route == "recent" else self.budget // 2
        local = (~future) & ((pos[:, None] - pos[None, :]) < recent)
        selection = selection.masked_fill(local, torch.inf)
    idx = selection.topk(min(self.budget, t), dim=-1).indices
    mask = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, idx, True)
    mask = mask & ~future
    if self.measure:
        tail_mask = mask[:, -128:]
        tail_target = target[:, -128:]
        # Means over the last 128 queries in each complete window.
        self.measures.append(
            torch.stack(
                (
                    (tail_target * tail_mask).sum(-1).mean(),
                    tail_mask.gather(-1, (pos[-128:, None] - 1).expand(n, -1, 1))
                    .float()
                    .mean(),
                    tail_target.topk(min(self.budget, t), dim=-1).values.sum(-1).mean(),
                )
            ).tolist()
        )
    aux = x.new_zeros(())
    if self.training:
        selected_raw = raw.gather(-1, idx)
        probs = logits.detach().gather(-1, idx[:, None].expand(-1, self.heads, -1, -1))
        selected_target = probs.float().softmax(-1).mean(1)
        aux = -(selected_target * selected_raw.log_softmax(-1)).sum(-1).mean()
    y = logits.masked_fill(~mask[:, None], -1e4).softmax(-1) @ v
    return self.finish(x, y), aux


def install(model, route, budget=16):
    for block in model.blocks:
        block.route = route
        block.budget = budget
        block.measure = False
        block.measures = []
        block.forward = MethodType(routed_forward, block)


@torch.inference_mode()
def diagnose(context):
    _, (_, val, test) = corpus()
    model = load_model("dsa", 256, context=context)
    rows, routing = [], []
    path = run_folder("dsa", 256, 73, context) / "best.pt"
    metadata = dict(context=context, checkpoint_sha256=sha(path))
    for mode, budget in [
        ("native", 16),
        ("learned", 16),
        ("learned", 64),
        ("dense", 0),
        ("oracle", 16),
        ("recent", 16),
        ("mixed", 16),
    ]:
        if mode != "native":
            install(model, mode, budget)
        row = dict(
            **metadata,
            route=mode,
            budget=budget,
            **{
                k: v
                for k, v in evaluate(
                    model, test.cuda(), context, 2, anchor=2048
                ).items()
                if k != "context"
            },
        )
        rows.append(row)
        save_table(RESULT / f"diagnostics-{context}.csv", rows)
        print(row, flush=True)
        if mode not in {"native", "dense"}:
            for block in model.blocks:
                block.measure = True
            starts = torch.linspace(
                0, len(val) - context - 1, 32, dtype=torch.long, device="cuda"
            )
            ids = val.cuda()
            for group in starts.split(2):
                inputs, _ = windows(ids, group, context)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(inputs)
            for i, block in enumerate(model.blocks):
                mass, prev, upper = torch.tensor(block.measures).mean(0).tolist()
                routing.append(
                    dict(
                        context=context,
                        route=mode,
                        budget=budget,
                        layer=i + 1,
                        dense_mass=mass,
                        previous_token_rate=prev,
                        oracle_mass_same_inputs=upper,
                        queries=32 * 128,
                    )
                )
            save_table(RESULT / f"routing-{context}.csv", routing)


def train(args):
    torch.manual_seed(args.seed)
    alphabet, (train_ids, val, test) = corpus()
    train_ids, val, test = [ids.cuda() for ids in (train_ids, val, test)]
    context = args.context
    source_path = run_folder(args.source, 256, args.seed, context) / "best.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    model = CharLM(
        "full" if args.route == "dense" else "dsa",
        len(alphabet),
        width=256,
        context=context,
    ).cuda()
    incompatible = model.load_state_dict(source["model"], strict=False)
    if incompatible.unexpected_keys or any(
        ".index_" not in k and ".gate." not in k for k in incompatible.missing_keys
    ):
        raise ValueError(incompatible)
    if args.route != "dense":
        install(model, args.route)
        if args.source == "full":
            for block in model.blocks:
                with torch.no_grad():
                    block.gate.weight.zero_()
                    block.gate.bias.fill_(0.5)
    named = list(model.named_parameters())
    indexer = [p for name, p in named if ".index_" in name or ".gate." in name]
    main = [p for name, p in named if ".index_" not in name and ".gate." not in name]
    opt_main = torch.optim.AdamW(
        main, lr=0.00025, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )
    opt_idx = (
        torch.optim.AdamW(
            indexer, lr=0.001, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        if indexer
        else None
    )
    generator = torch.Generator(device="cuda")
    tag = f"{args.route}-c{context}-s{args.seed}-w{args.warm}-j{args.joint}"
    if args.source != "full":
        tag += f"-from-{args.source}"
    folder = RUNS / tag
    folder.mkdir(exist_ok=True, parents=True)
    scores = []
    step_start = time.perf_counter()
    for phase in ("warm", "joint"):
        warm = phase == "warm"
        steps = args.warm if warm and indexer else (args.joint if not warm else 0)
        if not steps:
            continue
        for p in main:
            p.requires_grad_(not warm)
        generator.manual_seed(20261204 + int(warm))
        for step in range(1, steps + 1):
            model.train()
            starts = torch.randint(
                len(train_ids) - context,
                (4096 // context,),
                device="cuda",
                generator=generator,
            )
            opt_main.zero_grad(set_to_none=True)
            if opt_idx:
                opt_idx.zero_grad(set_to_none=True)
            total = 0.0
            for group in starts.split(max(1, 2048 // context)):
                x, y = windows(train_ids, group, context)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux = model(x, warm=warm)
                    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                    loss = aux if warm else ce + (aux if indexer else 0.0)
                (loss * (len(group) / len(starts))).backward()
                total += ce.detach().item() * (len(group) / len(starts))
            if opt_idx:
                torch.nn.utils.clip_grad_norm_(indexer, 1.0)
                opt_idx.step()
            if not warm:
                opt_main.param_groups[0]["lr"] = 0.00025 * (
                    0.2 + 0.8 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2
                )
                torch.nn.utils.clip_grad_norm_(main, 1.0)
                opt_main.step()
            if step == steps:
                row = evaluate(model, val, context, 2, anchor=2048)
                scores.append(
                    dict(
                        phase=phase,
                        step=step,
                        last_train_nll=total,
                        seconds=time.perf_counter() - step_start,
                        **row,
                    )
                )
                print(tag, scores[-1], flush=True)
                save_table(RESULT / f"training-{tag}.csv", scores)
    state_path = folder / "end.pt"
    config = dict(
        mode="full" if args.route == "dense" else "dsa",
        context=context,
        width=256,
        route=args.route,
        seed=args.seed,
        corpus=DIGEST,
    )
    torch.save(dict(model=model.state_dict(), config=config), state_path)
    summary = dict(
        **config,
        checkpoint=str(state_path),
        checkpoint_sha256=sha(state_path),
        pretrained_checkpoint=str(source_path),
        pretrained_sha256=sha(source_path),
        warmup_updates=args.warm if indexer else 0,
        joint_updates=args.joint,
        train_chars_per_update=4096,
        val_bpc=scores[-1]["bpc"],
        seconds=scores[-1]["seconds"],
        device=torch.cuda.get_device_name(),
    )
    (RESULT / f"summary-{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")


def verify(path):
    s = json.loads(path.read_text())
    model = load_model(s["mode"], 256, context=s["context"], checkpoint=s["checkpoint"])
    if s["mode"] == "dsa":
        install(model, s["route"])
    assert sha(Path(s["checkpoint"])) == s["checkpoint_sha256"]
    _, (_, _, test) = corpus()
    result = evaluate(model, test.cuda(), s["context"], 2, anchor=2048)
    save_table(
        RESULT / path.name.replace("summary-", "test-").replace(".json", ".csv"),
        [dict(seed=s["seed"], route=s["route"], **result)],
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["diagnose", "train", "verify"])
    p.add_argument("--context", type=int, choices=[1024, 2048], default=1024)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--source", choices=["full", "dsa"], default="full")
    p.add_argument("--route", choices=["dense", "learned", "mixed"], default="mixed")
    p.add_argument("--warm", type=int, default=160)
    p.add_argument("--joint", type=int, default=560)
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    RESULT.mkdir(exist_ok=True, parents=True)
    if args.action == "diagnose":
        diagnose(args.context)
    elif args.action == "train":
        train(args)
    else:
        verify(args.summary)
