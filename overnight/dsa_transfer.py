"""Branch DSA from the matched dense 32.768M-token model and Adam checkpoint."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scratch_lm import GPT, SCALES, TOKENS_PER_STEP, VOCAB, save
from overnight.dsa_grad import check
from scratch_scaling import RUN, Source, evaluate, recipe, write_json

START = 3200
END = 6400
WARM = 64
SNAPSHOTS = {START + WARM, 3296, 3600, 4000, 4400, 4800, 5200, 5600, 6000, END}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def optimizers(model):
    named = list(model.named_parameters())
    main = [p for n, p in named if ".indexer." not in n]
    router = [p for n, p in named if ".indexer." in n]
    # Original trainer groups shared tensors by dimension in named-parameter order.
    opts = [
        torch.optim.AdamW(
            [
                {"params": [p for p in ps if p.ndim >= 2], "weight_decay": wd},
                {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
            fused=True,
        )
        for ps, lr, wd in [(main, 3e-4, 0.1), (router, 1e-3, 0.01)]
    ]
    return main, router, *opts


def update(model, main, router, opt, ropt, seq, microbatch, phase, step):
    opt.zero_grad(set_to_none=True)
    ropt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = 3e-4
    for group in ropt.param_groups:
        group["lr"] = 1e-3 if phase == "dense" else 3e-4
    estimates = torch.zeros(2, device="cuda")
    for section in seq.split(microbatch):
        ids = section.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = model(ids[:, :-1], router_phase=phase, router_offset=step)
            ce = F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].reshape(-1))
        weight = len(section) / len(seq)
        ((ce + aux) * weight).backward()
        estimates += torch.stack([ce.detach(), aux.detach()]) * weight
        del logits, ce, aux, ids
    nm = torch.nn.utils.clip_grad_norm_(main, 1.0, error_if_nonfinite=True)
    nr = torch.nn.utils.clip_grad_norm_(router, 1.0, error_if_nonfinite=True)
    opt.step()
    ropt.step()
    return dict(
        train_nll=estimates[0].item(),
        router_ce=estimates[1].item(),
        main_grad_norm=nm.item(),
        router_grad_norm=nr.item(),
    )


def smoke(args, folder):
    checks = check()
    model = GPT("dsa", args.scale).cuda()
    model.checkpoint_from_length = args.checkpoint_from_length
    parts = optimizers(model)
    rows = []
    for i, (phase, t) in enumerate(
        [
            ("dense", 1024),
            ("sparse", 1024),
            ("sparse", 1024),
            ("sparse", 2048),
            ("sparse", 10240),
        ]
    ):
        seq = torch.randint(
            VOCAB,
            (TOKENS_PER_STEP // t, t + 1),
            generator=torch.Generator().manual_seed(411 + i),
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        metrics = update(model, *parts, seq, args.microbatch, phase, i)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        row = dict(
            phase=phase,
            context=t,
            seconds=seconds,
            tokens_per_second=TOKENS_PER_STEP / seconds,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            **metrics,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    model.eval()
    ids = seq[:1, :128].cuda()
    pos = torch.tensor([[3, 11, 120]], device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids)
        torch.testing.assert_close(
            model(ids, last=8), logits[:, -8:], rtol=0.005, atol=0.02
        )
        torch.testing.assert_close(
            model(ids, positions=pos), logits[:, pos[0]], rtol=0.005, atol=0.02
        )
        torch.testing.assert_close(
            model(ids[:, :64]), logits[:, :64], rtol=0.01, atol=0.08
        )
    write_json(
        folder / "smoke.json",
        dict(
            args=vars(args),
            correctness=checks,
            rows=rows,
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )


def publish(folder, state, metrics):
    stem = f"step-{state['step']:06d}"
    if state["step"] in SNAPSHOTS and not (folder / f"{stem}.pt").exists():
        save(folder / f"{stem}.pt", state)
    write_json(folder / "metrics" / f"{stem}.json", metrics)


def train(args, folder):
    parent = Path(args.parent)
    data_roots = {
        "fineweb": Path("runs/scaling-data/fineweb"),
        "pg19": Path("runs/overnight-scratch/pg19"),
    }
    hashes = {name: digest(path / "manifest.json") for name, path in data_roots.items()}
    src = {
        (name, split): Source(path, split, name == "pg19")
        for name, path in data_roots.items()
        for split in ("train", "val")
    }
    parent_cfg = json.loads((parent.parent / "config.json").read_text())
    if (
        parent_cfg["sources"] != hashes
        or parent_cfg["scale"] != args.scale
        or parent_cfg["seed"] != 723
        or parent_cfg["data_seed"] != 19073
        or parent_cfg["mode"] != "full"
        or parent_cfg["lr"] != 3e-4
    ):
        raise ValueError("dense parent optimizer recipe, data or scale differs")
    model = GPT("dsa", args.scale).cuda()
    model.checkpoint_from_length = args.checkpoint_from_length
    main, router, opt, ropt = optimizers(model)
    params = sum(p.numel() for p in model.parameters())
    router_params = sum(p.numel() for p in router)
    cfg = dict(
        mode="dsa",
        scale=args.scale,
        seed=723,
        data_seed=19073,
        steps=END,
        transfer_step=START,
        sources=hashes,
        tokenizer_sha256=parent_cfg["tokenizer_sha256"],
        params=params,
        main_params=params - router_params,
        router_params=router_params,
        selected=16,
        reserved_recent=8,
        warm_steps=WARM,
        sampled_queries_per_sequence=32,
        tokens_per_step=TOKENS_PER_STEP,
        microbatch=args.microbatch,
        checkpoint_from_length=args.checkpoint_from_length,
        parent=str(parent),
        parent_sha256=digest(parent),
        main_lr=3e-4,
        router_warm_lr=1e-3,
        router_sparse_lr=3e-4,
    )
    if (folder / "config.json").exists() and json.loads(
        (folder / "config.json").read_text()
    ) != cfg:
        raise ValueError("resume manifest differs")
    write_json(folder / "config.json", cfg)
    (folder / "metrics").mkdir(exist_ok=True)
    last = folder / "last.pt"
    previous = last if last.exists() else parent
    state = torch.load(previous, map_location="cpu", mmap=True, weights_only=True)
    step0 = state["step"]
    if last.exists():
        model.load_state_dict(state["model"])
        opt.load_state_dict(state.pop("optimizer"))
        ropt.load_state_dict(state.pop("router_optimizer"))
        elapsed = state["seconds"]
        row = state.pop("metric_row")
        publish(folder, state, row)
    else:
        if (
            step0 != START
            or state["mode"] != "full"
            or state["predictions"] != START * TOKENS_PER_STEP
        ):
            raise ValueError(
                "expected dense step-3200 optimizer with matching token count"
            )
        bad = model.load_state_dict(state["model"], strict=False)
        if (
            bad.unexpected_keys
            or not bad.missing_keys
            or any(".indexer." not in k for k in bad.missing_keys)
        ):
            raise ValueError(bad)
        opt.load_state_dict(state["optimizer"])
        for p in main:
            slot = opt.state[p]
            if (
                slot["exp_avg"].shape != p.shape
                or slot["exp_avg_sq"].shape != p.shape
                or int(slot["step"].item()) != START
            ):
                raise ValueError(
                    "Adam slot shape or step differs from shared parameter"
                )
        elapsed = 0.0
    del state
    print(
        json.dumps(
            dict(start=step0, params=params, router_params=router_params, config=cfg)
        ),
        flush=True,
    )
    start = time.monotonic()
    for step in range(step0 + 1, END + 1):
        phase = "dense" if step <= START + WARM else "sparse"
        domain, t = recipe(step)
        seq, _ = src[domain, "train"].windows(
            t, TOKENS_PER_STEP // t, np.random.default_rng([19073, step])
        )
        metrics = update(
            model, main, router, opt, ropt, seq, args.microbatch, phase, step
        )
        if step == step0 + 1 or step % 32 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        phase=phase,
                        context=t,
                        source=domain,
                        seconds=elapsed + time.monotonic() - start,
                        **metrics,
                    )
                ),
                flush=True,
            )
        if step not in SNAPSHOTS and step % 200 != 0:
            continue
        scores = evaluate(model, src, 19073)
        sec = elapsed + time.monotonic() - start
        row = dict(
            step=step,
            tokens=step * TOKENS_PER_STEP,
            mode="dsa",
            scale=args.scale,
            params=params,
            phase=phase,
            seconds=sec,
            validation=scores,
            **metrics,
        )
        payload = dict(
            model=model.state_dict(),
            mode="dsa",
            scale=args.scale,
            seed=723,
            step=step,
            params=params,
            seconds=sec,
            predictions=step * TOKENS_PER_STEP,
            validation=scores,
        )
        save(
            last,
            {
                **payload,
                "optimizer": opt.state_dict(),
                "router_optimizer": ropt.state_dict(),
                "metric_row": row,
            },
        )
        publish(folder, payload, row)
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument("--parent")
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--checkpoint-from-length", type=int, default=2048)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.microbatch <= 0 or (not args.smoke and not args.parent):
        parser.error(
            "provide a positive microbatch and an immutable dense optimizer checkpoint"
        )
    torch.manual_seed(723)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    tag = f"dsa-{args.scale}-s723"
    if args.smoke:
        tag += f"-smoke-mb{args.microbatch}-gc{args.checkpoint_from_length}"
    folder = RUN / tag
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "writer.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.smoke:
            smoke(args, folder)
        else:
            train(args, folder)


if __name__ == "__main__":
    main()
