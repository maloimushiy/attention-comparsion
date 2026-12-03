"""Character language modeling on contiguous held-out Tiny Shakespeare text."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from recall_model import Block

CORPUS = Path("datasets/shakespeare/input.txt")
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
CONTEXT, STEPS, BATCH = 1024, 1600, 8
RESULTS = Path("results/long-context")


def corpus():
    raw = CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected Shakespeare corpus checksum")
    text = raw.decode("utf-8")
    a, b = int(0.9 * len(text)), int(0.95 * len(text))
    alphabet = "".join(sorted(set(text[:a])))
    vocab = {c: i for i, c in enumerate(alphabet)}
    tokens = torch.tensor([vocab[c] for c in text], dtype=torch.long)
    return alphabet, (tokens[:a], tokens[a:b], tokens[b:])


class TextBlock(Block):
    """Independent Q/K/V on the same position; no MQAR-specific one-token shift."""

    def __init__(self, mode, width, heads):
        super().__init__(mode, width, heads)
        self.query = nn.Linear(width, width, bias=False)

    def project(self, x, previous=None):
        b, t, _ = x.shape
        u = self.norm(x)

        def heads(linear):
            return linear(u).reshape(b, t, self.heads, self.dim).transpose(1, 2)

        return u, u, heads(self.query), heads(self.address), heads(self.value)


class CharLM(nn.Module):
    def __init__(self, mode, vocab, width=256, context=CONTEXT):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(
            TextBlock(mode, width, width // 32) for _ in range(4)
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)
        self.readout.weight = self.token.weight
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, warm=False):
        x = self.token(tokens) + self.position(
            torch.arange(tokens.size(1), device=tokens.device)
        )
        aux = x.new_zeros(())
        for block in self.blocks:
            x, loss = block(x, warm)
            aux = aux + loss
        return self.readout(self.norm(x)), aux / len(self.blocks)


def windows(ids, starts, length):
    idx = starts[:, None] + torch.arange(length, device=ids.device)
    return ids[idx], ids[idx + 1]


@torch.inference_mode()
def evaluate(model, ids, length, batch=8, anchor=CONTEXT):
    """Score the identical contiguous set of targets for every lookback length."""
    model.eval()
    stride = 128
    if length > anchor or length < stride:
        raise ValueError("Expected stride <= length <= anchor")
    ends = torch.arange(anchor, len(ids), stride, device=ids.device)
    loss = correct = count = 0
    for end in ends.split(batch):
        x, y = windows(ids, end - length, length)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)[0][:, -stride:].float().flatten(0, 1)
        target = y[:, -stride:].reshape(-1)
        loss += F.cross_entropy(pred, target, reduction="sum").item()
        correct += (pred.argmax(-1) == target).sum().item()
        count += target.numel()
    return dict(
        context=length,
        targets=count,
        bpc=loss / count / math.log(2),
        perplexity=math.exp(loss / count),
        accuracy=correct / count,
    )


def run(args, folder):
    alphabet, parts = corpus()
    train, val, test = [p.cuda() for p in parts]
    torch.manual_seed(args.seed)
    model = CharLM(args.mode, len(alphabet), args.width, args.context).cuda()
    if args.mode == "dsa":
        for block in model.blocks:
            with torch.no_grad():
                block.gate.bias.fill_(0.5)
    checkpoint = folder / "best.pt"
    log = folder / "train.csv"
    batch_size = BATCH * CONTEXT // args.context
    bs = args.microbatch or batch_size
    if batch_size % bs:
        raise ValueError(f"microbatch must divide {batch_size}")
    config = dict(
        mode=args.mode,
        width=args.width,
        context=args.context,
        seed=args.seed,
        corpus=DIGEST,
        steps=args.steps,
        eval_interval=args.eval_interval,
        microbatch=bs,
    )
    completed = folder / "complete.json"
    if completed.exists():
        info = json.loads(completed.read_text())
        previous = {
            **info,
            "context": info.get("context", 1024),
            "eval_interval": info.get("eval_interval", 400),
            "microbatch": info.get("microbatch") or batch_size,
        }
        if any(previous.get(k) != v for k, v in config.items()):
            raise ValueError(
                "Run directory contains a different experiment; choose --out-dir"
            )
    else:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=0.0008,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            fused=True,
        )
        generator = torch.Generator(device="cuda").manual_seed(85273)
        best = math.inf
        resume = folder / "latest.pt"
        step, elapsed, history = 0, 0.0, []
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            if saved["config"] != config:
                raise ValueError("Resume config differs; choose --out-dir")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            generator.set_state(saved["batch_rng"])
            step, elapsed, best = saved["step"], saved["seconds"], saved["best"]
            history = saved["history"]
            del saved
        start = time.perf_counter() - elapsed
        with log.open("w", buffering=1) as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["step", "train_nll", "val_bpc", "seconds"])
            writer.writerows(history)
            for i in range(step, args.steps):
                model.train()
                lr = (
                    0.0008
                    * min((i + 1) / 80, 1)
                    * (0.1 + 0.9 * (1 + math.cos(math.pi * i / args.steps)) / 2)
                )
                opt.param_groups[0]["lr"] = lr
                starts = torch.randint(
                    len(train) - args.context,
                    (batch_size,),
                    generator=generator,
                    device="cuda",
                )
                opt.zero_grad(set_to_none=True)
                total = torch.zeros((), device="cuda")
                for group in starts.split(bs):
                    x, y = windows(train, group, args.context)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred, aux = model(x, warm=i < 96)
                        ce = F.cross_entropy(pred.flatten(0, 1), y.flatten())
                        loss = (ce + 0.1 * aux) * bs / batch_size
                    total += ce.detach() * bs / batch_size
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                score = ""
                if (i + 1) % args.eval_interval == 0 or i + 1 == args.steps:
                    score = evaluate(model, val, args.context, bs, anchor=args.context)[
                        "bpc"
                    ]
                    if score < best:
                        best = score
                        torch.save(
                            dict(
                                model=model.state_dict(),
                                step=i + 1,
                                config=dict(
                                    mode=args.mode,
                                    width=args.width,
                                    context=args.context,
                                    seed=args.seed,
                                    corpus=DIGEST,
                                ),
                            ),
                            folder / "best.tmp",
                        )
                        (folder / "best.tmp").replace(checkpoint)
                if i == 0 or (i + 1) % 50 == 0 or score != "":
                    record = [
                        i + 1,
                        total.item(),
                        score,
                        round(time.perf_counter() - start, 2),
                    ]
                    writer.writerow(record)
                    history.append(record)
                if score != "":
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            optimizer=opt.state_dict(),
                            config=config,
                            batch_rng=generator.get_state(),
                            step=i + 1,
                            history=history,
                            seconds=time.perf_counter() - start,
                            best=best,
                        ),
                        folder / "latest.tmp",
                    )
                    (folder / "latest.tmp").replace(resume)
        meta = dict(
            **vars(args),
            gpu=torch.cuda.get_device_name(),
            params=sum(p.numel() for p in model.parameters()),
            train_seconds=time.perf_counter() - start,
            tokens=BATCH * args.steps * CONTEXT,
            val_bpc=best,
            corpus=DIGEST,
            alphabet=alphabet,
            split_sizes=[len(x) for x in parts],
        )
        (folder / "complete.tmp").write_text(json.dumps(meta, indent=2))
        (folder / "complete.tmp").replace(completed)
    state = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(state["model"])
    rows = [
        dict(
            mode=args.mode,
            width=args.width,
            seed=args.seed,
            step=state["step"],
            **evaluate(model, test, length, bs, anchor=args.context),
        )
        for length in (256, 512, 1024, 2048)
        if length <= args.context
    ]
    with (folder / "test.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_folder(mode, width, seed, context=CONTEXT):
    return Path(f"runs/text{context}") / f"{mode}-w{width}-s{seed}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("full", "sharp", "hybrid", "dsa"))
    parser.add_argument("--width", type=int, default=256, choices=(256,))
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--context", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--eval-interval", type=int, default=400)
    parser.add_argument("--out-dir", help="separate checkpoint and log directory")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    if min(args.steps, args.eval_interval) < 1:
        parser.error("steps and eval-interval must be positive")
    folder = (
        Path(args.out_dir)
        if args.out_dir
        else run_folder(args.mode, args.width, args.seed, args.context)
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        run(args, folder)


if __name__ == "__main__":
    main()
