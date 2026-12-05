"""Matched TinyStories GPT training with causal full or hybrid attention."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as checkpoint_block

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recall_model import window_attention

ROOT = Path("runs/overnight-scratch")
DATA = ROOT / "data"
TOKENS_PER_STEP = 10240
VOCAB = 4096
SCALES = {
    "base": (512, 8, 8),
    "300m": (1024, 16, 24),
}


def rotary(x, cos, sin):
    """Rotate adjacent channel pairs at their token positions."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)


def prefix_attention(q, k, v, chunk=64):
    """Normalized sharp positive attention with an exclusive chunk-prefix sum."""
    batch, heads, length, dim = q.shape
    if length % chunk:
        raise ValueError(f"sequence length must be divisible by {chunk}")

    def features(x):
        scores = F.normalize(x.float(), dim=-1) * (4 * math.sqrt(dim))
        return scores.softmax(-1).to(v.dtype).reshape(batch, heads, -1, chunk, dim)

    q, k = features(q), features(k)
    v = v.reshape_as(q)
    local = (q @ k.transpose(-2, -1)).tril()
    writes = k.transpose(-2, -1) @ v
    prefix = F.pad(writes.float().cumsum(2)[:, :, :-1], (0, 0, 0, 0, 1, 0)).to(v.dtype)
    key_prefix = F.pad(k.float().sum(-2).cumsum(2)[:, :, :-1], (0, 0, 1, 0)).to(v.dtype)
    numer = (local @ v).float() + (q @ prefix).float()
    denom = local.float().sum(-1, keepdim=True) + (q @ key_prefix.unsqueeze(-1)).float()
    return (
        (numer / denom.clamp_min(1e-8)).to(v.dtype).reshape(batch, heads, length, dim)
    )


class LightningIndexer(nn.Module):
    """Two rotary query heads and one shared 16-channel index key."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 32, bias=False)
        self.key = nn.Linear(width, 16, bias=False)
        self.gate = nn.Linear(width, 2)

    def project(self, u, cos, sin):
        b, t, _ = u.shape
        # The 16-channel RoPE frequency grid is a subset of the main grid.
        step = cos.shape[-1] // 8
        ci, si = cos[..., ::step], sin[..., ::step]
        iq = self.query(u).reshape(b, t, 2, 16).transpose(1, 2)
        return (
            rotary(iq, ci, si).transpose(1, 2),
            rotary(self.key(u), ci, si),
            self.gate(u),
        )


class Layer(nn.Module):
    def __init__(self, mode, width, heads):
        super().__init__()
        self.mode = mode
        self.heads = heads
        self.triton_window = False
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(width * 4, width),
        )

        if mode == "dsa":
            self.indexer = LightningIndexer(width)

    def forward_dsa(self, x, cos, sin, phase, offset):
        from overnight.dsa_attention import attention

        b, t, width = x.shape
        u = self.ln1(x)
        q, k, v = (
            self.qkv(u)
            .reshape(b, t, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        y, aux = attention(
            self.indexer,
            u,
            rotary(q, cos, sin),
            rotary(k, cos, sin),
            v,
            cos,
            sin,
            phase,
            offset,
        )
        x = x + self.out(y.transpose(1, 2).reshape_as(x))
        return x + self.mlp(self.ln2(x)), aux

    def forward(self, x, cos, sin):
        if self.mode == "dsa":
            return self.forward_dsa(x, cos, sin, None, 0)[0]
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.ln1(x))
            .reshape(b, t, 3, self.heads, x.shape[-1] // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        if self.mode == "full":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            local_attention = window_attention
            if self.triton_window and not self.training:
                from scratch_kernel import window_prefill

                local_attention = window_prefill
            n_local = self.heads // 4
            local = local_attention(q[:, :n_local], k[:, :n_local], v[:, :n_local])
            memory = prefix_attention(q[:, n_local:], k[:, n_local:], v[:, n_local:])
            y = torch.cat((local, memory), dim=1)
        x = x + self.out(y.transpose(1, 2).reshape_as(x))
        return x + self.mlp(self.ln2(x))


TEAM_MODES = ("team_gqa", "team_mqa", "team_mla32", "team_mla64", "team_gdn", "team_gdn2", "team_kda", "team_mamba3", "team_mamba3_reference", "team_course_gdn")


class TeamLayer(nn.Module):
    """Use the pinned team mixer inside the scaling suite's pre-norm GPT backbone."""
    def __init__(self, mode, width, heads, layers, index):
        super().__init__()
        from attention_lab.model import Config, DotOrLinear, OfficialMixer
        from attention_lab.mla import MLAMixer

        name = mode.removeprefix("team_")
        config_name = "full" if name.startswith("mla") or name == "course_gdn" else name.removesuffix("_reference")
        config = Config(config_name,
                        width=width, heads=heads, head_dim=width // heads, kv_heads=2,
                        state_dim=width // heads, layers=layers, vocab=VOCAB, sdpa_backend="flash")
        if name.startswith("mla"):
            self.mixer = MLAMixer(config, rank=int(name[3:]), rope_dim=16)
        elif name == "course_gdn":
            from attention_lab.gdn_course import CourseMixer, load_course
            course = load_course()
            cfg = course.Config(n_embd=width, n_head=heads, n_layer=layers, block_size=10240,
                                vocab_size=VOCAB, dropout=0., bias=False, expand_k=1., expand_v=1.,
                                scan_kernel="fla", chunk_size=64)
            self.mixer = CourseMixer(course.GatedDeltaNet(cfg, layer_idx=index), course.gated_delta_scan, "fla")
        elif name == "mamba3":
            from overnight.team_mamba import BatchedMamba3

            self.mixer = BatchedMamba3(config)
        elif name == "mamba3_reference":
            from attention_lab.mamba_portable import PortableMamba3

            self.mixer = PortableMamba3(config)
        elif name in ("gdn", "gdn2", "kda"):
            self.mixer = OfficialMixer(config)
        else:
            self.mixer = DotOrLinear(config)
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(approximate="tanh"),
                                 nn.Linear(width * 4, width))

    def forward(self, x, cos, sin):
        y, _, _ = self.mixer(self.ln1(x))
        x = x + y
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, mode, scale="base"):
        super().__init__()
        width, heads, layers = SCALES[scale]
        self.mode = mode
        self.dim = width // heads
        self.checkpoint_from_length = None
        self.embed = nn.Embedding(VOCAB, width)
        if mode in TEAM_MODES:
            self.blocks = nn.ModuleList(TeamLayer(mode, width, heads, layers, i) for i in range(layers))
        else:
            self.blocks = nn.ModuleList(Layer(mode, width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.apply(self.init)
        for block in self.blocks:
            if mode == "dsa":
                nn.init.zeros_(block.indexer.gate.weight)
                nn.init.constant_(block.indexer.gate.bias, 0.5)
            out = block.mixer.out if mode in ("team_gqa", "team_mqa", "team_mla32", "team_mla64") else getattr(block, "out", None)
            if out is not None:
                nn.init.normal_(out.weight, std=0.02 / (2 * layers) ** 0.5)
            nn.init.normal_(block.mlp[-1].weight, std=0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, ids, last=None, *, positions=None, router_phase=None, router_offset=0
    ):
        dim = self.dim
        angles = torch.outer(
            torch.arange(ids.size(1), device=ids.device),
            10000 ** (-torch.arange(0, dim, 2, device=ids.device).float() / dim),
        )
        x = self.embed(ids).bfloat16()
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        recompute = (
            self.training
            and self.checkpoint_from_length is not None
            and ids.shape[1] >= self.checkpoint_from_length
        )
        aux = x.new_zeros((), dtype=torch.float32)
        if router_phase is not None and (
            self.mode != "dsa" or router_phase not in {"dense", "sparse"}
        ):
            raise ValueError(
                "router supervision requires a DSA model and dense or sparse phase"
            )
        for block in self.blocks:
            if router_phase is not None:
                args = (x, cos, sin, router_phase, router_offset)
                if recompute:
                    x, loss = checkpoint_block(
                        block.forward_dsa,
                        *args,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    x, loss = block.forward_dsa(*args)
                aux = aux + loss
            elif recompute:
                x = checkpoint_block(
                    block, x, cos, sin, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x = block(x, cos, sin)
        if last is not None and positions is not None:
            raise ValueError("use either a suffix or explicit readout positions")
        if last is not None:
            x = x[:, -last:]
        if positions is not None:
            batch = torch.arange(len(x), device=ids.device)[:, None]
            x = x[batch, positions]
        logits = F.linear(self.norm(x), self.embed.weight)
        return logits if router_phase is None else (logits, aux / len(self.blocks))


def load_gpt(checkpoint, device="cpu", *, triton_window=False):
    """Load a scratch GPT checkpoint from disk, or an already deserialized checkpoint dict.

    Returns the GPT module with weights loaded, on the selected device and in eval mode.
    A missing scale denotes the original 27M checkpoint format.
    """
    state = (
        checkpoint
        if isinstance(checkpoint, dict)
        else torch.load(checkpoint, map_location="cpu")
    )
    model = GPT(state["mode"], state.get("scale", "base"))
    model.load_state_dict(state["model"])
    if triton_window:
        if torch.device(device).type != "cuda" or state["mode"] != "hybrid":
            raise ValueError("the fused window requires a hybrid checkpoint on CUDA")
        for block in model.blocks:
            block.triton_window = True
    return model.to(device).eval()


def corpus(name):
    return np.memmap(DATA / f"{name}.bin", dtype="<u2", mode="r")


def get_windows(data, starts, length):
    ids = np.stack([data[i : i + length + 1] for i in starts])
    ids = torch.from_numpy(ids.astype(np.int64)).cuda()
    return ids[:, :-1], ids[:, 1:]


def train_length(step):
    if step % 32 == 0:
        return 10240
    return 2048 if step % 4 == 0 else 1024


@torch.inference_mode()
def validation(model, data):
    model.eval()
    rng = np.random.default_rng(9987)
    loss = 0
    for _ in range(8):
        x, y = get_windows(data, rng.integers(0, len(data) - 1025, size=4), 1024)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss += F.cross_entropy(
                model(x).float().flatten(0, 1), y.reshape(-1)
            ).item()
    model.train()
    return loss / 8


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["full", "hybrid"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--tag", default="")
    parser.add_argument("--scale", choices=SCALES, default="base")
    args = parser.parse_args()
    folder = ROOT / (
        f"{args.mode}-s{args.seed}{args.tag}"
        + ("" if args.scale == "base" else f"-{args.scale}")
    )
    folder.mkdir(parents=True, exist_ok=True)
    config = vars(args)
    config_path = folder / "config.json"
    if (
        config_path.exists()
        and {"scale": "base", **json.loads(config_path.read_text())} != config
    ):
        raise ValueError("configuration differs from existing run")
    config_path.write_text(json.dumps(config))
    model_seed = args.seed
    torch.manual_seed(model_seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = GPT(args.mode, args.scale).cuda()
    train, val = corpus("train"), corpus("val")
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=6e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    start, best, elapsed = 1, math.inf, 0
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", map_location="cuda")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["opt"])
        start, best, elapsed = state["step"] + 1, state["best"], state["seconds"]
        del state
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(config=config, params=params, start=start)), flush=True)
    t0 = time.monotonic()
    for step in range(start, args.steps + 1):
        progress = (step - 1) / max(args.steps - 1, 1)
        lr = (
            6e-4
            * min(step / 50, 1)
            * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        length = train_length(step)
        rng = np.random.default_rng([model_seed, step])
        starts = rng.integers(
            0, len(train) - length - 1, size=TOKENS_PER_STEP // length
        )
        x, y = get_windows(train, starts, length)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        if step == 1 or step % 32 == 0:
            print(
                f"{step=} {length=} loss={loss.item():.4f} s={time.monotonic() - t0 + elapsed:.1f}",
                flush=True,
            )
        if step % args.interval == 0 or step == args.steps:
            nll = validation(model, val)
            sec = time.monotonic() - t0 + elapsed
            state = dict(
                model=model.state_dict(),
                mode=args.mode,
                seed=args.seed,
                step=step,
                params=params,
                scale=args.scale,
                val_nll=nll,
                val_ppl=math.exp(nll),
                seconds=sec,
                predictions=step * TOKENS_PER_STEP,
                long_steps=step // 32,
            )
            if nll < best:
                best = nll
                save(folder / "best.pt", state)
            save(
                folder / "last.pt",
                {**state, "opt": optimizer.state_dict(), "best": best},
            )
            log = {k: v for k, v in state.items() if k != "model"}
            log["last_train_nll"], log["grad_norm"], log["lr"] = (
                loss.item(),
                norm.item(),
                lr,
            )
            with (folder / "training.jsonl").open("a") as out:
                print(json.dumps(log), file=out)
            print(json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
