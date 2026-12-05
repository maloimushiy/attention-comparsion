"""QSA in the 27M decoder of results/scaling, branched from the dense model at step 3200 like DSA.

Same transfer as overnight/dsa_transfer.py: the dense step-3200 weights and Adam state, 64 steps of
dense attention with indexer distillation, then sparse attention to step 6400; shared weights learn
from next-token prediction, the indexer from its own distillation loss on 32 sampled rows per
sequence (input detached, separate AdamW, lr 1e-3 then 3e-4). Only the attention differs:

- DSA (repository): 2 rotary query heads + a 16-channel key with per-head weights, 16 tokens per
  query: the 8 most recent and 8 by indexer score.
- QSA (arXiv 2608.30320): 4 query heads and one shared key, RMSNorm, partial RoPE on half the
  channels (the compressed key at the start of its block), ReLU scores summed over heads, keys mean-
  pooled over blocks of r; the query reads its top-k complete blocks and the tail of its own block.
  Distillation target: head-averaged attention max-pooled per block; KL over all complete blocks in
  the dense stage, over the selected blocks in the sparse stage.

    python experiments/qsa/lm.py --smoke --parent runs/overnight-scaling/full-base-s723-adam3200/last.pt
    python experiments/qsa/lm.py --parent runs/overnight-scaling/full-base-s723-adam3200/last.pt
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:  # Windows: the trainers only use fcntl for a run-folder lock
        stub = types.ModuleType("fcntl")
        stub.LOCK_EX, stub.LOCK_NB, stub.LOCK_UN = 2, 4, 8
        stub.flock = lambda *args: None
        sys.modules["fcntl"] = stub
sys.path[:0] = [str(ROOT / "overnight"), str(ROOT)]

import scratch_lm  # noqa: E402
from scratch_lm import GPT, TOKENS_PER_STEP, rotary, save  # noqa: E402
import overnight.dsa_attention as dsa_module  # noqa: E402
from dsa_transfer import digest, optimizers, update  # noqa: E402
from scratch_scaling import RUN, Source, evaluate, recipe, write_json  # noqa: E402

START, END, WARM = 3200, 6400, 64
SNAPSHOTS = {START + WARM, 4000, 4800, 5600, END}
CFG = dict(block=4, blocks=4, index_heads=4, index_dim=16)   # set from the command line


class QSAIndexer(nn.Module):
    def __init__(self, width):
        super().__init__()
        h, d = CFG["index_heads"], CFG["index_dim"]
        self.query = nn.Linear(width, h * d, bias=False)
        self.key = nn.Linear(width, d, bias=False)
        self.query_norm = nn.RMSNorm(d)
        self.key_norm = nn.RMSNorm(d)
        # GPT.__init__ initialises `indexer.gate` for DSA; QSA has no head weights and never uses it.
        self.gate = nn.Linear(width, 1)

    def rope(self, x, cos, sin):
        """Partial RoPE: the first half of the channels, frequencies a subset of the main grid."""
        d = x.shape[-1]
        pairs = d // 4
        step = cos.shape[-1] // pairs
        return torch.cat((rotary(x[..., :d // 2], cos[..., ::step][..., :pairs], sin[..., ::step][..., :pairs]),
                          x[..., d // 2:]), -1)

    def project(self, u, cos, sin):
        """Queries [b, t, heads, d] and compressed block keys [b, t // r, d], FP32."""
        b, t, _ = u.shape
        h, d, r = CFG["index_heads"], CFG["index_dim"], CFG["block"]
        q = self.query_norm(self.query(u).float().view(b, t, h, d))
        q = self.rope(q.transpose(1, 2), cos, sin).transpose(1, 2)
        nb = t // r
        key = self.key_norm(self.key(u[:, :nb * r]).float().view(b, nb, r, d).mean(2))
        key = self.rope(key, cos[::r][:nb], sin[::r][:nb])        # position of the block start
        return q, key


def block_scores(q, key):
    """Σ_h ReLU(<q_h, k̄_b>): [b, n, heads, d] × [b, nb, d] -> [b, n, nb] FP32."""
    b, n, h, d = q.shape
    return (q.reshape(b, n * h, d) @ key.transpose(1, 2)).view(b, n, h, -1).relu().sum(2)


def eligible(rows, nb, r, device):
    return (torch.arange(nb, device=device) * r + r - 1)[None] <= rows[:, None]


@torch.no_grad()
def select(q, key, chunk=1024):
    """Token indices [b, t, k·r + r - 1] of each query's top-k complete blocks and its tail, -1 unused."""
    b, t = q.shape[:2]
    r, kb = CFG["block"], CFG["blocks"]
    out = torch.full((b, t, kb * r + r - 1), -1, dtype=torch.int32, device=q.device)
    pos = torch.arange(t, device=q.device)
    offs = torch.arange(r, device=q.device)
    for s in range(0, t, chunk):
        e = min(t, s + chunk)
        rows = pos[s:e]
        hi = e // r
        if hi:
            sc = block_scores(q[:, s:e], key[:, :hi]).masked_fill(~eligible(rows, hi, r, q.device), -torch.inf)
            top = sc.topk(min(kb, hi), dim=-1)
            tok = (top.indices[..., None] * r + offs).flatten(-2)
            ok = torch.isfinite(top.values)[..., None].expand(*top.values.shape, r).flatten(-2)
            out[:, s:e, :tok.size(-1)] = torch.where(ok, tok, -1).int()
        tail = (rows[:, None] + 1) // r * r + torch.arange(r - 1, device=q.device)
        out[:, s:e, kb * r:] = torch.where(tail <= rows[:, None], tail, -1).int()
    return out


def attention(indexer, u, q, k, v, cos, sin, phase, offset):
    """Drop-in replacement for overnight.dsa_attention.attention (same arguments and return)."""
    iq, key = indexer.project(u.detach(), cos, sin)
    aux = u.new_zeros((), dtype=torch.float32)
    r = CFG["block"]
    if phase is not None:
        t = u.shape[1]
        nb = key.shape[1]
        stride = max(1, (t + 31) // 32)
        pos = torch.arange(t, device=u.device)
        rows = pos[offset % stride::stride]
        with torch.no_grad():
            logits = (q[:, :, rows] @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
            target = logits.float().masked_fill(pos[None, :] > rows[:, None], -torch.inf).softmax(-1).mean(1)
            pooled = target[..., :nb * r].reshape(*target.shape[:2], nb, r).amax(-1)
        scores = block_scores(iq[:, rows], key)
        allowed = eligible(rows, nb, r, u.device).expand_as(scores)
        if phase == "sparse":                  # KL only over the blocks the query actually reads
            top = scores.detach().masked_fill(~allowed, -torch.inf).topk(min(CFG["blocks"], nb), dim=-1)
            keep = torch.zeros_like(allowed).scatter_(-1, top.indices, torch.isfinite(top.values))
            allowed = allowed & keep
        p = pooled.masked_fill(~allowed, 0)
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
        log_q = scores.masked_fill(~allowed, -1e9).log_softmax(-1)
        kl = (torch.xlogy(p, p) - p * log_q).sum(-1)
        has = allowed.any(-1)
        aux = (kl * has).sum() / has.sum().clamp_min(1)
    if phase == "dense":
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        y = dsa_module.sparse(q, k, v, select(iq, key))
    return y, aux


def install():
    """Make GPT('dsa') a QSA decoder: its layers build QSAIndexer and call this attention."""
    scratch_lm.LightningIndexer = QSAIndexer
    dsa_module.attention = attention


def load_qsa(path, device="cuda"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    CFG.update(state["qsa"])
    install()
    model = GPT("dsa", state.get("scale", "base"))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def label():
    return f"qsa-base-s723-r{CFG['block']}k{CFG['blocks']}d{CFG['index_dim']}"


def smoke(args):
    """A few updates at every context on random tokens: peak memory under the cap and the reference check."""
    model = GPT("dsa", "base").cuda()
    model.checkpoint_from_length = args.checkpoint_from_length
    parts = optimizers(model)
    rows = []
    for i, (phase, t) in enumerate([("dense", 1024), ("sparse", 1024), ("sparse", 2048), ("dense", 10240),
                                    ("sparse", 10240)]):
        seq = torch.randint(4096, (TOKENS_PER_STEP // t, t + 1), generator=torch.Generator().manual_seed(411 + i))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        metrics = update(model, *parts, seq, args.microbatch, phase, i)
        torch.cuda.synchronize()
        rows.append(dict(phase=phase, context=t, seconds=time.monotonic() - start,
                         peak_mib=torch.cuda.max_memory_allocated() / 2**20, **metrics))
        print(json.dumps(rows[-1]), flush=True)
    # Sparse path against dense attention with the same token mask, one layer, BF16 inputs in FP32.
    from qsa import token_mask
    torch.manual_seed(0)
    b, h, t, d = 2, 8, 300, 64
    q, k, v = (torch.randn(b, h, t, d, device="cuda") for _ in range(3))
    u = torch.randn(b, t, 512, device="cuda")
    ang = torch.outer(torch.arange(t, device="cuda").float(), 10000 ** (-torch.arange(0, d, 2, device="cuda") / d))
    indexer = model.blocks[0].indexer.float()
    iq, key = indexer.project(u, ang.cos(), ang.sin())
    tokens = select(iq, key).long()
    mask = torch.zeros(b, t, t + 1, dtype=torch.bool, device="cuda")
    mask.scatter_(-1, torch.where(tokens >= 0, tokens, t), True)
    mask = mask[..., :t]
    with torch.no_grad():
        q64, k64, v64 = q.double(), k.double(), v.double()          # FP64: the trainer turns on TF32
        ref = ((q64 @ k64.transpose(-1, -2)) * d ** -0.5).masked_fill(~mask[:, None], -torch.inf).softmax(-1) @ v64
        got = dsa_module.sparse(q.contiguous(), k.contiguous(), v.contiguous(), tokens.int())
    causal = not mask.triu(1).any().item()
    expect = token_mask(*_blocks(iq, key), t, CFG["block"])
    check = dict(max_abs_vs_dense_mask=float((got - ref).abs().max()), causal=causal,
                 same_mask_as_qsa_py=bool(torch.equal(mask, expect)))
    print(json.dumps(check), flush=True)
    write_json(RUN / (label() + "-smoke.json"), dict(args=vars(args), cfg=CFG, rows=rows, check=check))


def _blocks(iq, key):
    """Selection in the form of experiments/qsa/qsa.py (indices, valid) for the cross-check."""
    from qsa import NEG
    t, r = iq.shape[1], CFG["block"]
    sc = block_scores(iq, key).masked_fill(~eligible(torch.arange(t, device=iq.device), key.shape[1], r, iq.device),
                                           NEG)
    top = sc.topk(min(CFG["blocks"], sc.size(-1)), dim=-1)
    return top.indices, top.values > NEG / 2


def train(args, folder):
    parent = Path(args.parent)
    roots = {"fineweb": ROOT / "runs/scaling-data/fineweb", "pg19": ROOT / "runs/overnight-scratch/pg19"}
    hashes = {name: digest(path / "manifest.json") for name, path in roots.items()}
    src = {(name, split): Source(path, split, name == "pg19") for name, path in roots.items()
           for split in ("train", "val")}
    parent_cfg = json.loads((parent.parent / "config.json").read_text())
    if parent_cfg["sources"] != hashes or parent_cfg["mode"] != "full" or parent_cfg["scale"] != "base":
        raise ValueError("dense parent recipe or data differs")
    model = GPT("dsa", "base").cuda()
    model.checkpoint_from_length = args.checkpoint_from_length
    main, router, opt, ropt = optimizers(model)
    params = sum(p.numel() for p in model.parameters())
    cfg = dict(mode="qsa", qsa=CFG, scale="base", seed=723, data_seed=19073, steps=END, transfer_step=START,
               sources=hashes, params=params, router_params=sum(p.numel() for p in router),
               read_per_query=f"{CFG['blocks']} blocks of {CFG['block']} + tail of up to {CFG['block'] - 1}",
               warm_steps=WARM, sampled_queries_per_sequence=32, microbatch=args.microbatch,
               checkpoint_from_length=args.checkpoint_from_length, parent=str(parent), parent_sha256=digest(parent),
               main_lr=3e-4, router_warm_lr=1e-3, router_sparse_lr=3e-4)
    write_json(folder / "config.json", cfg)
    (folder / "metrics").mkdir(exist_ok=True)
    state = torch.load(parent, map_location="cpu", weights_only=True)
    if state["step"] != START or state["mode"] != "full":
        raise ValueError("expected the dense step-3200 checkpoint with its optimizer")
    bad = model.load_state_dict(state["model"], strict=False)
    if bad.unexpected_keys or any(".indexer." not in key for key in bad.missing_keys):
        raise ValueError(bad)
    opt.load_state_dict(state["optimizer"])
    del state
    torch.manual_seed(723)
    start = time.monotonic()
    log = (folder / "train.jsonl").open("a", encoding="utf-8")
    for step in range(START + 1, END + 1):
        phase = "dense" if step <= START + WARM else "sparse"
        domain, t = recipe(step)
        seq, _ = src[domain, "train"].windows(t, TOKENS_PER_STEP // t, np.random.default_rng([19073, step]))
        metrics = update(model, main, router, opt, ropt, seq, args.microbatch, phase, step)
        if step % 32 == 0 or step == START + 1:
            row = dict(step=step, phase=phase, context=t, source=domain, seconds=time.monotonic() - start, **metrics)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        if step in SNAPSHOTS:
            scores = evaluate(model, src, 19073)
            payload = dict(model=model.state_dict(), mode="qsa", qsa=dict(CFG), scale="base", seed=723, step=step,
                           params=params, seconds=time.monotonic() - start, predictions=step * TOKENS_PER_STEP,
                           validation=scores)
            save(folder / f"step-{step:06d}.pt", payload)
            write_json(folder / "metrics" / f"step-{step:06d}.json",
                       dict(step=step, phase=phase, seconds=payload["seconds"], validation=scores, **metrics))
            print(json.dumps(dict(step=step, validation={k: v["nll"] for k, v in scores.items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parent", help="dense step-3200 checkpoint with optimizer (the -adam3200 replay)")
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--index-dim", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=10)
    parser.add_argument("--checkpoint-from-length", type=int, default=10240)
    parser.add_argument("--gpu-fraction", type=float, default=0.6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    CFG.update(block=args.block, blocks=args.blocks, index_dim=args.index_dim)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    install()
    torch.manual_seed(723)
    if args.smoke:
        smoke(args)
        return
    folder = RUN / label()
    folder.mkdir(parents=True, exist_ok=True)
    train(args, folder)


if __name__ == "__main__":
    main()
