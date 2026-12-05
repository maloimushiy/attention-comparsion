"""Correctness checks for QSA before training. Run: python checks.py"""
import json
import sys

import torch

from qsa import (NEG, ROOT, QSABlock, SparseRecallModel, block_keep, block_kl, eligible_blocks,
                 gather_attention, gather_index, select_blocks, token_mask)
from recall_model import RecallModel

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CASES = [(64, 4, 4), (70, 4, 3), (64, 1, 16), (64, 8, 2), (64, 16, 1), (37, 16, 1), (9, 4, 4)]


def gather_vs_reference():
    """Fast path against the masked dense reference in FP64: output and gradients by q, k, v."""
    rows = []
    for t, r, k in CASES:
        torch.manual_seed(t * 31 + r)
        block = QSABlock(block=r, k=k).double().to(DEV)
        x = torch.randn(2, t, 128, dtype=torch.float64, device=DEV)
        u, prev, q, kk, v = block.project(x)
        idx, valid = select_blocks(block.index(u, prev), k)
        q, kk, v = (z.detach().requires_grad_() for z in (q, kk, v))
        mask = token_mask(idx, valid, t, r)[:, None]
        scores = (q @ kk.transpose(-1, -2)) * q.size(-1) ** -0.5
        ref = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
        fast = gather_attention(q, kk, v, *gather_index(idx, valid, t, r))
        g = torch.randn_like(ref)
        ref_grads = torch.autograd.grad(ref, (q, kk, v), g)
        fast_grads = torch.autograd.grad(fast, (q, kk, v), g)
        err = [(ref - fast).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(ref_grads, fast_grads)]
        rows.append(dict(t=t, r=r, k=k, out=err[0], dq=err[1], dk=err[2], dv=err[3], ok=max(err) < 1e-10))
    return rows


def selection_shape():
    """Exactly min(k, complete blocks) valid blocks per query, all complete; tail of (i+1) mod r keys."""
    rows = []
    for t, r, k in CASES:
        torch.manual_seed(t + r)
        block = QSABlock(block=r, k=k).double().to(DEV)
        x = torch.randn(3, t, 128, dtype=torch.float64, device=DEV)
        u, prev, *_ = block.project(x)
        idx, valid = select_blocks(block.index(u, prev), k)
        i = torch.arange(t, device=DEV)
        complete = (i + 1) // r
        count_ok = torch.equal(valid.sum(-1), complete.clamp_max(k).expand(3, -1))
        chosen_complete = (~valid | (idx * r + r - 1 <= i[:, None])).all().item()
        mask = token_mask(idx, valid, t, r)
        causal = not mask.triu(1).any().item()
        tail = mask & ~torch.cat((block_keep(idx, valid, t // r).repeat_interleave(r, -1),
                                  torch.zeros(3, t, t - t // r * r, dtype=torch.bool, device=DEV)), -1)
        tail_ok = torch.equal(tail.sum(-1), ((i + 1) % r).expand(3, -1))
        reads = mask.sum(-1)
        budget_ok = (reads <= k * r + r - 1).all().item()
        rows.append(dict(t=t, r=r, k=k, count=count_ok, complete=chosen_complete, causal=causal,
                         tail=tail_ok, budget=budget_ok, max_reads=reads.max().item(),
                         ok=count_ok and chosen_complete and causal and tail_ok and budget_ok))
    return rows


def model_causality():
    """Changing tokens after position p leaves every output up to p unchanged (FP64, both paths)."""
    rows = []
    for r, k in ((1, 16), (4, 4), (16, 1)):
        torch.manual_seed(r)
        model = SparseRecallModel("qsa", block=r, k=k).double().to(DEV)
        t, p = 96, 50
        x = torch.randint(0, 1024, (2, t), device=DEV)
        y = x.clone()
        y[:, p + 1:] = torch.randint(0, 1024, (2, t - p - 1), device=DEV)
        pos = torch.arange(t, device=DEV).expand(2, -1)
        for mode, backend in (("train", "reference"), ("eval", "reference"), ("eval", "gather")):
            model.train(mode == "train")
            for b in model.blocks:
                b.sparse_backend = backend
            with torch.no_grad():
                a, b_ = model(x, pos)[0], model(y, pos)[0]
            diff = (a[:, :p + 1] - b_[:, :p + 1]).abs().max().item()
            later = (a[:, p + 1:] - b_[:, p + 1:]).abs().max().item()
            rows.append(dict(r=r, k=k, mode=mode, backend=backend, past_diff=diff, future_diff=later,
                             ok=diff == 0 and later > 0))
    return rows


def kl_zero():
    """KL is zero when the indexer distribution equals the pooled teacher, positive otherwise."""
    torch.manual_seed(0)
    t, r = 32, 4
    target = torch.randn(2, t, t, dtype=torch.float64).masked_fill(torch.ones(t, t).triu(1).bool(), float("-inf"))
    target = target.softmax(-1)
    pooled = target.reshape(2, t, t // r, r).amax(-1)
    allowed = eligible_blocks(t, r).expand(2, -1, -1)
    match = torch.where(allowed, pooled.clamp_min(1e-300).log(), torch.full_like(pooled, NEG))
    other = torch.where(allowed, torch.randn_like(pooled), torch.full_like(pooled, NEG))
    return dict(match=block_kl(target, match, r).item(), random=block_kl(target, other, r).item(),
                ok=abs(block_kl(target, match, r).item()) < 1e-12 and block_kl(target, other, r).item() > 0)


def dsa_same_init():
    """`dsa` here has exactly the weights of the repository RecallModel("dsa") for the same seed."""
    torch.manual_seed(73)
    ours = SparseRecallModel("dsa").state_dict()
    torch.manual_seed(73)
    repo = RecallModel("dsa").state_dict()
    same = ours.keys() == repo.keys() and all(torch.equal(ours[n], repo[n]) for n in ours)
    return dict(tensors=len(ours), ok=same)


def r1_is_token_topk():
    """With r = 1 every complete block is one token: selection = top-k tokens j <= i."""
    torch.manual_seed(5)
    block = QSABlock(block=1, k=16).double().to(DEV)
    x = torch.randn(2, 80, 128, dtype=torch.float64, device=DEV)
    u, prev, *_ = block.project(x)
    scores = block.index(u, prev)
    idx, valid = select_blocks(scores, 16)
    future = torch.ones(80, 80, dtype=torch.bool, device=DEV).triu(1)
    ref = scores.masked_fill(future, NEG).topk(16, -1)
    mask = token_mask(idx, valid, 80, 1)
    ref_mask = torch.zeros_like(mask).scatter_(-1, ref.indices, ref.values > NEG / 2)
    return dict(ok=torch.equal(mask, ref_mask))


def main():
    report = dict(device=str(DEV), gather=gather_vs_reference(), selection=selection_shape(),
                  causality=model_causality(), kl=kl_zero(), dsa_init=dsa_same_init(), r1=r1_is_token_topk())
    ok = (all(r["ok"] for key in ("gather", "selection", "causality") for r in report[key])
          and all(report[key]["ok"] for key in ("kl", "dsa_init", "r1")))
    report["all_ok"] = ok
    out = ROOT / "results/qsa/checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
