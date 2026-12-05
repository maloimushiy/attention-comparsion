"""Prefill and decode cost of QSA against full attention and the repository DSA, 512 to 32K tokens.

Operator level, as results/attention-regimes/sparse-decode/ops.json: synthetic BF16 activations,
one attention layer, projections excluded. Both sparse methods compute indexer scores with
PyTorch matmuls (prefill in chunks of 1024 queries, scoring only keys up to the chunk end), select
with torch.topk and read the chosen keys with the repository Triton kernel (sparse_read).
Full attention is causal SDPA for prefill and SDPA over the whole cache for decode.

    python bench.py    # results/qsa/bench-checks.json, bench-prefill.csv, bench-decode.csv
"""
import csv
import json

import torch
import torch.nn.functional as F
import triton

from qsa import ROOT, NEG, select_blocks, token_mask
from sparse_read import sparse_cached_read, sparse_read

SHAPES = {"mqar": (4, 32), "lm": (16, 64)}       # main attention heads × head size
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
DECODE_BATCHES = (1, 16)
CHUNK = 1024
BUDGET = 16
INDEX_HEADS = 4
QSA = [(r, d) for d in (16, 32, 64) for r in (1, 4, 8, 16)]
OUT = ROOT / "results/qsa"


# ---------- selection ----------

def dsa_select(iq, gate, ik, k=BUDGET):
    """Repository DSA indexer: iq [b,t,2,16], gate [b,t,2], ik [b,t,16] -> top-k token indices [b,t,k]."""
    b, t, heads, dim = iq.shape
    out = torch.empty(b, t, k, dtype=torch.int64, device=iq.device)
    pos = torch.arange(t, device=iq.device)
    for s in range(0, t, CHUNK):
        e = min(t, s + CHUNK)
        sc = (iq[:, s:e].reshape(b, (e - s) * heads, dim) @ ik[:, :e].transpose(1, 2)).view(b, e - s, heads, e)
        sc = (sc.relu() * gate[:, s:e, :, None]).sum(2).float()
        sc = sc.masked_fill(pos[None, :e] > pos[s:e, None], float("-inf"))
        out[:, s:e] = sc.topk(min(k, e), dim=-1).indices
    return out


def qsa_keys(ik, r):
    """Compressed indexer keys [b, t//r, D]: block mean, then RMSNorm."""
    b, t, dim = ik.shape
    nb = t // r
    return F.rms_norm(ik[:, :nb * r].reshape(b, nb, r, dim).float().mean(2), (dim,)).to(ik.dtype)


def qsa_select(iq, keys, r, k):
    """QSA selection for every query: token indices [b, t, k·r + r - 1] of chosen blocks and the tail, -1 unused."""
    b, t, heads, dim = iq.shape
    qn = F.rms_norm(iq.float(), (dim,)).to(iq.dtype)
    out = torch.full((b, t, k * r + r - 1), -1, dtype=torch.int64, device=iq.device)
    pos = torch.arange(t, device=iq.device)
    offs = torch.arange(r, device=iq.device)
    for s in range(0, t, CHUNK):
        e = min(t, s + CHUNK)
        c, eb = e - s, e // r                      # blocks complete for the chunk's last query
        if eb:
            sc = (qn[:, s:e].reshape(b, c * heads, dim) @ keys[:, :eb].transpose(1, 2)).view(b, c, heads, eb)
            sc = sc.relu().sum(2).float()
            last = torch.arange(eb, device=iq.device) * r + r - 1
            sc = sc.masked_fill(last[None] > pos[s:e, None], float("-inf"))
            top = sc.topk(min(k, eb), dim=-1)
            tok = (top.indices[..., None] * r + offs).flatten(-2)
            ok = (top.values > float("-inf"))[..., None].expand(*top.values.shape, r).flatten(-2)
            out[:, s:e, :tok.size(-1)] = torch.where(ok, tok, -1)
        tail = (pos[s:e, None] + 1) // r * r + torch.arange(r - 1, device=iq.device)
        out[:, s:e, k * r:] = torch.where(tail <= pos[s:e, None], tail, -1)
    return out


# ---------- decode ----------

def dsa_decode_select(iq1, gate1, ik, k=BUDGET):
    """iq1 [b,2,16], gate1 [b,2], cached ik [b,t,16] -> [b,k] for the query at position t - 1."""
    return ((iq1 @ ik.transpose(1, 2)).relu() * gate1[..., None]).sum(1).float().topk(k, -1).indices


def qsa_decode_select(iq1, keys, r, k, tail):
    """iq1 [b,H,D], cached compressed keys [b,nb,D] -> token indices [b, k·r + r - 1]."""
    dim = iq1.size(-1)
    qn = F.rms_norm(iq1.float(), (dim,)).to(iq1.dtype)
    top = (qn @ keys.transpose(1, 2)).relu().sum(1).float().topk(k, -1).indices
    tok = (top[..., None] * r + torch.arange(r, device=iq1.device)).flatten(-2)
    return torch.cat((tok, tail.expand(iq1.size(0), -1)), -1)


def decode_tail(t, r, device):
    """Tail of the query at position t - 1, padded with -1 to r - 1 entries."""
    tail = t // r * r + torch.arange(r - 1, device=device)
    return torch.where(tail <= t - 1, tail, -1)


# ---------- inputs ----------

def make(shape, b, t, variant, dtype=torch.bfloat16, seed=0):
    h, d = SHAPES[shape]
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device="cuda", dtype=dtype, generator=g)  # noqa: E731
    x = dict(q=rnd(b, h, t, d), k=rnd(b, h, t, d), v=rnd(b, h, t, d))
    if variant[0] == "dsa":
        x.update(iq=rnd(b, t, 2, 16), gate=rnd(b, t, 2), ik=rnd(b, t, 16))
    elif variant[0] == "qsa":
        x.update(iq=rnd(b, t, INDEX_HEADS, variant[2]), ik=rnd(b, t, variant[2]))
    return x


def variants():
    return [("full",), ("dsa",)] + [("qsa", r, d) for r, d in QSA]


def label(v):
    return v[0] if v[0] != "qsa" else f"qsa-r{v[1]}" + ("" if v[2] == 16 else f"-d{v[2]}")


# ---------- checks ----------

def reference(q, k, v, allowed):
    sc = (q.double() @ k.double().transpose(-1, -2)) * q.size(-1) ** -0.5
    return sc.masked_fill(~allowed, float("-inf")).softmax(-1) @ v.double()


@torch.inference_mode()
def checks():
    """FP32 bench paths against FP64 masked attention with the selection of qsa.py / recall_model."""
    rows = []
    for t in (300, 1500):                                   # 1500 spans two prefill chunks
        x = make("mqar", 2, t, ("dsa",), torch.float32, seed=t)
        idx = dsa_select(x["iq"], x["gate"], x["ik"])
        sc = (x["iq"].transpose(1, 2) @ x["ik"].transpose(1, 2)[:, None]).relu()
        sc = (sc * x["gate"].transpose(1, 2)[..., None]).sum(1)
        future = torch.ones(t, t, dtype=torch.bool, device="cuda").triu(1)
        ref_idx = sc.masked_fill(future, -1e9).topk(BUDGET, -1).indices
        allowed = torch.zeros(2, t, t, dtype=torch.bool, device="cuda").scatter_(-1, ref_idx, True) & ~future
        out = sparse_read(x["q"], x["k"], x["v"], idx)
        dec = sparse_cached_read(x["q"][:, :, -1:], x["k"], x["v"],
                                 dsa_decode_select(x["iq"][:, -1], x["gate"][:, -1], x["ik"]), t - 1)
        ref = reference(x["q"], x["k"], x["v"], allowed[:, None])
        got = torch.zeros_like(allowed).scatter_(-1, idx, True) & ~future
        rows.append(dict(model="dsa", t=t, same_selection=bool(torch.equal(got, allowed)),
                         prefill_err=(out.double() - ref).abs().max().item(),
                         decode_err=(dec.double() - ref[:, :, -1:]).abs().max().item()))
        for r, d in ((1, 16), (4, 16), (8, 32), (16, 64)):
            k_blocks = BUDGET // r
            x = make("mqar", 2, t, ("qsa", r, d), torch.float32, seed=t + r)
            keys = qsa_keys(x["ik"], r)
            tokens = qsa_select(x["iq"], keys, r, k_blocks)
            qn = F.rms_norm(x["iq"], (d,))
            nb = t // r
            sc = (qn.transpose(1, 2) @ keys.transpose(1, 2)[:, None]).relu().sum(1)
            last = torch.arange(nb, device="cuda") * r + r - 1
            sc = sc.masked_fill(last[None] > torch.arange(t, device="cuda")[:, None], NEG)
            allowed = token_mask(*select_blocks(sc, k_blocks), t, r)
            out = sparse_read(x["q"], x["k"], x["v"], tokens)
            dec_idx = qsa_decode_select(x["iq"][:, -1], keys, r, k_blocks, decode_tail(t, r, "cuda"))
            dec = sparse_cached_read(x["q"][:, :, -1:], x["k"], x["v"], dec_idx, t - 1)
            ref = reference(x["q"], x["k"], x["v"], allowed[:, None])
            got = torch.zeros(2, t, t + 1, dtype=torch.bool, device="cuda")
            got = got.scatter_(-1, torch.where(tokens >= 0, tokens, t), True)[..., :t]  # -1 -> spare column
            rows.append(dict(model=f"qsa-r{r}-d{d}", t=t, same_selection=bool(torch.equal(got, allowed)),
                             prefill_err=(out.double() - ref).abs().max().item(),
                             decode_err=(dec.double() - ref[:, :, -1:]).abs().max().item()))
    for row in rows:
        row["ok"] = row["same_selection"] and row["prefill_err"] < 3e-6 and row["decode_err"] < 3e-6
    return rows


# ---------- timing ----------

_FLUSH = None


def ms(fn, graph=False, budget_ms=400, min_reps=10, max_reps=200):
    """Median and 20/80 percentiles in ms.

    Eager (prefill): CUDA events around each call, L2 flushed before every call, at least
    `min_reps` calls. Graph (decode): triton's CUDA-graph timer, many calls per replay.
    """
    global _FLUSH
    if graph:
        return triton.testing.do_bench_cudagraph(fn, rep=100, quantiles=[0.5, 0.2, 0.8])
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20 // 4, dtype=torch.int32, device="cuda")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    reps = int(min(max_reps, max(min_reps, budget_ms / max(start.elapsed_time(end), 1e-3))))
    times = []
    for _ in range(reps):
        _FLUSH.zero_()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    t = torch.tensor(times)
    return [t.quantile(q).item() for q in (0.5, 0.2, 0.8)]


def peak_mib(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def prefill_fns(v, x):
    if v[0] == "full":
        return dict(total=lambda: F.scaled_dot_product_attention(x["q"], x["k"], x["v"], is_causal=True))
    if v[0] == "dsa":
        idx = dsa_select(x["iq"], x["gate"], x["ik"])
        return dict(total=lambda: sparse_read(x["q"], x["k"], x["v"], dsa_select(x["iq"], x["gate"], x["ik"])),
                    index=lambda: dsa_select(x["iq"], x["gate"], x["ik"]),
                    read=lambda: sparse_read(x["q"], x["k"], x["v"], idx))
    r, k = v[1], BUDGET // v[1]
    tokens = qsa_select(x["iq"], qsa_keys(x["ik"], r), r, k)
    return dict(total=lambda: sparse_read(x["q"], x["k"], x["v"], qsa_select(x["iq"], qsa_keys(x["ik"], r), r, k)),
                index=lambda: qsa_select(x["iq"], qsa_keys(x["ik"], r), r, k),
                read=lambda: sparse_read(x["q"], x["k"], x["v"], tokens))


def decode_fns(v, x, t):
    q1 = x["q"][:, :, -1:].contiguous()
    if v[0] == "full":
        return dict(total=lambda: F.scaled_dot_product_attention(q1, x["k"], x["v"]))
    if v[0] == "dsa":
        iq1, g1 = x["iq"][:, -1].contiguous(), x["gate"][:, -1].contiguous()
        idx = dsa_decode_select(iq1, g1, x["ik"])
        return dict(total=lambda: sparse_cached_read(q1, x["k"], x["v"], dsa_decode_select(iq1, g1, x["ik"]), t - 1),
                    index=lambda: dsa_decode_select(iq1, g1, x["ik"]),
                    read=lambda: sparse_cached_read(q1, x["k"], x["v"], idx, t - 1))
    r, k = v[1], BUDGET // v[1]
    iq1, keys, tail = x["iq"][:, -1].contiguous(), qsa_keys(x["ik"], r), decode_tail(t, r, "cuda")
    idx = qsa_decode_select(iq1, keys, r, k, tail)
    return dict(total=lambda: sparse_cached_read(q1, x["k"], x["v"], qsa_decode_select(iq1, keys, r, k, tail), t - 1),
                index=lambda: qsa_decode_select(iq1, keys, r, k, tail),
                read=lambda: sparse_cached_read(q1, x["k"], x["v"], idx, t - 1))


def cache_bytes_per_token(v, shape):
    """BF16 cache per token and layer: main K and V plus what the indexer keeps."""
    h, d = SHAPES[shape]
    extra = {"full": 0, "dsa": 16}.get(v[0], v[2] / v[1] if v[0] == "qsa" else 0)
    return 2 * (2 * h * d + extra)


@torch.inference_mode()
def main():
    rows = checks()
    info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                cuda=torch.version.cuda, chunk=CHUNK, budget=BUDGET, index_heads=INDEX_HEADS)
    (OUT / "bench-checks.json").write_text(json.dumps(dict(**info, checks=rows, all_ok=all(r["ok"] for r in rows)),
                                                      indent=1) + "\n", encoding="utf-8")
    if not all(r["ok"] for r in rows):
        raise SystemExit("bench checks failed: see results/qsa/bench-checks.json")
    print("checks ok", flush=True)
    prefill, decode = [], []
    for repeat in (0, 1):                                   # second pass in reverse order
        order = variants() if repeat == 0 else variants()[::-1]
        for shape in SHAPES:
            for t in LENGTHS:
                for v in order:
                    x = make(shape, 1, t, v)
                    fns = prefill_fns(v, x)
                    row = dict(repeat=repeat, shape=shape, model=label(v), length=t, batch=1,
                               peak_mib=peak_mib(fns["total"]))
                    for part, fn in fns.items():
                        p50, p20, p80 = ms(fn)
                        row.update({f"{part}_ms": p50, f"{part}_p20_ms": p20, f"{part}_p80_ms": p80})
                    prefill.append(row)
                    del x, fns
                    for b in DECODE_BATCHES:
                        x = make(shape, b, t, v)
                        row = dict(repeat=repeat, shape=shape, model=label(v), length=t, batch=b,
                                   cache_mib=b * t * cache_bytes_per_token(v, shape) / 2**20)
                        for part, fn in decode_fns(v, x, t).items():
                            p50, p20, p80 = ms(fn, graph=True)
                            row.update({f"{part}_us": 1000 * p50, f"{part}_p20_us": 1000 * p20,
                                        f"{part}_p80_us": 1000 * p80})
                        decode.append(row)
                        del x
                    torch.cuda.empty_cache()
                print(f"pass {repeat} {shape} {t} done", flush=True)
    for name, data in (("bench-prefill.csv", prefill), ("bench-decode.csv", decode)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    (OUT / "bench-env.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
