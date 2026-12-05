"""Issue #1: full attention through SDPA against an explicit softmax.

1. Operator: every SDPA backend (flash, efficient, cuDNN, math) and an explicit softmax in FP32, BF16
   and FP16 against an explicit FP64 reference: output and gradients by q, k, v. Causal prefill,
   decode (one query over a cache), lengths that are not block multiples, GQA and MQA. In FP16 and
   BF16 a backend passes when its error is at most twice the error of the explicit softmax in the
   same dtype (the FlashAttention test criterion); in FP32 it may instead stay within the default
   torch.testing tolerances (atol 1e-5, rtol 1.3e-6). Also records which kernel `auto` picks.
2. The team model (attention_lab at revision 3670006, branch lemeshev): `full`, `gqa` and `mqa` with
   sdpa_backend auto, flash and math give the same logits, and prefill + step decode reproduces
   the full forward pass.

    PYTHONPATH=../igor python experiments/full_attention/check.py     # results/full-attention/checks.json
"""
import argparse
import json
import platform
import re
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/full-attention"
BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
# name: batch, query heads, kv heads, query length, kv length, head size, causal
CASES = {
    "prefill 512, 4×32": (4, 4, 4, 512, 512, 32, True),
    "prefill 2048, 8×64": (1, 8, 8, 2048, 2048, 64, True),
    "prefill 1000, 4×64 (not a block multiple)": (2, 4, 4, 1000, 1000, 64, True),
    "prefill 17, 4×32 (shorter than a block)": (3, 4, 4, 17, 17, 32, True),
    "GQA prefill 1024, 8 q / 2 kv heads × 64": (2, 8, 2, 1024, 1024, 64, True),
    "MQA prefill 1024, 8 q / 1 kv head × 64": (2, 8, 1, 1024, 1024, 64, True),
    "decode 1 query over 4096, 8×64": (8, 8, 8, 1, 4096, 64, False),
    "GQA decode 1 query over 4096, 8 q / 2 kv": (8, 8, 2, 1, 4096, 64, False),
}


def limit_resources(gpu_fraction=0.6, threads=4):
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


def explicit(q, k, v, causal):
    """softmax(q kᵀ / √d) v in the inputs' dtype, kv heads repeated for GQA/MQA."""
    if k.size(1) != q.size(1):
        k, v = (z.repeat_interleave(q.size(1) // z.size(1), dim=1) for z in (k, v))
    scores = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    if causal:
        t, s = scores.shape[-2:]
        scores = scores.masked_fill(torch.ones(t, s, dtype=torch.bool, device=q.device).triu(s - t + 1),
                                    float("-inf"))
    return scores.softmax(-1) @ v


def why(caught, error):
    """The specific reasons from PyTorch's UserWarnings, without the generic 'X not used because'
    lines and without the backends that sdpa_kernel itself switched off."""
    lines = []
    for w in caught:
        text = re.sub(r"\s*\(Triggered internally at .*", "", str(w.message).splitlines()[0]).strip()
        if text.endswith("because:") or "runtime disabled" in text:
            continue
        lines.append(text)
    return "; ".join(dict.fromkeys(lines))[:300] or str(error).splitlines()[0][:160]


AUTO_NAMES = {int(getattr(SDPBackend, n)): n.lower() for n in
              ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH") if hasattr(SDPBackend, n)}


def auto_choice(q, k, v, causal):
    """The kernel PyTorch's default dispatch picks for these inputs."""
    choice = torch._fused_sdp_choice(q, k, v, None, 0.0, causal, enable_gqa=q.size(1) != k.size(1))
    return AUTO_NAMES.get(int(choice), str(choice))


def run(fn, q, k, v, g):
    """Output and gradients by q, k, v of fn for the upstream gradient g."""
    q, k, v = (z.detach().requires_grad_() for z in (q, k, v))
    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), g.to(out.dtype))
    return [out.detach().double(), *(x.double() for x in grads)]


def operator_checks(dev):
    rows = []
    for case, (b, hq, hk, t, s, d, causal) in CASES.items():
        gen = torch.Generator(device=dev).manual_seed(hash(case) % 2**31)
        q64 = torch.randn(b, hq, t, d, device=dev, dtype=torch.float64, generator=gen)
        k64 = torch.randn(b, hk, s, d, device=dev, dtype=torch.float64, generator=gen)
        v64 = torch.randn(b, hk, s, d, device=dev, dtype=torch.float64, generator=gen)
        g64 = torch.randn(b, hq, t, d, device=dev, dtype=torch.float64, generator=gen)
        ref = run(lambda q, k, v: explicit(q, k, v, causal), q64, k64, v64, g64)
        scale = [r.abs().max().item() for r in ref]
        for dname, dtype in DTYPES.items():
            q, k, v = (z.to(dtype) for z in (q64, k64, v64))
            base = run(lambda q, k, v: explicit(q, k, v, causal), q, k, v, g64)
            base_err = [(x - r).abs().max().item() for x, r in zip(base, ref)]
            rows.append(dict(case=case, dtype=dname, backend="explicit", supported=True,
                             auto_picks=auto_choice(q, k, v, causal),
                             **{f"err_{n}": e for n, e in zip(("out", "dq", "dk", "dv"), base_err)}, ok=True))
            for bname, backend in BACKENDS.items():
                row = dict(case=case, dtype=dname, backend=bname)
                try:
                    with warnings.catch_warnings(record=True) as caught, sdpa_kernel(backend):
                        warnings.simplefilter("always")
                        got = run(lambda q, k, v: F.scaled_dot_product_attention(
                            q, k, v, is_causal=causal, enable_gqa=hq != hk), q, k, v, g64)
                except RuntimeError as e:
                    row.update(supported=False, reason=why(caught, e))
                    rows.append(row)
                    continue
                err = [(x - r).abs().max().item() for x, r in zip(got, ref)]
                fp32 = dtype == torch.float32
                row.update(supported=True, **{f"err_{n}": e for n, e in zip(("out", "dq", "dk", "dv"), err)},
                           worst_ratio_to_explicit=max(e / max(be, 1e-300) for e, be in zip(err, base_err)),
                           ok=all(e <= 2 * be or (fp32 and e <= 1e-5 + 1.3e-6 * sc)
                                  for e, be, sc in zip(err, base_err, scale)))
                rows.append(row)
    return rows


def decode_vs_forward(model, tokens, prefix=500, last=511):
    """Logits of positions prefix-1..last-1 from prefill + step against the same positions of the forward pass."""
    y, cache = model.prefill(tokens[:, :prefix], capacity=tokens.size(1))
    steps = [y[:, -1]]
    for i in range(prefix, last):
        y, cache = model.step(tokens[:, i:i + 1], cache, i)
        steps.append(y[:, -1])
    return torch.stack(steps, 1).float()


def model_checks(dev):
    """attention_lab.model: backends agree, cached decode reproduces the forward pass (BF16 and FP32)."""
    from attention_lab.model import Config, Model
    rows = []
    tokens = torch.randint(0, 1024, (8, 512), device=dev, generator=torch.Generator(device=dev).manual_seed(1))

    def build(arch, backend):
        torch.manual_seed(73)
        return Model(Config(arch, sdpa_backend=backend)).to(dev).eval()

    for arch in ("full", "gqa", "mqa"):
        logits = {}
        for backend in ("auto", "flash", "math"):
            for dtype in ("bfloat16 autocast", "float32"):
                row = dict(model=arch, backend=backend, dtype=dtype, check="prefill + step vs forward")
                try:
                    with warnings.catch_warnings(record=True) as caught, torch.no_grad(), \
                            torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype != "float32"):
                        warnings.simplefilter("always")
                        model = build(arch, backend)
                        forward = model(tokens)[0].float()
                        decoded = decode_vs_forward(model, tokens)
                except RuntimeError as e:
                    rows.append(dict(row, supported=False, reason=why(caught, e)))
                    continue
                if dtype != "float32":
                    logits[backend] = forward
                full = forward[:, 499:511]
                rows.append(dict(row, supported=True, max_abs=float((decoded - full).abs().max()),
                                 argmax_agreement=float((decoded.argmax(-1) == full.argmax(-1)).float().mean())))
        for backend in ("flash", "math"):
            if backend in logits:
                rows.append(dict(model=arch, backend=f"{backend} vs auto", dtype="bfloat16 autocast",
                                 check="forward logits", supported=True,
                                 max_abs=float((logits[backend] - logits["auto"]).abs().max()),
                                 argmax_agreement=float((logits[backend].argmax(-1)
                                                         == logits["auto"].argmax(-1)).float().mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu-fraction", type=float, default=0.6)
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    dev = torch.device("cuda")
    meta = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                capability=list(torch.cuda.get_device_capability()))
    operator = operator_checks(dev)
    try:
        team = model_checks(dev)
    except ImportError as e:
        team = [dict(error=f"attention_lab not importable ({e}); add the lemeshev checkout to PYTHONPATH")]
    report = dict(meta=meta, operator=operator, team_model=team,
                  operator_ok=all(r["ok"] for r in operator if r.get("supported")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in operator:
        if r["backend"] != "explicit":
            status = ("ok" if r["ok"] else "FAIL") if r["supported"] else "n/a"
            print(f"{r['case'][:28]:28s} {r['dtype']:8s} {r['backend']:9s} {status:4s} "
                  + (f"out {r['err_out']:.1e} dq {r['err_dq']:.1e} ratio {r['worst_ratio_to_explicit']:.2f}"
                     if r["supported"] else r["reason"][:60]))
    for r in team:
        print(r)
    print("operator ok:", report["operator_ok"])


if __name__ == "__main__":
    main()
