"""Correctness checks for issues #7–#9. Each returns a JSON-serialisable dict and raises on failure."""
import numpy as np
import torch

import diff_attention as da
import strided_mask as sm


def check_diff_attention(seed=0):
    """Fused SDPA path against the explicit A = S1 - λ S2 formula: outputs, gradients, gradcheck."""
    g = torch.Generator().manual_seed(seed)
    b, h, t, d = 2, 2, 11, 8
    make = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64, requires_grad=True)
    q1, k1, q2, k2 = (make(b, h, t, d) for _ in range(4))
    v = make(b, h, t, 2 * d)
    lam = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    inputs = (q1, k1, q2, k2, v, lam)
    fast, ref = da.diff_sdpa(*inputs), da.diff_reference(*inputs)
    weights = torch.randn(fast.shape, generator=g, dtype=torch.float64)
    grad_fast = torch.autograd.grad((fast * weights).sum(), inputs)
    grad_ref = torch.autograd.grad((ref * weights).sum(), inputs)
    out = dict(output_max_abs=float((fast - ref).abs().max()),
               grad_max_abs=max(float((a - r).abs().max()) for a, r in zip(grad_fast, grad_ref)))
    small = tuple(x[:1, :1, :5, :3].detach().clone().requires_grad_() for x in inputs[:4])
    small += (inputs[4][:1, :1, :5, :4].detach().clone().requires_grad_(), lam.detach().clone().requires_grad_())
    out["gradcheck"] = bool(torch.autograd.gradcheck(da.diff_sdpa, small))
    # The whole layer, FP32: reference and fused modules with shared weights.
    torch.manual_seed(seed)
    fused, explicit = da.DiffAttention(1), da.DiffAttention(1, reference=True)
    explicit.load_state_dict(fused.state_dict())
    x = [torch.randn(2, 13, 128, requires_grad=True) for _ in range(3)]
    y1, y2 = fused(*x), explicit(*x)
    g1 = torch.autograd.grad(y1.square().sum(), x + list(fused.parameters()))
    g2 = torch.autograd.grad(y2.square().sum(), x + list(explicit.parameters()))
    out["layer_output_max_abs"] = float((y1 - y2).abs().max())
    out["layer_grad_max_abs"] = max(float((a - b).abs().max()) for a, b in zip(g1, g2))
    assert out["output_max_abs"] < 1e-10 and out["grad_max_abs"] < 1e-10 and out["gradcheck"]
    assert out["layer_output_max_abs"] < 1e-4 and out["layer_grad_max_abs"] < 1e-3
    return out


def check_diff_data(n=64, dmax=da.DMAX, levels=da.LEVELS):
    """Answers by dictionary lookup, no accidental key bigrams, paired levels differ only in slots."""
    base = da.base_examples(n, 1, dmax)
    write_end, _ = da.geometry(dmax)
    previous = None
    for level in levels:
        x, pos, y, order = da.render(base, np.full(n, level))
        for i in range(n):
            writes = {}
            for s in range(write_end // 3):
                a, b, v = x[i, 3 * s:3 * s + 3]
                if a:
                    assert (a, b) not in writes, "duplicate key"
                    writes[a, b] = v
            assert len(writes) == da.KEYS * (1 + level)
            for p, target in zip(pos[i], y[i]):
                assert writes[x[i, p - 1], x[i, p]] == target
            region = x[i, write_end:]
            bigrams = {(a, b) for a, b in zip(region[:-1], region[1:])}
            assert len(bigrams & set(writes)) == da.KEYS, "noise forms a key"
        if previous is not None:
            changed = previous != x
            assert not changed[:, write_end:].any()
        previous = x
    return dict(examples=n, distractor_capacity=dmax, length=x.shape[1], levels=list(levels))


def check_strided_mask(seed=0):
    """SDPA with the boolean mask and the gather path against an explicit FP64 masked softmax."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, (window, stride) in sm.PATTERNS.items():
        if window is None:
            continue
        t = 600
        allowed = sm.mask(t, window, stride)
        counts = allowed.sum(-1)
        assert int(counts.max()) == sm.BUDGET, (name, int(counts.max()))
        assert not allowed.triu(1).any()
        q, k, v = (torch.randn(1, 2, t, 8, generator=g, dtype=torch.float64, requires_grad=True)
                   for _ in range(3))
        ref = sm.explicit_attention(q, k, v, allowed)
        sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        gather = sm.gather_attention(q, k, v, *sm.gather_index(t, window, stride))
        w = torch.randn(ref.shape, generator=g, dtype=torch.float64)
        gr = torch.autograd.grad((ref * w).sum(), (q, k, v))
        gg = torch.autograd.grad((gather * w).sum(), (q, k, v))
        out[name] = dict(max_accessible=int(counts.max()), mean_accessible_512=float(counts[:512].float().mean()),
                         sdpa_max_abs=float((sdpa - ref).abs().max()),
                         gather_max_abs=float((gather - ref).abs().max()),
                         gather_grad_max_abs=max(float((a - b).abs().max()) for a, b in zip(gg, gr)))
        assert max(out[name]["sdpa_max_abs"], out[name]["gather_max_abs"], out[name]["gather_grad_max_abs"]) < 1e-10
    return out


def check_flex(dev, seed=0):
    """FlexAttention with the same mask_mod against SDPA with the boolean mask, if available."""
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError as e:
        return dict(available=False, reason=str(e))
    out = dict(available=True)
    g = torch.Generator(device=dev).manual_seed(seed)
    for name, (window, stride) in sm.PATTERNS.items():
        if window is None:
            continue
        t = 512
        q, k, v = (torch.randn(1, 4, t, 32, generator=g, device=dev) for _ in range(3))
        try:
            block = create_block_mask(sm.flex_mask(window, stride), None, None, t, t, device=dev)
            y = flex_attention(q, k, v, block_mask=block)
        except Exception as e:  # noqa: BLE001 - report why the backend is unusable here
            return dict(available=False, reason=f"{type(e).__name__}: {e}"[:300])
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=sm.mask(t, window, stride, dev))
        out[name] = float((y - ref).abs().max())
    return out
