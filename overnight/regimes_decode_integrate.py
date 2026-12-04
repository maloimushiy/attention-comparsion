"""Check prefill candidates and time the selected exact implementation against dense SDPA."""

import argparse
import json
import time
from functools import partial
from pathlib import Path
from statistics import mean

import torch
from regimes_decode import StaticBlock, clear, timing
from regimes_decode_prefill import parity, shared_prefill
from scratch_cache import prefill
from scratch_lm import load_gpt


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    implementations = {
        "reuse": shared_prefill,
        "no_empty_pad": partial(shared_prefill, avoid_empty_pad=True),
        "fused_window": partial(
            shared_prefill, avoid_empty_pad=True, fused_window=True
        ),
    }

    def load(mode):
        path = f"runs/overnight-scaling/{mode}-base-s723/step-006400.pt"
        return load_gpt(path, "cuda").bfloat16().eval()

    def save():
        result["seconds"] = time.perf_counter() - start
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.output)

    def inputs(b, t, seed):
        g = torch.Generator(device="cuda").manual_seed(seed + b + t)
        return torch.randint(0, 4096, (b, t), generator=g, device="cuda")

    result = {"screen": [], "requests": []}
    model = load("hybrid")
    for i, seed in enumerate((2901, 2902)):
        fns = list(implementations.items())
        shapes = [
            (2, 17),
            (2, 65),
            (2, 777),
            (1, 1024),
            (4, 1024),
            (8, 1024),
            (1, 10240),
            (4, 10240),
            (8, 10240),
        ]
        if i:
            shapes.reverse()
            fns.reverse()
        for b, t in shapes:
            ids = inputs(b, t, seed)
            for name, fn in fns:
                check = parity(model, ids, fn, strict=False)
                row = {
                    "seed": seed,
                    "batch": b,
                    "context": t,
                    "mode": name,
                    "parity": check,
                }
                if t == 10240 and b in (4, 8):
                    row["prefill"] = timing(partial(fn, model, ids, t + 8), 5)
                result["screen"].append(row)
            save()
    eligible = [
        name
        for name in implementations
        if all(
            row["parity"]["passed"] for row in result["screen"] if row["mode"] == name
        )
    ]
    score = {
        name: mean(
            row["prefill"]["p50_ms"]
            for row in result["screen"]
            if row["mode"] == name and "prefill" in row
        )
        for name in eligible
    }
    selected = min(score, key=score.get)
    result.update(eligible=eligible, screen_prefill_ms=score, selected=selected)
    print("screen", eligible, score, selected, flush=True)
    del model
    clear()
    for i, seed in enumerate((9911, 9912)):
        shapes = [(4, 8), (8, 8), (4, 64), (8, 64)]
        modes = ["full", "hybrid"]
        if i:
            shapes.reverse()
            modes.reverse()
        for b, s in shapes:
            for mode in modes:
                model = load(mode)
                ids = inputs(b, 10240, seed)
                fn = prefill if mode == "full" else implementations[selected]
                cap = 10240 + s
                static = StaticBlock(model, ids, s)

                request = partial(static.request, ids, fn)

                # Validate full-length continuation at these unseen integration seeds.
                native, cache = prefill(model, ids, cap)
                static.stage(native, cache)
                ref_t, ref_l = static.replay()
                ref_t, ref_l = ref_t.clone(), ref_l.clone()
                del cache, native
                tt, ll = request()
                err = (ref_l.float() - ll.float()).abs()
                check = {
                    "n": tt.numel(),
                    "same": int((tt == ref_t).sum()),
                    "mae": float(err.mean()),
                    "max": float(err.max()),
                }
                if check["same"] != check["n"] or not check["mae"] <= 0.001:
                    raise RuntimeError(f"integration parity {mode} {b} {s}: {check}")
                del tt, ll, ref_l, ref_t, err
                clear()
                result["requests"].append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "batch": b,
                        "steps": s,
                        "context": 10240,
                        "parity": check,
                        "time": timing(request, 7),
                    }
                )
                print(
                    "request",
                    seed,
                    mode,
                    b,
                    s,
                    result["requests"][-1]["time"]["p50_ms"],
                    flush=True,
                )
                del request, static, model, ids
                clear()
                save()


if __name__ == "__main__":
    main()
