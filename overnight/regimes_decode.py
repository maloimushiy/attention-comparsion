"""Capture fixed-length autoregressive blocks exactly as the trained eager model executes them."""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scratch_cache import decode, prefill
from scratch_lm import load_gpt

MIB = 2**20
STEPS = 8


def sync():
    torch.cuda.synchronize()


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def timing(fn, repeats, setup=None):
    samples = []
    peaks = []
    reserved = []
    for _ in range(repeats):
        if setup:
            setup()
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
        peaks.append(torch.cuda.max_memory_allocated() / MIB)
        reserved.append(torch.cuda.max_memory_reserved() / MIB)
        del output
    return {
        "p20_ms": float(np.percentile(samples, 20)),
        "p50_ms": float(np.median(samples)),
        "p80_ms": float(np.percentile(samples, 80)),
        "samples_ms": samples,
        "peak_allocated_mib": max(peaks),
        "peak_reserved_mib": max(reserved),
    }


def block(model, token, cache, steps=STEPS):
    outputs = []
    for _ in range(steps):
        scores = decode(model, token, cache)
        token = scores.argmax(-1, keepdim=True)
        outputs.append(token)
    return torch.cat(outputs, dim=1), scores


class StaticBlock:
    """One captured, fixed-prefix-length block; accepts different prefilled prompts."""

    def __init__(self, model, ids, steps=STEPS):
        self.model = model
        self.length = ids.size(1)
        self.capacity = self.length + steps
        scores, self.cache = prefill(model, ids, self.capacity)
        self.token = scores.argmax(-1, keepdim=True)
        self.initial_states = [layer.state for layer in self.cache.layers]
        # Warm the same shapes and libraries on a side stream using independent state.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                initial, warm = prefill(model, ids, self.capacity)
                block(model, initial.argmax(-1, keepdim=True), warm, steps)
                del initial, warm
        torch.cuda.current_stream().wait_stream(side)
        sync()
        self.graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.output = block(model, self.token, self.cache, steps)
        sync()
        self.capture_ms = (time.perf_counter() - start) * 1000

    def stage(self, scores, incoming):
        if (
            incoming.position != self.length
            or scores.ndim != 2
            or scores.size(0) != self.token.size(0)
        ):
            raise ValueError(
                "Prefill batch or prefix length differs from the captured shape"
            )
        if len(incoming.layers) != len(self.cache.layers):
            raise ValueError("Prefill cache and captured model have different depths")
        self.token.copy_(scores.argmax(-1, keepdim=True))
        for original, dest, state in zip(
            incoming.layers, self.cache.layers, self.initial_states
        ):
            visible = self.length if state is None else dest.keys.size(2)
            dest.keys[:, :, :visible].copy_(original.keys[:, :, :visible])
            dest.values[:, :, :visible].copy_(original.values[:, :, :visible])
            if state is not None:
                state.copy_(original.state)
        # RoPE tables depend only on the captured length, width and device.

    def request(self, ids, prefill_fn=prefill):
        scores, cache = prefill_fn(self.model, ids, self.capacity)
        self.stage(scores, cache)
        return self.replay()

    def replay(self):
        self.graph.replay()
        return self.output


def eager_request(model, ids, steps=STEPS):
    scores, cache = prefill(model, ids, ids.size(1) + steps)
    return block(model, scores.argmax(-1, keepdim=True), cache, steps)


def snapshot(cache):
    # Dense decode writes only into unused tail slots. Hybrid decode overwrites its ring.
    return [
        (v, v.keys.clone(), v.values.clone(), v.state)
        for v in cache.layers
        if v.state is not None
    ]


def reset(cache, length, saved):
    cache.position = length
    for layer, keys, values, state in saved:
        layer.keys.copy_(keys)
        layer.values.copy_(values)
        layer.state = state


def case(model, batch, length, seed, steps):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def inputs():
        return torch.randint(
            0, 4096, (batch, length), generator=generator, device="cuda"
        )

    ids = inputs()
    alt = inputs()
    cap = length + steps
    # Separate direct eager request measurements from graph pools and staging buffers.
    eager_request(model, ids, steps)
    clear()
    observed = {
        "prefill": timing(lambda: prefill(model, ids, cap), 5),
        "eager_request": timing(lambda: eager_request(model, ids, steps), 5),
    }
    initial, cache = prefill(model, ids, cap)
    token = initial.argmax(-1, keepdim=True)
    observed["cache_mib"] = cache.bytes() / MIB
    saved = snapshot(cache)
    observed["eager_decode"] = timing(
        partial(block, model, token, cache, steps),
        11,
        partial(reset, cache, length, saved),
    )
    del cache, initial, token, saved
    clear()
    start = time.perf_counter()
    static = StaticBlock(model, ids, steps)
    observed["setup_ms"] = (time.perf_counter() - start) * 1000
    observed["capture_ms"] = static.capture_ms
    observed["static_live_mib"] = torch.cuda.memory_allocated() / MIB
    observed["parity"] = []
    for probe in (ids, alt):
        reference, expected = eager_request(model, probe, steps)
        initial, cache = prefill(model, probe, cap)
        static.stage(initial, cache)
        actual, logits = static.replay()
        error = (logits.float() - expected.float()).abs()
        parity = {
            "equal_tokens": int((reference == actual).sum()),
            "tokens": reference.numel(),
            "mae": float(error.mean()),
            "max_error": float(error.max()),
        }
        if parity["equal_tokens"] != parity["tokens"] or not parity["mae"] <= 0.001:
            raise ValueError(f"graph replay changed predictions: {parity}")
        observed["parity"].append(parity)
        del initial, cache, reference, expected, actual, logits, error
    clear()

    observed["graph_request"] = timing(partial(static.request, ids), 5)
    initial, cache = prefill(model, ids, cap)
    observed["staging"] = timing(lambda: static.stage(initial, cache), 7)
    observed["graph_decode"] = timing(
        static.replay, 11, lambda: static.stage(initial, cache)
    )
    return observed


def gpu_info():
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            physical,
            "--query-gpu=name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pass-id", type=int, choices=[1, 2], required=True)
    p.add_argument("--steps", type=int, default=STEPS, choices=range(1, 129))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--contexts", type=int, nargs="+", default=[1024, 10240])
    args = p.parse_args()
    out = {
        "torch_version": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu_start": gpu_info(),
        "steps": args.steps,
        "seed": 1900 + args.pass_id,
        "weights": {},
        "cases": [],
    }
    shapes = [(b, t) for t in args.contexts for b in args.batches]
    modes = ["full", "hybrid"] if args.pass_id == 1 else ["hybrid", "full"]
    if args.pass_id == 2:
        shapes.reverse()
    start = time.perf_counter()
    for b, t in shapes:
        for mode in modes:
            path = Path(f"runs/overnight-scaling/{mode}-base-s723/step-006400.pt")
            if mode not in out["weights"]:
                with path.open("rb") as f:
                    out["weights"][mode] = hashlib.file_digest(f, "sha256").hexdigest()
            model = load_gpt(path, "cuda").bfloat16().eval()
            row = {
                "batch": b,
                "context": t,
                "mode": mode,
                "params": sum(v.numel() for v in model.parameters()),
            }
            try:
                row.update(case(model, b, t, out["seed"] + b + t, args.steps))
            except torch.OutOfMemoryError as ex:
                row["oom"] = str(ex)
            out["cases"].append(row)
            print(mode, b, t, row.get("graph_decode", {}).get("p50_ms"), flush=True)
            del model
            clear()
            out.update(seconds=time.perf_counter() - start, gpu_end=gpu_info())
            args.output.parent.mkdir(exist_ok=True, parents=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, indent=2) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
