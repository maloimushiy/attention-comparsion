"""Issue #1, part 2: the repository timing protocol (overnight/scaling_perf.py) for the 27M full decoder here.

Runs scaling_perf unchanged: decode-vs-forward parity, prefill and cached greedy decode at batch 1 and 4
for 1024, 2048 and 10 240 tokens, optimizer steps with the run's microbatch and the common one. Adds
which SDPA kernel PyTorch dispatches for those shapes, and caps GPU memory.

    python experiments/full_attention/perf.py     # results/full-attention/perf-full-base.json
"""
import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:
        stub = types.ModuleType("fcntl")
        stub.LOCK_EX, stub.LOCK_NB, stub.LOCK_UN = 2, 4, 8
        stub.flock = lambda *args: None
        sys.modules["fcntl"] = stub
sys.path[:0] = [str(ROOT / "overnight"), str(ROOT)]

import torch  # noqa: E402

from check import auto_choice, limit_resources  # noqa: E402

CHECKPOINT = ROOT / "runs/overnight-scaling/full-base-s723/step-006400.pt"
OUT = ROOT / "results/full-attention/perf-full-base.json"


def kernels():
    """The kernel the default dispatch picks for the 27M shapes (8 heads × 64, BF16)."""
    out = {}
    for b in (1, 4):
        for t in (1024, 2048, 10240):
            q = torch.zeros(b, 8, t, 64, device="cuda", dtype=torch.bfloat16)
            out[f"prefill b{b} t{t}"] = auto_choice(q, q, q, True)
            out[f"decode b{b} t{t}"] = auto_choice(q[:, :, :1], q, q, False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--gpu-fraction", type=float, default=0.6)
    args = parser.parse_args()
    limit_resources(args.gpu_fraction)
    config = json.loads((args.weights.parent / "config.json").read_text())
    import scaling_perf
    sys.argv = ["scaling_perf.py", "--weights", str(args.weights), "--output", str(args.output),
                "--microbatch", str(config["microbatch"]), "--checkpoint-from-length", str(config["checkpoint_from_length"])]
    scaling_perf.main()
    report = json.loads(args.output.read_text())
    report["sdpa_kernel"] = kernels()
    report["protocol"] = "overnight/scaling_perf.py unchanged: time.perf_counter around each call with CUDA sync; " \
                         "prefill 2 warm-up + 7 repeats, decode 4 + 32 greedy steps, optimizer step 2 + 6"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
