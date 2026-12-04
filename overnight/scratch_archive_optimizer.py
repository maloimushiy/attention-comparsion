"""Preserve an immutable, verified Adam+weights handoff at a chosen live-training milestone."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from scratch_scaling import write_json


def archive(run, step, timeout):
    stem = f"{step:06d}"
    out = run / f"transfer-{stem}.pt"
    info = out.with_suffix(".json")
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix=".transfer-", dir=run) as tmp:
        pinned = Path(tmp) / "candidate.pt"
        while time.monotonic() < deadline:
            if not (run / "metrics" / f"step-{stem}.json").exists():
                time.sleep(2)
                continue
            # A local filesystem hard link pins the inode even if the trainer updates last.pt.
            os.link(out if out.exists() else run / "last.pt", pinned)
            state = torch.load(pinned, map_location="cpu", mmap=True)
            actual = int(state["step"])
            if actual < step:
                del state
                pinned.unlink()
                time.sleep(2)
                continue
            if actual != step:
                raise RuntimeError(
                    f"checkpoint already advanced to {actual}; requested {step}"
                )
            public_path = run / f"step-{stem}.pt"
            public_verified = None
            if public_path.exists():
                public = torch.load(public_path, map_location="cpu", mmap=True)
                public_verified = set(state["model"]) == set(public["model"]) and all(
                    torch.equal(p, public["model"][key])
                    for key, p in state["model"].items()
                )
                if not public_verified:
                    raise ValueError(
                        "weights do not match the immutable public checkpoint"
                    )
            metrics = json.loads((run / "metrics" / f"step-{stem}.json").read_text())
            if (
                state["validation"] != metrics["validation"]
                or state["predictions"] != metrics["tokens"]
            ):
                raise ValueError(
                    "checkpoint differs from the committed training metrics"
                )
            slots = state["optimizer"]["state"]
            if not slots or any(int(v["step"].item()) != step for v in slots.values()):
                raise ValueError("Adam counters differ from the requested step")
            if not out.exists():
                os.link(pinned, out)
            result = dict(
                step=step,
                mode=state["mode"],
                scale=state["scale"],
                predictions=state["predictions"],
                optimizer_parameter_slots=len(slots),
                bytes=out.stat().st_size,
                public_checkpoint=public_path.name if public_path.exists() else None,
                all_model_tensors_equal=public_verified,
                adam_first_and_second_moments=all(
                    "exp_avg" in v and "exp_avg_sq" in v for v in slots.values()
                ),
                path=str(out),
            )
            if not result["adam_first_and_second_moments"]:
                raise ValueError("Adam moment tensors missing")
            write_json(info, result)
            print(json.dumps(result), flush=True)
            return
    raise TimeoutError(
        "requested training checkpoint was not published before the timeout"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, default=3200)
    parser.add_argument("--timeout", type=float, default=10800.0)
    args = parser.parse_args()
    archive(args.run, args.step, args.timeout)


if __name__ == "__main__":
    main()
