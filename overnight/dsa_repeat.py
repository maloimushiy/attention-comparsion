"""Repeat the validation-selected policy and matched controls on further settings."""

import json
import subprocess
import sys

from overnight.dsa import RESULT


def call(*args):
    subprocess.run(
        [sys.executable, "-u", "overnight/dsa.py", *map(str, args)], check=True
    )


def path(route, context, seed, source="full"):
    tag = f"summary-{route}-c{context}-s{seed}-w160-j560"
    if source != "full":
        tag += f"-from-{source}"
    return RESULT / (tag + ".json")


def experiment(route, context, seed, source="full"):
    out = path(route, context, seed, source)
    if not out.exists():
        call(
            "train",
            "--context",
            context,
            "--seed",
            seed,
            "--route",
            route,
            "--source",
            source,
        )
    if not out.with_name(
        out.name.replace("summary-", "test-").replace(".json", ".csv")
    ).exists():
        call("verify", "--summary", out)


def main():
    choices = [path(route, 1024, 73) for route in ("mixed", "learned")]
    winner = min(
        (json.loads(p.read_text()) for p in choices), key=lambda r: r["val_bpc"]
    )["route"]
    print("Selected on validation", winner, flush=True)
    for context, seed in [(1024, 73), (1024, 137), (2048, 73), (2048, 137)]:
        experiment(winner, context, seed)
        experiment("dense", context, seed)
    experiment(winner, 1024, 73, "dsa")


if __name__ == "__main__":
    main()
