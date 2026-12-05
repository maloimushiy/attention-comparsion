"""Train and evaluate the whole QSA grid; runs that already have scores.csv are skipped."""
import subprocess
import sys
from pathlib import Path

from qsa import ROOT

SEEDS = (73, 101, 137)
BUDGET = 16
GRID = [("full", []), ("dsa", [])] + [
    (f"qsa-r{r}" + ("" if d == 16 else f"-d{d}"), ["--block", str(r), "--k", str(BUDGET // r), "--index-dim", str(d)])
    for d in (16, 32, 64) for r in (1, 4, 8, 16)]


def main():
    here = Path(__file__).resolve().parent
    for label, extra in GRID:
        for seed in SEEDS:
            folder = ROOT / "runs/qsa" / f"{label}-s{seed}"
            if (folder / "scores.csv").exists():
                continue
            kind = label.split("-")[0]
            cmd = [sys.executable, "run.py", kind, *extra, "--seed", str(seed)]
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, cwd=here, check=True)


if __name__ == "__main__":
    main()
