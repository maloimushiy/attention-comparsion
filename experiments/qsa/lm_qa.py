"""Score a QSA checkpoint with the team's letter, length-normalized and PMI protocols."""
import argparse
from pathlib import Path

from lm import load_qsa
from scaling_tasks import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.name = "qsa-base"
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args, args.output, load_model=load_qsa)
