"""Generate a continuation from a trained character LM on CUDA or CPU."""

import argparse
from pathlib import Path

import torch

from text_lm import corpus
from text_tasks import generate, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("full", "sharp", "hybrid", "dsa"), default="hybrid"
    )
    parser.add_argument("--context", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prompt", default="ROMEO:\n")
    parser.add_argument("--chars", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=8873)
    parser.add_argument(
        "--backend", choices=("auto", "torch", "triton"), default="auto"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cpu", "cuda"),
    )
    args = parser.parse_args()
    model = load_model(
        args.mode,
        256,
        context=args.context,
        device=args.device,
        checkpoint=args.checkpoint,
    )
    if args.backend == "triton" and args.device != "cuda":
        parser.error("Triton inference requires CUDA")
    if args.device == "cuda" and args.backend != "torch":
        for block in model.blocks:
            block.prefill_backend = "prefix"
            block.sparse_backend = "triton"
    alphabet, _ = corpus()
    print(
        generate(
            model,
            alphabet,
            args.prompt,
            args.chars,
            args.temperature,
            args.top_k,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
