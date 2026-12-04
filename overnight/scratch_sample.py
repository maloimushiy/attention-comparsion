"""Generate text with the TinyStories decoder checkpoints on CUDA or CPU."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scratch_lm import load_gpt


@torch.inference_mode()
def generate(model, tokenizer, prompt, device, max_new, context, temperature, seed):
    if not prompt or max_new < 1 or not 1 <= context <= 10240 or temperature < 0:
        raise ValueError(
            "use a prompt, at least one new token, context 1..10240 and nonnegative temperature"
        )
    ids = tokenizer.encode(prompt).ids
    rng = torch.Generator(device=device).manual_seed(seed)
    eos = tokenizer.token_to_id("<|endoftext|>")
    for _ in range(max_new):
        recent = ids[-context:]
        # Tail padding permits incomplete blocks and is hidden by the causal mask.
        pad = (-len(recent)) % 64
        x = torch.tensor([recent + [eos] * pad], dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(x)[0, len(recent) - 1].float()
        if temperature:
            vals, idx = (logits / temperature).topk(40)
            token = idx[torch.multinomial(vals.softmax(0), 1, generator=rng)].item()
        else:
            token = logits.argmax().item()
        if token == eos:
            break
        ids.append(token)
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("results/overnight/scratch/tokenizer.json"),
    )
    parser.add_argument("--max-new", type=int, default=100)
    parser.add_argument("--context", type=int, default=10240)
    parser.add_argument("--triton-window", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=385)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    model = load_gpt(args.checkpoint, device, triton_window=args.triton_window)
    tok = Tokenizer.from_file(str(args.tokenizer))
    print(
        generate(
            model,
            tok,
            args.prompt,
            device,
            args.max_new,
            args.context,
            args.temperature,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
