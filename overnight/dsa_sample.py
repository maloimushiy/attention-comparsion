"""Generate from a measured character checkpoint using its experiment manifest."""

import argparse
import json
from pathlib import Path
from types import MethodType

import torch

from overnight.dsa import install, sha
from text_lm import CharLM, corpus


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--seed", type=int, default=12)
    args = parser.parse_args()
    if args.tokens < 0 or args.temperature <= 0 or args.top_k < 1:
        parser.error("invalid generation settings")
    spec = json.loads(args.manifest.read_text())
    path = Path(spec["checkpoint"])
    if sha(path) != spec["checkpoint_sha256"]:
        raise ValueError(f"checkpoint checksum differs from {args.manifest}")
    alphabet, _ = corpus()
    ids = [alphabet.index(c) for c in args.prompt]
    model = CharLM(
        spec["mode"], len(alphabet), spec["width"], spec.get("context", 1024)
    )
    if spec["mode"] == "dsa" and args.device == "cpu":
        install(model, spec["route"])
    elif spec["mode"] == "dsa":
        from overnight.dsa_long import sparse_forward

        for block in model.blocks:
            block.recent = 8 if spec["route"] == "mixed" else 0
            block.forward = MethodType(sparse_forward, block)
    limit = model.position.num_embeddings
    if not ids:
        parser.error("provide a nonempty prompt")
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu")["model"]
    )
    model.to(args.device).eval()
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    for _ in range(args.tokens):
        x = torch.tensor([ids[-limit:]], device=args.device)
        with torch.autocast(
            args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"
        ):
            raw = model(x)
        pred = (raw[0] if isinstance(raw, tuple) else raw)[0, -1].float()
        values, indices = (pred / args.temperature).topk(min(args.top_k, len(pred)))
        nxt = indices[
            torch.multinomial(values.softmax(-1), 1, generator=generator)
        ].item()
        ids.append(nxt)
    print("".join(alphabet[i] for i in ids))


if __name__ == "__main__":
    main()
