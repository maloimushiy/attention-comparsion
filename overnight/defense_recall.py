"""Replay the 256-key retrieval panel with the three bundled seed-73 checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from regimes_recall import model_for, split_data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = root / "results/attention-regimes/recall"
    arrays, panel = split_data("test", 1024, 256, 128)
    manifest = json.loads((result / "data.json").read_text())
    if panel not in manifest["heldout"]:
        raise ValueError("Generated test panel differs from the published manifest")
    tokens, pos, labels = [torch.as_tensor(a.astype("int64")) for a in arrays]
    with (result / "models.csv").open() as f:
        hashes = {r["mode"]: r["sha256"] for r in csv.DictReader(f) if r["seed"] == "73"}
    print(f"seed=73, length=1024, keys=256, examples=128, device={args.device}")
    for mode in ("sharp", "product", "full"):
        path = root / "checkpoints/recall-demo" / f"{mode}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[mode]:
            raise ValueError(f"Checkpoint checksum differs for {mode}")
        model = model_for(mode, 73, device=args.device).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        correct = 0
        for x, p, y in zip(tokens.split(8), pos.split(8), labels.split(8)):
            with torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                                enabled=args.device == "cuda"):
                logits, _ = model(x.to(args.device), p.to(args.device))
            correct += (logits.argmax(-1).cpu() == y).sum().item()
        print(f"{mode:7} {correct}/{labels.numel()} = {100 * correct / labels.numel():.3f}%", flush=True)


if __name__ == "__main__":
    main()
