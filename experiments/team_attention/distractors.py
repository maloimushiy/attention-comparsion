"""Score the published 768-token archive and the original paired distractor extensions."""
import argparse
import json
from pathlib import Path

import torch

from attention_lab.tasks import archived_mqar
from recall import build


@torch.inference_mode()
def score(arch, seed, folder):
    model = build(arch, seed).eval()
    state = torch.load(folder/f"{arch}-{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    rows = []
    for split, length, loads in (("test", 512, (8, 32, 128)), ("long", 768, (32, 128, 192))):
        for keys in loads:
            x, pos, y = [torch.as_tensor(a).long() for a in archived_mqar()[split, length, keys]]
            rng = torch.Generator().manual_seed(5191024+keys)
            fill = torch.randint(0, 1024, (len(x), 256), generator=rng)
            extra = torch.randint(0, 1024, (len(x), 1024), generator=rng)
            cases = [x[:, :0]]
            if split == "long":
                cases.extend([fill, torch.cat([fill, extra], 1)])
            start = 2*keys
            for insert in cases:
                seq = torch.cat((x[:, :start], insert, x[:, start:]), 1)
                at = pos + insert.size(1)
                assert torch.equal(x.gather(1, pos), seq.gather(1, at))
                correct = exact = 0
                for i in range(0, len(x), 4):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(seq[i:i+4].cuda(), at[i:i+4].cuda())[0].argmax(-1)
                    ok = pred == y[i:i+4].cuda()
                    correct += int(ok.sum())
                    exact += int(ok.all(-1).sum())
                rows.append(dict(mode=arch, seed=seed, length=seq.size(1), keys=keys, examples=len(x),
                                 queries=y.numel(), correct=correct, exact_sequences=exact, pct=100*correct/y.numel()))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for checkpoint in sorted(args.folder.glob("*.json")):
        arch, seed = checkpoint.stem.rsplit("-", 1)
        dest = args.output/checkpoint.name
        if not dest.exists():
            rows = score(arch, int(seed), args.folder)
            dest.with_suffix(".tmp").write_text(json.dumps(rows, indent=2)+"\n")
            dest.with_suffix(".tmp").replace(dest)
            print(checkpoint.stem, flush=True)
