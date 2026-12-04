"""Train a mixer from the pinned teammate checkout and score the original recall examples."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from attention_lab.bench import amp
from attention_lab.gdn_course import make_model
from attention_lab.gdn_experiment import train
from attention_lab.mla import build_model
from attention_lab.model import Config, Model
from overnight.regimes_recall import TEST, split_data


def build(arch, seed):
    if arch in ("full", "course_gdn"):
        return make_model("gdn" if arch == "course_gdn" else "full", torch.device("cuda"), seed=seed)
    torch.manual_seed(seed)
    if arch.startswith("mla_r"):
        model = build_model(Config("full", sdpa_backend="flash"), rank=int(arch[5:]), rope_dim=16)
    else:
        model = Model(Config(arch, sdpa_backend="flash"))
    # Match the course MHA control's tied embedding scale.
    torch.nn.init.normal_(model.embed.weight, std=.02)
    return model.cuda()


@torch.inference_mode()
def evaluate(model):
    rows = []
    model.eval()
    for length, keys, count in TEST:
        (tokens, positions, targets), info = split_data("test", length, keys, count)
        hits = exact = swapped = paired = stale = 0
        for start in range(0, count, 4):
            x, pos, y = [torch.as_tensor(a[start:start + 4].astype(np.int64), device="cuda")
                         for a in (tokens, positions, targets)]
            other = x.clone()
            values = x[:, 1:2*keys:2]
            index = (x[:, :2*keys:2].unsqueeze(1) == x.gather(1, pos).unsqueeze(-1)).long().argmax(-1)
            other[:, 1:2*keys:2] = values.flip([1])
            y2 = other[:, 1:2*keys:2].gather(1, index)
            assert torch.equal(values.gather(1, index), y) and (y != y2).all()
            with amp(torch.device("cuda")):
                ok = model(x, pos)[0].argmax(-1) == y
                pred2 = model(other, pos)[0].argmax(-1)
            ok2 = pred2 == y2
            hits += int(ok.sum())
            exact += int(ok.all(-1).sum())
            swapped += int(ok2.sum())
            paired += int((ok & ok2).sum())
            stale += int((pred2 == y).sum())
        rows.append(dict(**info, queries=count*keys, correct=hits, exact=exact,
                         swap_correct=swapped, both_correct=paired, stale=stale))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = args.output / f"{args.arch}-{args.seed}.pt"
    report = checkpoint.with_suffix(".json")
    model = build(args.arch, args.seed)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        timing = saved["training"]
    else:
        cfg = SimpleNamespace(steps=1200, batch_size=16, mqar_source="upstream")
        timing = train(model, cfg, args.seed, torch.device("cuda"))
        torch.save(dict(model=model.state_dict(), training=timing), checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
    rows = evaluate(model)
    result = dict(arch=args.arch, seed=args.seed, parameters=sum(p.numel() for p in model.parameters()),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), training=timing,
                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), rows=rows)
    report.with_suffix(".tmp").write_text(json.dumps(result, indent=2) + "\n")
    report.with_suffix(".tmp").replace(report)


if __name__ == "__main__":
    main()
