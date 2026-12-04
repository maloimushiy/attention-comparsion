"""Measure compact MQAR models with the same input, timer and optimizer in each cell."""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from attention_lab.bench import amp, inference, timed
from recall import build


def measure(arch, phase, length, batch, reps, warmup):
    device = torch.device("cuda")
    model = build(arch, 73)
    rng = torch.Generator().manual_seed(73)
    tokens = torch.randint(1024, (batch, length), generator=rng).cuda()
    positions = torch.arange(128, device=device).expand(batch, -1)
    target = tokens[:, :128]
    torch.cuda.reset_peak_memory_stats()
    if phase == "inference":
        row = inference(model, tokens, device, reps, warmup)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        def step():
            opt.zero_grad(set_to_none=True)
            with amp(device):
                logits, aux = model(tokens, positions)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten()) + .1*aux
            loss.backward()
            opt.step()
        ms, p95 = timed(step, device, reps, warmup)
        row = dict(train_ms=ms, train_p95_ms=p95, train_tokens_s=batch*length*1000/ms)
    return dict(**row, parameters=sum(p.numel() for p in model.parameters()),
                peak_bytes=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("architectures", nargs="+")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for arch in args.architectures:
        for length in (512, 1024, 2048, 10240):
            for batch in (1, 4):
                for phase in ("inference", "train"):
                    path = args.output / f"{arch}-{length}-{batch}-{phase}.json"
                    if path.exists() and json.loads(path.read_text())["status"] == "ok":
                        continue
                    free, _ = torch.cuda.mem_get_info()
                    row = dict(arch=arch, length=length, batch=batch, phase=phase, warmup=args.warmup,
                               reps=args.reps, free_bytes_before=free, gpu=torch.cuda.get_device_name(),
                               torch=str(torch.__version__))
                    try:
                        row.update(measure(arch, phase, length, batch, args.reps, args.warmup), status="ok")
                    except torch.OutOfMemoryError:
                        row["status"] = "oom"
                    path.with_suffix(".tmp").write_text(json.dumps(row, indent=2) + "\n")
                    path.with_suffix(".tmp").replace(path)
                    print(path.name, row["status"], flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
