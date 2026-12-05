"""Evaluate recurrent mixers on the same Shakespeare targets as the KV/MLA suites."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from attention_lab.bench import amp, timed
from attention_lab.gdn_course import make_model
from attention_lab.kv_heads import DIGEST, evaluate, load_corpus, schedule, train
from attention_lab.model import Config, Model, state_bytes


def build(arch, vocab, seed):
    torch.manual_seed(seed)
    if arch == "course_gdn":
        model = make_model("gdn", torch.device("cuda"), width=256, heads=8, seed=seed)
        model.embed = nn.Embedding(vocab, 256)
        model.head = nn.Linear(256, vocab, bias=False)
        model.head.weight = model.embed.weight
    else:
        model = Model(Config(arch, width=256, heads=8, head_dim=32, vocab=vocab, sdpa_backend="flash"))
    # Use the same non-mixer tensors across models; keep each mixer's native initialization.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mixer." in name:
                continue
            if parameter.ndim == 1:
                parameter.fill_(1)
            else:
                key = hashlib.sha256(f"{seed}:{name}".encode()).digest()
                rng = torch.Generator().manual_seed(int.from_bytes(key[:8], "little"))
                parameter.copy_(torch.empty(parameter.shape).normal_(0, .02, generator=rng))
    return model.cuda()


@torch.inference_mode()
def latency(model, ids, device):
    model.eval()
    b, t = ids.shape
    with amp(device):
        _, exact = model.prefill(ids, t)
        size = state_bytes(exact)
        assert size > 0
        del exact
        def prefill():
            return model.prefill(ids, t)
        ms, p95 = timed(prefill, device, 20, 5)
        _, cache = model.prefill(ids, t+25)
        current = t
        def step():
            nonlocal current, cache
            _, cache = model.step(ids[:, -1:], cache, current)
            current += 1
        d, dp95 = timed(step, device, 20, 5)
    return dict(prefill_ms=ms, prefill_p95_ms=p95, decode_p50_ms=d, decode_p95_ms=dp95,
                cache_bytes_per_sequence=size/b, decode_first_context=t+5, decode_last_context=t+24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vocab, tr, test = load_corpus()
    device = torch.device("cuda")
    starts = schedule(len(tr), 512, 1200, 16, args.seed+85273)
    model = build(args.arch, vocab, args.seed)
    ckpt = args.output/f"{args.arch}-{args.seed}.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        seconds = saved["seconds"]
    else:
        seconds, _ = train(model, tr.cuda(), starts, 512, device, torch.bfloat16, 8e-4)
        torch.save(dict(model=model.state_dict(), seconds=seconds), ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
    rows = []
    test = test.cuda()
    for length in (1024, 2048):
        result = evaluate(model, test, length, 2048, 128, 16, device, torch.bfloat16)
        timing = latency(model, test[:length].expand(16, -1).contiguous(), device)
        rows.append(dict(architecture=args.arch, seed=args.seed, context=length,
                         parameters=sum(p.numel() for p in model.parameters()), train_steps=1200,
                         train_tokens=9830400, train_seconds=seconds, **result, **timing))
    info = dict(corpus_sha256=DIGEST, train_schedule_sha256=hashlib.sha256(starts.numpy().tobytes()).hexdigest(),
                rows=rows, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    ckpt.with_suffix(".tmp").write_text(json.dumps(info, indent=2)+"\n")
    ckpt.with_suffix(".tmp").replace(ckpt.with_suffix(".json"))


if __name__ == "__main__":
    main()
