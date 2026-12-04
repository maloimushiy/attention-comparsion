"""Measure eight greedy steps replayed at fixed cache positions for dense and DSA models."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import torch

from scratch_cache import prefill, decode
from scratch_lm import load_gpt


STEPS = 8


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def block(model, cache, start, first):
    cache.position = start
    token = first
    tokens = []
    for _ in range(STEPS):
        logits = decode(model, token, cache)
        token = logits.argmax(-1, keepdim=True)
        tokens.append(token)
    return torch.cat(tokens, dim=1), logits


@torch.inference_mode()
def measure(model, mode, size, batch, length, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    def prompt():
        return torch.randint(0, model.embed.num_embeddings, (batch,length), generator=generator, device="cuda")
    (scores, cache), prefill_ms = timed(lambda: prefill(model, prompt(), length+STEPS))
    first = scores.argmax(-1, keepdim=True)
    eager = lambda: block(model, cache, length, first)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            eager()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    start = time.perf_counter()
    with torch.cuda.graph(graph):
        captured_tokens, captured_logits = eager()
    torch.cuda.synchronize()
    capture_ms = 1000*(time.perf_counter()-start)

    # Overwriting the next eight slots is safe. Every step masks all later keys.
    def check():
        expected, final = eager()
        graph.replay()
        err = (captured_logits.float()-final.float()).abs()
        matches = int((expected == captured_tokens).sum())
        if matches != expected.numel() or not torch.isfinite(err).all() or err.max().item() > 0.125:
            raise RuntimeError(f"Parity failure for {mode} {size} {batch=} {length=}: {matches}, {err.max()}")
        return dict(tokens=matches,max_logit_error=err.max().item())
    checks = [check()]
    ids = prompt()
    (scores, _), warmed_prefill_ms = timed(lambda: prefill(model, ids, length+STEPS, reuse=cache))
    first.copy_(scores.argmax(-1, keepdim=True))
    checks.append(check())
    samples = {"eager": [], "graph": []}
    for repeat in range(9):
        order = ("eager","graph") if repeat%2==0 else ("graph","eager")
        for backend in order:
            fn = eager if backend=="eager" else graph.replay
            _, elapsed = timed(fn)
            samples[backend].append(elapsed/STEPS)
    return dict(mode=mode,size=size,batch=batch,context=length,steps=STEPS,seed=seed,
                device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                cold_prefill_ms=prefill_ms,warmed_prefill_ms=warmed_prefill_ms,capture_ms=capture_ms,
                cache_mib=cache.bytes()/2**20,checks=checks,samples_ms_per_step=samples,
                median_ms_per_step={k:statistics.median(v) for k,v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",choices=["base","300m"],required=True)
    parser.add_argument("--mode",choices=["full","dsa"],required=True)
    parser.add_argument("--batch",type=int,required=True)
    parser.add_argument("--length",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    weights = Path(f"runs/overnight-scaling/{args.mode}-{args.size}-s723/step-006400.pt")
    model = load_gpt(weights,device="cuda").bfloat16().eval()
    result = measure(model,args.mode,args.size,args.batch,args.length,args.seed)
    result["weights"] = str(weights)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(args.output)
    print(args.mode,args.size,args.batch,args.length,result["median_ms_per_step"],flush=True)


if __name__=="__main__":
    main()
