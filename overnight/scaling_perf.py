"""Measure scratch decoders on an RTX A4000 with real prefill and cached decode."""
import hashlib
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from scratch_cache import decode, prefill
from scratch_lm import load_gpt
from scratch_scaling import TOKENS_PER_STEP, update

CTXS = (1024, 2048, 10240)


def timing(fn, repeats=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
    return dict(p20_ms=float(np.percentile(samples,20)),p50_ms=statistics.median(samples),
                p80_ms=float(np.percentile(samples,80)), repeats=repeats, warmup=warmup,
                peak_mib=torch.cuda.max_memory_allocated()/2**20, reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20,
                start_mib=initial/2**20)


@torch.inference_mode()
def verify(model):
    rows = []
    rng = torch.Generator(device="cuda").manual_seed(7171)
    for t in (1,17,63,64,127,1024,10240):
        ids = torch.randint(0,4096,(2,t+5),device="cuda",generator=rng)
        logits, cache = prefill(model,ids[:,:t],t+5)
        for offset in range(6):
            if offset:
                logits = decode(model,ids[:,t+offset-1:t+offset],cache)
            n = t+offset
            padded = ids[:,:n]
            if model.mode == "hybrid":
                padded = torch.nn.functional.pad(padded,(0,(-n)%64))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                expected = model(padded,positions=torch.full((2,1),n-1,device="cuda"))[:,0].float()
            error = (logits.float()-expected).abs()
            margins = expected.topk(2).values.diff().abs().flatten()
            changed = logits.argmax(-1)!=expected.argmax(-1)
            mean = error.mean().item()
            max_error = error.max().item()
            # BF16 block GEMMs and recurrent sums use different reduction order.
            passed = bool(torch.isfinite(error).all() and mean <= 0.18 and not (changed & (margins>0.5)).any())
            if not passed and model.mode != "dsa":
                raise RuntimeError(f"Cached decode parity failed length {n}: MAE {mean}, max {max_error}")
            rows.append(dict(length=t,offset=offset,passed=passed,strong_flips=int((changed & (margins>0.5)).sum()),mean_abs=mean,max_abs=max_error,top1_matches=int((~changed).sum()),n=2))
    return rows


@torch.inference_mode()
def infer(model, cache_passed):
    model.bfloat16().eval()
    result = []
    rng = torch.Generator(device="cuda").manual_seed(7181)
    for b in (1,4):
        for t in CTXS:
            ids = torch.randint(0,4096,(b,t),device="cuda",generator=rng)
            cap = t+64
            metrics = timing(lambda: prefill(model,ids,cap),7,2)
            result.append(dict(phase="prefill",batch=b,context=t,
                               tokens_s=1000*b*t/metrics["p50_ms"], **metrics))
            logits,cache = prefill(model,ids,cap)
            # Run actual batched greedy generations. Each step consumes its own last prediction.
            token = logits.argmax(-1,keepdim=True)
            def step():
                nonlocal token
                token = decode(model,token,cache).argmax(-1,keepdim=True)
            metrics = timing(step,32,4)
            phase = "decode" if cache_passed else "decode_cache_experimental"
            result.append(dict(phase=phase,batch=b,context=t,cache_mib=cache.bytes()/2**20,
                               tokens_s=1000*b/metrics["p50_ms"], **metrics))
            del cache, logits, token
            if model.mode == "dsa":
                # Canonical greedy generator, with the same causal tail padding as SFT.
                history = torch.zeros((b,cap),device=ids.device,dtype=ids.dtype)
                history[:,:t] = ids
                cursor = t
                def recompute_step():
                    nonlocal cursor
                    end = ((cursor+63)//64)*64
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        positions = torch.full((b,1),cursor-1,device=ids.device)
                        scores = model(history[:,:end],positions=positions)
                    history[:,cursor:cursor+1] = scores.argmax(-1)
                    cursor += 1
                metrics = timing(recompute_step,32,4)
                result.append(dict(phase="decode_recompute",batch=b,context=t,
                                   tokens_s=1000*b/metrics["p50_ms"], **metrics))
    return result


def train_bench(checkpoint, microbatch, checkpoint_from):
    results = []
    # Benchmark disposable copies. Every length starts from the same weights.
    for length in CTXS:
        model = load_gpt(checkpoint,device="cuda").train()
        model.checkpoint_from_length = checkpoint_from
        seq = torch.randint(0,4096,(TOKENS_PER_STEP//length,length+1),
                            generator=torch.Generator().manual_seed(1973))
        if model.mode=="dsa":
            from dsa_transfer import optimizers as dsa_optimizers, update as dsa_update
            optim = dsa_optimizers(model)
            step = 0
            def measured():
                nonlocal step
                step += 1
                return dsa_update(model,*optim,seq,microbatch,"sparse",step)
        else:
            optim = torch.optim.AdamW([{"params":[p for p in model.parameters() if p.ndim>=2],"weight_decay":.1},
                                       {"params":[p for p in model.parameters() if p.ndim<2],"weight_decay":0.}],
                                      lr=3e-4,betas=(.9,.95),fused=True)
            def measured():
                return update(model,optim,seq,microbatch)
        result = timing(measured,6,2)
        results.append(dict(phase="optimizer_step",batch=len(seq),microbatch=min(microbatch,len(seq)),
                            context=length,tokens_per_update=TOKENS_PER_STEP,
                            tokens_s=1000*TOKENS_PER_STEP/result["p50_ms"],**result))
        del measured,model,optim
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--microbatch",type=int,default=2)
    parser.add_argument("--checkpoint-from-length",type=int,default=2048)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--inference-only",action="store_true",help="Measure all prefill and decode cells without allocating optimizer state.")
    args = parser.parse_args()
    model = load_gpt(args.weights,device="cuda")
    params = sum(p.numel() for p in model.parameters())
    model.bfloat16()
    parity = verify(model)
    results = [] if args.verify_only else infer(model, all(r["passed"] for r in parity))
    if not args.verify_only and not args.inference_only:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        native = train_bench(args.weights,args.microbatch,args.checkpoint_from_length)
        results.extend(dict(r,protocol="run",checkpoint_from_length=args.checkpoint_from_length) for r in native)
        common = native if (args.microbatch,args.checkpoint_from_length)==(2,2048) else train_bench(args.weights,2,2048)
        results.extend(dict(r,protocol="common",checkpoint_from_length=2048) for r in common)
    with args.weights.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    out = dict(checkpoint=str(args.weights),checkpoint_sha256=checkpoint_sha256,parameters=params,device=torch.cuda.get_device_name(),
               torch=torch.__version__,cuda=torch.version.cuda,parity=parity,results=results,
               inference_only=args.inference_only)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(out,indent=2)+"\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
