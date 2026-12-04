"""Parity, setup cost and incremental timing for the single-step growing DSA graph."""
import argparse
import gc
import json
from pathlib import Path
import statistics

import torch

from regimes_dsa_generate import SparseGenerator
from regimes_sparse_decode import timed
from scratch_cache import decode
from scratch_lm import load_gpt


@torch.inference_mode()
def measure(model, ids):
    session, setup = timed(lambda: SparseGenerator(model, ids, 65))
    captured=[]
    def stream():
        for _ in range(64):
            captured.append(session.advance().clone())
    _,elapsed = timed(stream)
    last = session.logits.clone()
    try:
        session.advance()
    except ValueError:
        pass
    else:
        raise AssertionError("exhausted graph accepted one extra token")
    cache=session.cache
    cache.position=ids.size(1)
    token=session.first.clone()
    refs=[]
    for _ in range(64):
        scores=decode(model,token,cache)
        token=scores.argmax(-1,keepdim=True)
        refs.append(token)
    agree=(torch.cat(refs,1)==torch.cat(captured,1)).sum().item()
    delta=(last.float()-scores.float()).abs().max().item()
    if agree!=64*len(ids) or not delta <= .125:
        raise AssertionError(f"Incremental DSA parity failed: {agree=} {delta=}")
    ms=[]
    for _ in range(7):
        session.cursor.fill_(ids.size(1))
        session.token.copy_(session.first)
        session.remaining=64
        def steps():
            for _ in range(64):
                session.advance()
        _,duration=timed(steps)
        ms.append(duration/64)
    return dict(correct=agree,total=64*len(ids),last_logit_max_abs=delta,
                prompt_tokens=ids.size(1),batch=len(ids),setup_including_prefill_ms=setup,
                ms_per_step_with_token_copy=elapsed/64,ms_per_step_samples=ms,
                median_ms_per_step=statistics.median(ms),cache_mib=cache.bytes()/2**20)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for size in ("base","300m"):
        weights=f"runs/overnight-scaling/dsa-{size}-s723/step-006400.pt"
        model=load_gpt(weights,device="cuda").bfloat16().eval()
        for seed in (921,1183):
            rng=torch.Generator(device="cuda").manual_seed(seed)
            for batch,length in ((1,1024),(1,10240),(4,1024),(4,10240)):
                dst=args.out/f"stream-{size}-b{batch}-t{length}-s{seed}.json"
                if dst.exists():
                    continue
                ids=torch.randint(0,model.embed.num_embeddings,(batch,length),device="cuda",generator=rng)
                res=measure(model,ids)
                res.update(weights=weights,seed=seed,device=torch.cuda.get_device_name(),torch=torch.__version__)
                dst.write_text(json.dumps(res,indent=2)+"\n")
                print(dst.name,res["median_ms_per_step"],res["last_logit_max_abs"],flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
