"""Refill one captured graph with unrelated real prefixes and check cached DSA parity."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from regimes_dsa_generate import SparseGenerator
from scratch_cache import prefill, decode
from scratch_lm import load_gpt


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    corpora=[np.memmap(path,dtype="<u2",mode="r") for path in
             ("runs/scaling-data/fineweb/val.bin","runs/overnight-scratch/pg19/val.bin")]
    result=[]
    for size in ("base","300m"):
        weights=f"runs/overnight-scaling/dsa-{size}-s723/step-006400.pt"
        model=load_gpt(weights,device="cuda").bfloat16().eval()
        session=None
        for n,length in enumerate((1024,65,880,1,1024)):
            ids=torch.from_numpy(np.stack([source[2137+n*211:2137+n*211+length] for source in corpora]).astype("int64")).cuda()
            if session is None:
                session=SparseGenerator(model,ids,33)
            else:
                session.reset(ids,33)
            scores,cache=prefill(model,ids,session.cache.capacity)
            token=scores.argmax(-1,keepdim=True)
            correct=int((token==session.first).sum())
            error=0.
            for _ in range(32):
                scores=decode(model,token,cache)
                token=scores.argmax(-1,keepdim=True)
                actual=session.advance()
                correct+=int((actual==token).sum())
                error=max(error,(session.logits.float()-scores.float()).abs().max().item())
            assert correct==66 and error <= .125,(size,length,correct,error)
            result.append(dict(weights=weights,context=length,refill=n,total=66,correct=correct,max_logit_difference=error))
        del model,session
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
