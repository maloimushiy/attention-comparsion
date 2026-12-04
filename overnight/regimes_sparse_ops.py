"""Isolate the incremental attention kernels using fixed BF16 activations on one GPU."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from dsa_cached_selector import select_last
from regimes_sparse_decode import timed
from sparse_read import sparse_cached_read


@torch.inference_mode()
def measure(batch, length, heads, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    def rand(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=rng)
    q,k,v=rand(batch,heads,1,64),rand(batch,heads,length,64),rand(batch,heads,length,64)
    iq,ik,gate=rand(batch,1,2,16),rand(batch,length,16),rand(batch,1,2)
    def select():
        return select_last(iq,ik,gate,length-1)
    fixed=select()
    cases={"full_sdpa":lambda:F.scaled_dot_product_attention(q,k,v),
           "sparse_read_only":lambda:sparse_cached_read(q,k,v,fixed,length-1),
           "select_and_sparse_read":lambda:sparse_cached_read(q,k,v,select(),length-1)}
    graphs={}
    for name,fn in cases.items():
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(16):
                fn()
        graphs[name]=graph
    samples={k:[] for k in cases}
    for i in range(9):
        order=list(cases)
        for k in order[i%3:]+order[:i%3]:
            _,ms=timed(graphs[k].replay)
            samples[k].append(ms*1000/16)
    return dict(batch=batch,context=length,heads=heads,seed=seed,
                samples_us=samples,median_us={k:statistics.median(v) for k,v in samples.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rows=[measure(b,t,h,seed) for seed in (313,1709) for h in (8,16)
          for b in (1,4) for t in (1024,10240)]
    args.out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
