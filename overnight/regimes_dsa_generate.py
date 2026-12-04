"""Greedy sparse generation with a replayable CUDA graph and a growing KV cache."""
import argparse
from pathlib import Path

import torch

from dsa_cached_selector import _select_last
from scratch_cache import prefill, qkv, residual
from scratch_lm import load_gpt
from sparse_read import sparse_cached_read


def graph_step(model, cache, token, cursor):
    cos = cache.cos.index_select(0, cursor)
    sin = cache.sin.index_select(0, cursor)
    x = model.embed(token).bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for layer, stored in zip(model.blocks, cache.layers):
            tile = x.expand(-1,32,-1).contiguous()
            u = layer.ln1(tile)
            q,k,v = qkv(layer,tile,cos,sin,u)
            stored.keys.index_copy_(2,cursor,k[:,:,:1])
            stored.values.index_copy_(2,cursor,v[:,:,:1])
            iq,ik,gate = layer.indexer.project(u,cos,sin)
            stored.index_keys.index_copy_(1,cursor,ik[:,:1])
            idx = _select_last(iq[:,:1],stored.index_keys,gate[:,:1],cursor,True)
            # select_last excludes every future position, so this outer bound can be static.
            y = sparse_cached_read(q[:,:,:1],stored.keys,stored.values,idx,cache.capacity-1)
            x = residual(layer,tile,y.expand(-1,-1,tile.size(1),-1))[:,:1].contiguous()
        scores = torch.nn.functional.linear(model.norm(x[:,0]),model.embed.weight)
    token.copy_(scores.argmax(-1,keepdim=True))
    cursor.add_(1)
    return scores


class SparseGenerator:
    """One graph for all subsequent positions of an equal-length prompt batch."""

    @torch.inference_mode()
    def __init__(self, model, ids, max_new):
        if model.mode != "dsa" or model.training:
            raise ValueError("Expected an eval-mode DSA checkpoint")
        if ids.ndim != 2 or not ids.is_cuda or ids.size(1) < 1:
            raise ValueError("Expected a non-empty CUDA prompt batch")
        if max_new < 1 or ids.size(1) + max_new > 32768:
            raise ValueError("Expected a generation length within the selector capacity")
        self.model = model
        scores,self.cache = prefill(model,ids,ids.size(1)+max_new)
        self.token = scores.argmax(-1,keepdim=True)
        self.first = self.token.clone()
        self.cursor = torch.tensor([ids.size(1)],device=ids.device,dtype=torch.long)
        self.remaining = max_new-1
        self.graph = torch.cuda.CUDAGraph()
        # Warm, capture, and then restore the first input and position. Only suffix
        # slots have been touched; they are overwritten before becoming visible.
        side = torch.cuda.Stream(device=ids.device)
        side.wait_stream(torch.cuda.current_stream(ids.device))
        with torch.cuda.stream(side):
            for _ in range(3):
                self.cursor.fill_(ids.size(1))
                self.token.copy_(self.first)
                graph_step(model,self.cache,self.token,self.cursor)
        torch.cuda.current_stream(ids.device).wait_stream(side)
        self.cursor.fill_(ids.size(1))
        self.token.copy_(self.first)
        with torch.cuda.device(ids.device), torch.cuda.graph(self.graph):
            self.logits = graph_step(model,self.cache,self.token,self.cursor)
        self.cursor.fill_(ids.size(1))
        self.token.copy_(self.first)

    @torch.inference_mode()
    def reset(self, ids, max_new):
        """Refill a new prompt at the same batch size without rebuilding the graph."""
        if (ids.ndim != 2 or ids.device != self.token.device or ids.size(0) != self.token.size(0)
                or ids.size(1) < 1 or max_new < 1 or ids.size(1) + max_new > self.cache.capacity):
            raise ValueError("New prompt and output budget must fit the captured cache")
        scores, _ = prefill(self.model, ids, self.cache.capacity, reuse=self.cache)
        self.cache.position = ids.size(1)
        self.first.copy_(scores.argmax(-1, keepdim=True))
        self.token.copy_(self.first)
        self.cursor.fill_(ids.size(1))
        self.remaining = max_new - 1
        return self.first

    @torch.inference_mode()
    def advance(self):
        if self.remaining == 0:
            raise ValueError("Generation budget exhausted")
        self.graph.replay()
        self.remaining -= 1
        return self.token


@torch.inference_mode()
def generate_ids(model, ids, max_new, eos):
    """Generate a fixed horizon for one prompt and return IDs through the first EOS."""
    if ids.size(0) != 1:
        raise ValueError("Text generation expects one prompt")
    session=SparseGenerator(model,ids,max_new)
    tokens=[session.first.clone()]
    for _ in range(max_new-1):
        tokens.append(session.advance().clone())
    out=torch.cat(tokens,1)[0].tolist()
    return out[:out.index(eos)] if eos in out else out


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--max-new",type=int,default=64)
    p.add_argument("prompt")
    args=p.parse_args()
    tokenizer=Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    ids=torch.tensor([tokenizer.encode(args.prompt).ids],device="cuda")
    if args.max_new + ids.size(1)>10240:
        p.error("Text generation supports the evaluated 10240-token context")
    model=load_gpt(args.weights,device="cuda").bfloat16().eval()
    out=generate_ids(model,ids,args.max_new,tokenizer.token_to_id("<|endoftext|>"))
    print(tokenizer.decode(out))


if __name__=="__main__":
    main()
