"""Incremental inference for the dense and hybrid scratch decoders on CUDA."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from scratch_lm import TEAM_MODES, prefix_attention, rotary
from recall_model import window_attention
from linear_decode import triton_step


@dataclass
class LayerCache:
    keys: torch.Tensor
    values: torch.Tensor
    state: torch.Tensor | None
    index_keys: torch.Tensor | None = None


@dataclass
class Cache:
    layers: list[LayerCache]
    position: int
    capacity: int
    cos: torch.Tensor
    sin: torch.Tensor

    def bytes(self):
        tensors = [self.cos, self.sin]
        for layer in self.layers:
            tensors.extend((layer.keys, layer.values))
            if layer.state is not None:
                tensors.append(layer.state)
            if layer.index_keys is not None:
                tensors.append(layer.index_keys)
        return sum(x.numel() * x.element_size() for x in tensors)


@dataclass
class TeamCache:
    layers: list
    position: int
    capacity: int
    batch: int

    def bytes(self):
        from attention_lab.model import state_bytes

        return state_bytes(self.layers)


def team_forward(model, ids, cache):
    x = model.embed(ids).bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.blocks):
            y, state, _ = block.mixer(block.ln1(x), cache=cache.layers[i], use_cache=True,
                                      offset=cache.position, capacity=cache.capacity)
            cache.layers[i] = state
            x = x + y
            x = x + block.mlp(block.ln2(x))
        logits = F.linear(model.norm(x[:, -1]), model.embed.weight)
    cache.position += ids.size(1)
    return logits


def qkv(layer, x, cos, sin, normalized=None):
    batch, length, width = x.shape
    q,k,v = layer.qkv(layer.ln1(x) if normalized is None else normalized).reshape(batch,length,3,layer.heads,width//layer.heads).permute(2,0,3,1,4)
    return rotary(q,cos,sin), rotary(k,cos,sin), v


def residual(layer, x, y):
    x = x + layer.out(y.transpose(1,2).reshape_as(x))
    return x + layer.mlp(layer.ln2(x))


def memory(k,v):
    # Accumulate chunk summaries in FP32, keeping the BPE prefill feature precision.
    features = (F.normalize(k.float(), dim=-1) * (4*k.shape[-1]**0.5)).softmax(-1).to(v.dtype)
    b,h,t,d = features.shape
    padding = (-t)%64
    keys = F.pad(features,(0,0,0,padding)).view(b,h,-1,64,d)
    values = F.pad(v,(0,0,0,padding)).reshape_as(keys)
    summaries = (keys.transpose(-1,-2) @ values).sum(2,dtype=torch.float32)
    return torch.cat((summaries,features.sum(2,dtype=torch.float32)[...,None]),-1).contiguous()


@torch.inference_mode()
def prefill(model, ids, capacity, *, reuse=None):
    if model.training or not ids.is_cuda or ids.ndim != 2 or not 1 <= ids.shape[1] <= capacity:
        raise ValueError("Expected a CUDA eval model and an input of length 1..capacity")
    batch, length = ids.shape
    if model.mode in TEAM_MODES:
        if reuse is not None:
            raise ValueError("Team mixers manage their own prefill cache")
        cache = TeamCache([None] * len(model.blocks), 0, capacity, batch)
        return team_forward(model, ids, cache), cache
    if reuse is not None:
        if model.mode not in ("full","dsa") or reuse.capacity != capacity or len(reuse.layers) != len(model.blocks):
            raise ValueError("Cache reuse requires a matching dense or DSA cache")
        for layer,stored in zip(model.blocks,reuse.layers):
            shape = (batch,layer.heads,capacity,model.dim)
            indexed = stored.index_keys
            if (stored.keys.shape != shape or stored.values.shape != shape or stored.state is not None
                    or any(v.device != ids.device or v.dtype != torch.bfloat16 for v in (stored.keys,stored.values))
                    or (indexed is None) != (model.mode == "full")):
                raise ValueError("Incompatible KV buffers for prefill")
            if indexed is not None and (indexed.shape != (batch,capacity,16) or indexed.device != ids.device
                                        or indexed.dtype != torch.bfloat16):
                raise ValueError("Incompatible DSA index cache")
    device = ids.device
    x = model.embed(ids).bfloat16()
    d = model.dim
    freq = 10000 ** (-torch.arange(0,d,2,device=device).float()/d)
    angles = torch.outer(torch.arange(capacity,device=device),freq)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    layers = []
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for i,layer in enumerate(model.blocks):
            stored = reuse.layers[i] if reuse is not None else None
            u = layer.ln1(x)
            q,k,v = qkv(layer,x,cos[:length],sin[:length],u)
            index_keys = None
            if layer.mode in ("full","dsa"):
                if layer.mode=="dsa":
                    from dsa_selector import tiled_select
                    from sparse_read import sparse_read
                    iq,ik,gate = layer.indexer.project(u,cos[:length],sin[:length])
                    indices = tiled_select(iq,ik,gate,recent=8)
                    yc = sparse_read(q,k,v,indices)
                    index_keys = stored.index_keys if stored else ik.new_empty((batch,capacity,ik.size(-1)))
                    index_keys[:,:length].copy_(ik)
                else:
                    yc = F.scaled_dot_product_attention(q,k,v,is_causal=True)
                keys = stored.keys if stored else k.new_empty((batch,layer.heads,capacity,d))
                values = stored.values if stored else torch.empty_like(keys)
                keys[:,:,:length].copy_(k)
                values[:,:,:length].copy_(v)
                state = None
            else:
                h = layer.heads//4
                # Linear prefill expects 64-aligned blocks; tail tokens are discarded.
                pad = (-length)%64
                pad_spec = (0,0,0,pad)
                linear = prefix_attention(F.pad(q[:,h:],pad_spec),F.pad(k[:,h:],pad_spec),
                                          F.pad(v[:,h:],pad_spec))[:,:,:length]
                if layer.triton_window:
                    from scratch_kernel import window_prefill
                    local = window_prefill(q[:,:h], k[:,:h], v[:,:h])
                else:
                    local = window_attention(q[:,:h],k[:,:h],v[:,:h])
                yc = torch.cat((local,linear),1)
                keys = k.new_empty((batch,h,64,d))
                values = torch.empty_like(keys)
                start = max(0,length-64)
                slots = torch.arange(start,length,device=device)%64
                keys.index_copy_(2,slots,k[:,:h,start:])
                values.index_copy_(2,slots,v[:,:h,start:])
                state = memory(k[:,h:],v[:,h:])
            layers.append(LayerCache(keys,values,state,index_keys))
            x = residual(layer,x,yc)
        scores = F.linear(model.norm(x[:,-1]),model.embed.weight)
    return scores, Cache(layers,length,capacity,cos,sin)


@torch.inference_mode()
def decode(model, ids, cache):
    if model.mode in TEAM_MODES:
        if model.training or ids.shape != (cache.batch, 1) or cache.position >= cache.capacity:
            raise ValueError("Expected one token per cached sequence and free cache capacity")
        return team_forward(model, ids, cache)
    pos = cache.position
    if model.training or ids.shape != (cache.layers[0].keys.size(0),1) or pos >= cache.capacity:
        raise ValueError("Expected one token per cached sequence and free cache capacity")
    x = model.embed(ids).bfloat16()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for layer, stored in zip(model.blocks,cache.layers):
            # Single-row GEMV and prefill GEMM round BF16 projections differently.
            # A small tile keeps DSA's discrete top-k routing close to prefix inference.
            routed = stored.index_keys is not None
            tile = x.expand(-1,32,-1).contiguous() if routed else x
            u = layer.ln1(tile)
            cos, sin = cache.cos[pos:pos+1], cache.sin[pos:pos+1]
            q,k,v = qkv(layer,tile,cos,sin,u)
            if routed:
                q,k,v = q[:,:,:1],k[:,:,:1],v[:,:,:1]
            h = stored.keys.size(1)
            slot = pos if stored.state is None else pos%64
            visible = pos+1 if stored.state is None else min(64,pos+1)
            stored.keys[:,:,slot:slot+1].copy_(k[:,:h])
            stored.values[:,:,slot:slot+1].copy_(v[:,:h])
            if stored.index_keys is None:
                yc = F.scaled_dot_product_attention(q[:,:h],stored.keys[:,:,:visible],stored.values[:,:,:visible])
            else:
                iq,ik,gate = layer.indexer.project(u,cos,sin)
                iq,ik,gate = iq[:,:1],ik[:,:1],gate[:,:1]
                stored.index_keys[:,pos:pos+1].copy_(ik)
                from dsa_cached_selector import select_last
                from sparse_read import sparse_cached_read
                idx = select_last(iq,stored.index_keys,gate,pos)
                yc = sparse_cached_read(q,stored.keys,stored.values,idx,pos)
            if stored.state is not None:
                q1,k1,v1 = (a[:,h:,0].float().contiguous() for a in (q,k,v))
                lin, stored.state = triton_step(q1,k1,v1,stored.state,sharp=True)
                yc = torch.cat((yc,lin[:,:,None].to(yc.dtype)),1)
            if routed:
                yc = yc.expand(-1,-1,tile.size(1),-1)
                x = residual(layer,tile,yc)[:,:1].contiguous()
            else:
                x = residual(layer,x,yc)
        logits = F.linear(model.norm(x[:,0]),model.embed.weight)
    cache.position += 1
    return logits
