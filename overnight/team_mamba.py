"""Batched version of the portable Mamba-3 SISO recurrence in attention_lab."""
import math

import torch
from torch.nn import functional as F

from attention_lab.mamba_portable import PortableMamba3, rotate, siso_scan


def batched_scan(q, k, v, log_a, beta, gamma, initial=None, chunk=32):
    """Combine independent block writes with their causal decay to each block end."""
    batch, heads, length, state_dim = q.shape
    if length <= chunk:
        return siso_scan(q, k, v, log_a, beta, gamma, initial, chunk)
    value_dim = v.size(-1)
    if initial is None:
        state = q.new_zeros(batch, heads, state_dim, value_dim)
        last_k, last_v = torch.zeros_like(k[:, :, :1]), torch.zeros_like(v[:, :, :1])
    else:
        state, last_k, last_v = initial
    previous_k = torch.cat((last_k, k[:, :, :-1]), 2)
    previous_v = torch.cat((last_v, v[:, :, :-1]), 2)
    pad = (-length) % chunk
    def blocks(x):
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return x.unflatten(2, (-1, chunk))

    queries, keys, values = (blocks(x) for x in (q, k, v))
    prev_keys, prev_values = blocks(previous_k), blocks(previous_v)
    decay = blocks(log_a.unsqueeze(-1)).squeeze(-1).cumsum(-1)
    current_weight = blocks(gamma.unsqueeze(-1)).squeeze(-1)
    previous_weight = blocks(beta.unsqueeze(-1)).squeeze(-1)

    within = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).clamp_max(0).exp().tril()
    local = ((queries @ keys.transpose(-2, -1)) * within * current_weight.unsqueeze(-2)) @ values
    local = local + ((queries @ prev_keys.transpose(-2, -1)) * within * previous_weight.unsqueeze(-2)) @ prev_values

    end = decay[..., -1]
    weight_to_end = (end.unsqueeze(-1) - decay).exp()
    writes = (keys * (weight_to_end * current_weight).unsqueeze(-1)).transpose(-2, -1) @ values
    writes = writes + (prev_keys * (weight_to_end * previous_weight).unsqueeze(-1)).transpose(-2, -1) @ prev_values
    # Higher precision only for differences of scalar prefix sums at long contexts.
    prefix = end.double().cumsum(-1)
    between = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).clamp_max(0).exp().tril().to(q.dtype)
    after = (between @ writes.flatten(-2)).unflatten(-1, (state_dim, value_dim))
    after = after + prefix.exp().to(q.dtype)[..., None, None] * state.unsqueeze(2)
    before = torch.cat((state.unsqueeze(2), after[:, :, :-1]), 2)
    output = local + (queries @ before) * decay.exp().unsqueeze(-1)
    return output.flatten(2, 3)[:, :, :length], (after[:, :, -1].contiguous(), k[:, :, -1:].clone(), v[:, :, -1:].clone())


class BatchedMamba3(PortableMamba3):
    """Author's projections, gates, rotations and cache; batch the SISO blocks."""
    def forward(self, x, cache=None, use_cache=False, offset=0, capacity=None, warm=False):
        batch, length, _ = x.shape
        z, v, k, q, dt, a, trap, angles = self.proj(x).split(
            (self.inner, self.inner, self.s, self.s, self.h, self.h, self.h, self.r), -1)
        with torch.autocast(x.device.type, enabled=False):
            v = v.float().reshape(batch, length, self.h, self.p).transpose(1, 2)
            z = z.float().reshape(batch, length, self.h, self.p).transpose(1, 2)
            dt = F.softplus(dt.float() + self.dt_bias).transpose(1, 2)
            log_a = -F.softplus(a.float()).clamp_min(1e-4).transpose(1, 2) * dt
            trap = trap.float().sigmoid().transpose(1, 2)
            beta, gamma = (1-trap)*dt*log_a.exp(), trap*dt
            angle = (angles.float().tanh()[:, None] * math.pi * dt.unsqueeze(-1)).cumsum(2)
            if cache is not None:
                angle = angle + cache["angle"]
            k = rotate(self.bn(k.float())[:, None] + self.bb[None, :, None], angle)
            q = rotate(self.cn(q.float())[:, None] + self.cb[None, :, None], angle)
            y, state = batched_scan(q, k, v, log_a, beta, gamma, None if cache is None else cache["state"])
            y = (y + v * self.D[None, :, None, None]) * F.silu(z)
        next_cache = {"state": state, "angle": angle[:, :, -1:].remainder(2*math.pi).clone()} if use_cache else None
        return self.out(y.transpose(1, 2).reshape(batch, length, self.inner).to(x.dtype)), next_cache, x.new_zeros((), dtype=torch.float32)
