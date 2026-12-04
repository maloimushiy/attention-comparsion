"""Линейное causal attention с нормализатором и FP32 состоянием."""
import math
import torch
import torch.nn.functional as F


def features(x, kind):
    x = x.float()
    if kind in ('linear', 'decay'):
        return F.elu(x) + 1
    def phi(z, temperature=4):
        return (temperature * math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1)).softmax(-1)
    if kind == 'product':
        if x.shape[-1] % 2:
            raise ValueError('Product requires an even head dimension')
        a, b = x.chunk(2, -1)
        return (phi(a).unsqueeze(-1) * phi(b).unsqueeze(-2)).flatten(-2)
    if kind in ('sharp', 'hot8'):
        return phi(x, 8 if kind == 'hot8' else 4)
    raise ValueError(kind)


def positive_attention(q, k, v, decay=1., chunk=32, initial=None, return_state=False):
    """Входы [B,H,T,F], V [B,H,T,D]. O(T) при фиксированном chunk/F/D.

    Ограниченное масштабирование префиксов исключает переполнение 1/decay**T.
    Дополненные позиции не пишутся в состояние и не учитываются в decay.
    """
    if not 0 < decay <= 1 or chunk < 1 or q.shape != k.shape or q.shape[:-1] != v.shape[:-1] or q.ndim != 4 or q.shape[2] == 0:
        raise ValueError('Invalid linear attention inputs')
    with torch.autocast(q.device.type, enabled=False):
        q, k, v = q.float(), k.float(), v.float()
        b,h,t,f = q.shape; d = v.shape[-1]
        state = q.new_zeros(b,h,f,d+1) if initial is None else initial.float()
        if state.shape != (b,h,f,d+1):
            raise ValueError('Invalid initial state')
        # Для экстремального decay ограничиваем и внутриблочное масштабирование.
        if decay < 1:
            chunk = min(chunk, max(1, int(20 / -math.log(decay))))
        n = t // chunk
        outputs = []
        if n:
            a,c = [z[:,:,:n*chunk].reshape(b,h,n,chunk,f) for z in (q,k)]
            z = F.pad(v[:,:,:n*chunk], (0,1), value=1).reshape(b,h,n,chunk,d+1)
            pos = torch.arange(chunk, device=q.device, dtype=torch.float32)
            lag = pos[:,None] - pos[None,:]
            local = ((a @ c.transpose(-1,-2)) * (decay ** lag.clamp_min(0)) * (lag>=0)) @ z
            writes = (c * (decay ** (chunk-1-pos))[:,None]).transpose(-1,-2) @ z
            if decay == 1:
                ends = writes.cumsum(2) + state.unsqueeze(2)
                prefix = torch.cat((state.unsqueeze(2), ends[:,:,:-1]), 2)
                state = ends[:,:,-1]
            else:
                # Ограничиваем показатель экспоненты в каждом scan-сегменте.
                group = max(1, min(64, int(20 / (-math.log(decay)*chunk))))
                pref = []
                for tape in writes.split(group, 2):
                    powers = torch.exp(torch.arange(tape.shape[2], device=q.device)* (chunk*math.log(decay))).view(1,1,-1,1,1)
                    ends = (tape / powers).cumsum(2)*powers + state.unsqueeze(2)*powers*(decay**chunk)
                    pref.append(torch.cat((state.unsqueeze(2), ends[:,:,:-1]),2))
                    state = ends[:,:,-1]
                prefix = torch.cat(pref,2)
            out = local + (a @ prefix) * (decay ** (pos+1))[:,None]
            outputs.append(out.reshape(b,h,n*chunk,d+1))
        if n*chunk < t:
            a,c,z = q[:,:,n*chunk:], k[:,:,n*chunk:], F.pad(v[:,:,n*chunk:],(0,1),value=1)
            m = a.shape[2]; pos = torch.arange(m,device=q.device,dtype=torch.float32)
            lag = pos[:,None]-pos[None,:]
            local = ((a @ c.transpose(-1,-2))*(decay**lag.clamp_min(0))*(lag>=0)) @ z
            outputs.append(local+(a@state)*(decay**(pos+1))[:,None])
            state = state*(decay**m)+(c*(decay**(m-1-pos))[:,None]).transpose(-1,-2)@z
        out = torch.cat(outputs,2)
        out = out[...,:-1]/out[...,-1:].clamp_min(1e-6)
        return (out,state.clone(memory_format=torch.contiguous_format)) if return_state else out
