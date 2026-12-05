"""Fixture and CUDA parity checks for vectorized portable Mamba-3."""
import argparse
import json
from pathlib import Path

import torch

from attention_lab.mamba_portable import PortableMamba3, siso_scan
from attention_lab.model import Config
from overnight.team_mamba import BatchedMamba3, batched_scan


def compare_scan(length, device):
    torch.manual_seed(407 + length)
    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float64)
    inputs = [rand(1,2,length,8), rand(1,2,length,8), rand(1,2,length,5),
              -rand(1,2,length).abs()*.03, rand(1,2,length), rand(1,2,length),
              rand(1,2,8,5), rand(1,2,1,8), rand(1,2,1,5)]
    def run(fn):
        args = [x.detach().requires_grad_() for x in inputs]
        y, states = fn(*args[:6], initial=args[6:])
        value = y.square().mean() + sum(s.square().mean() for s in states)
        return [y, *states], torch.autograd.grad(value, args)
    left, ga = run(siso_scan)
    right, gb = run(batched_scan)
    for a,b in zip([*left,*ga],[*right,*gb]):
        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-9)
    return dict(length=length, output_abs=max((a-b).abs().max().item() for a,b in zip(left,right)),
                gradient_abs=max((a-b).abs().max().item() for a,b in zip(ga,gb)))


def compare_layer(device, tf32):
    torch.manual_seed(723)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    cfg = Config("mamba3",width=128,heads=4,head_dim=32,state_dim=32)
    ref = PortableMamba3(cfg).to(device)
    model = BatchedMamba3(cfg).to(device)
    model.load_state_dict(ref.state_dict())
    x = torch.randn(2, 1025, 128, device=device)
    outputs, gradients = [], []
    for m in (ref, model):
        xx = x.detach().requires_grad_()
        y, cache, _ = m(xx[:, :1001], use_cache=True)
        suffix, _, _ = m(xx[:,1001:], cache=cache, use_cache=True, offset=1001)
        out = torch.cat((y,suffix),1)
        outputs.append(out.detach())
        gradients.append(torch.autograd.grad(out.square().mean(), (xx,*m.parameters())))
    torch.testing.assert_close(*outputs, rtol=.01 if tf32 else 1e-4, atol=.003 if tf32 else .0001)
    for a,b in zip(*gradients):
        torch.testing.assert_close(a,b,rtol=.02 if tf32 else .001,atol=1e-5 if tf32 else 1e-6)
    return dict(tf32=tf32, output_abs=(outputs[0]-outputs[1]).abs().max().item(),
                gradient_abs=max((a-b).abs().max().item() for a,b in zip(*gradients)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                scan=[compare_scan(t,"cuda") for t in (31,32,33,65,191,1024,10240)],
                layer=[compare_layer("cuda",tf32) for tf32 in (False,True)])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
