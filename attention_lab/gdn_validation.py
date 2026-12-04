"""Проверки CUDA FLA относительно последовательного независимого эталона."""
import copy
import torch
from torch.nn import functional as F

from .gdn_course import sequential_reference, make_model


def _compare(actual, expected, rtol=.06, atol=.03):
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
    return (actual.float()-expected.float()).abs().max().item()


def check_fla(device):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    # Нечётная длина пересекает границу chunk=64. Ненулевое initial_state.
    rng = torch.Generator(device='cpu').manual_seed(103)
    def rand(*shape): return torch.randn(*shape, generator=rng).to(device)
    q, k = [F.normalize(rand(2, 73, 4, 32), dim=-1).to(torch.bfloat16) for _ in range(2)]
    v = (rand(2,73,4,32)*.3).to(torch.bfloat16)
    g = -F.softplus(rand(2,73,4))*.1
    beta = rand(2,73,4).sigmoid()
    h0 = rand(2,4,32,32)*.05
    raw = (q,k,v,g,beta,h0)
    inputs = tuple(x.detach().requires_grad_() for x in raw)
    ref_inputs = tuple(x.detach().float().requires_grad_() for x in raw)
    y,s = chunk_gated_delta_rule(*inputs[:5], scale=1., initial_state=inputs[5], output_final_state=True,chunk_size=64)
    ry,rs = sequential_reference(*ref_inputs[:5], initial=ref_inputs[5])
    result = {'chunk_output_max_abs':_compare(y,ry),'chunk_state_max_abs':_compare(s,rs)}
    dy = rand(*y.shape)*.1; ds = rand(*s.shape)*.1
    a = torch.autograd.grad((y.float()*dy).sum()+(s.float()*ds).sum(),inputs)
    b = torch.autograd.grad((ry*dy).sum()+(rs*ds).sum(),ref_inputs)
    result['gradient_max_abs'] = {name:_compare(x,z,rtol=.1,atol=.025) for name,x,z in zip(('q','k','v','g','beta','initial_state'),a,b)}
    with torch.inference_mode():
        def chunk(lo,hi,state):
            return chunk_gated_delta_rule(*(t[:,lo:hi].contiguous() for t in raw[:5]),scale=1.,initial_state=state,output_final_state=True,chunk_size=64)
        z1,st1=chunk(0,37,h0); z2,st2=chunk(37,72,st1)
        saved=st2.clone()
        z3,st3=fused_recurrent_gated_delta_rule(*(t[:,72:].contiguous() for t in raw[:3]),g=g[:,72:].contiguous(),beta=beta[:,72:].contiguous(),scale=1.,initial_state=st2,output_final_state=True)
        result['split_output_max_abs']=_compare(torch.cat((z1,z2,z3),1),y)
        result['split_state_max_abs']=_compare(st3,s)
        torch.testing.assert_close(st2,saved,rtol=0,atol=0)
    return result


def check_course_layer(device):
    """Проверка настоящего слоя курса, включая градиенты всех проекций и гейтов."""
    fast = make_model('gdn', device, layers=1).blocks[0].mixer
    ref = copy.deepcopy(fast.layer)
    ref.scan_kernel = 'torch'; ref._fla_enabled = None
    x = torch.randn(2,73,128,device=device,requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        y,_,_=fast(x); z=ref(xr)
    tol = .06 if device.type=='cuda' else 1e-4
    atol = .03 if device.type=='cuda' else 1e-5
    result = {'layer_output_max_abs':_compare(y,z,rtol=tol,atol=atol)}
    dy = torch.randn_like(y)*.1
    a = torch.autograd.grad(y,(x,*fast.layer.parameters()),dy)
    b = torch.autograd.grad(z,(xr,*ref.parameters()),dy)
    result['layer_gradient_max_abs'] = max(_compare(u,v,rtol=tol*2,atol=atol*2) for u,v in zip(a,b))
    fast.eval()
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        a,s,_=fast(x[:,:37],use_cache=True)
        b,s,_=fast(x[:,37:72],cache=s,use_cache=True,offset=37)
        saved=s['state'].clone(); c,s2,_=fast(x[:,72:],cache=s,use_cache=True,offset=72)
        result['layer_split_max_abs']=_compare(torch.cat((a,b,c),1),y,rtol=tol,atol=atol)
        torch.testing.assert_close(s['state'],saved,rtol=0,atol=0)
        from .model import state_bytes
        assert state_bytes(s)==state_bytes(s2)
    return result
