"""Issue #2: адаптер закреплённого курсового GatedDeltaNet к общему Model.

Веса и обучающий forward принадлежат upstream. Дополнительный cached path
использует те же проекции/гейты и FLA chunk/fused_recurrent с scale=1.
"""
import importlib.util
from functools import lru_cache
from dataclasses import replace
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .model import Config, Model
from .tasks import ROOT, verify_upstream


@lru_cache(maxsize=1)
def load_course():
    verify_upstream()
    root = (ROOT / 'upstream').resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # Не импортируем registry всех моделей: Mamba и другие необязательные backend.
    name = '_attention_lab_course_gdn'
    path = root / 'models/gated_deltanet.py'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Невозможно импортировать {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def sequential_reference(q, k, v, g, beta, initial=None):
    """Независимый эталон: g — log(decay), q/k уже нормализованы.

    Layout B,T,H,D; состояние B,H,K,V. scale=1 как в курсе.
    Не изменяет initial in-place; поддерживает autograd по всем аргументам.
    """
    with torch.autocast(q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q, k, v, g, beta = (a.to(dtype) for a in (q, k, v, g, beta))
        state = q.new_zeros(q.shape[0], q.shape[2], q.shape[-1], v.shape[-1]) if initial is None else initial.to(dtype)
        ys = []
        for i in range(q.shape[1]):
            state = state * g[:, i].exp()[..., None, None]
            prediction = torch.einsum('bhk,bhkv->bhv', k[:, i], state)
            error = beta[:, i, :, None] * (v[:, i] - prediction)
            state = state + torch.einsum('bhk,bhv->bhkv', k[:, i], error)
            ys.append(torch.einsum('bhk,bhkv->bhv', q[:, i], state))
        return torch.stack(ys, dim=1), state


def conv_with_history(raw, conv, history=None):
    """Причинная depthwise conv по новому блоку, без пересчёта истории.

    Храним d_conv-1 предыдущих сырых проекций в исходном dtype.
    """
    n = conv.kernel_size[0] - 1
    if history is None:
        history = raw.new_zeros(raw.shape[0], n, raw.shape[-1])
    context = torch.cat((history, raw), dim=1)
    y = F.conv1d(context.transpose(1, 2), conv.weight, conv.bias, groups=conv.groups)
    # clone: кеш не удерживает storage всего префикса.
    tail = context[:, -n:].clone() if n else raw.new_empty(raw.shape[0], 0, raw.shape[-1])
    return F.silu(y.transpose(1, 2)), tail


class CourseMixer(nn.Module):
    def __init__(self, layer, course_scan, backend):
        super().__init__()
        self.layer = layer
        self.course_scan = course_scan
        self.backend = backend

    def forward(self, x, cache=None, use_cache=False, offset=0, capacity=None, warm=False):
        layer = self.layer
        aux = x.new_zeros((), dtype=torch.float32)
        if not use_cache:
            # Не заменяем оригинальный обучающий forward.
            return layer(x), {}, aux
        parts, histories = [], []
        for i, name in enumerate(('q', 'k', 'v')):
            raw = getattr(layer, name + '_proj')(x)
            y, tail = conv_with_history(raw, getattr(layer, name + '_conv'),
                                        None if cache is None else cache['conv'][i])
            parts.append(y.reshape(*x.shape[:2], layer.nheads, -1).contiguous())
            histories.append(tail)
        q, k, v = parts
        g, beta = layer._gate_logits(x)
        state = None if cache is None else cache['state']
        if self.backend == 'fla':
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            kwargs = dict(q=q, k=k, v=v, g=g, beta=beta, scale=1., initial_state=state,
                          output_final_state=True, use_qk_l2norm_in_kernel=True,
                          use_gate_in_kernel=True, A_log=layer.A_log, dt_bias=layer.dt_bias,
                          use_beta_sigmoid_in_kernel=True, allow_neg_eigval=layer.allow_neg_eigval)
            if x.shape[1] == 1:
                y, state = fused_recurrent_gated_delta_rule(**kwargs)
            else:
                y, state = chunk_gated_delta_rule(**kwargs, chunk_size=layer.chunk_size)
        else:
            q, k = layer._normalize_qk(q, k)
            decay, beta = layer._activate_gates(g, beta)
            y, state = self.course_scan(q, k, v, decay, beta, initial_state=state)
        return layer._finish(y, layer.g_proj(x)), {'conv': tuple(histories), 'state': state}, aux


def make_model(arch, device, width=128, heads=4, layers=2, seed=73):
    """Общий backbone из attention_lab, без подсказки MQAR у обеих моделей."""
    if arch not in ('full', 'gdn'):
        raise ValueError(arch)
    torch.manual_seed(seed)
    config = Config('full', width=width, heads=heads, head_dim=width//heads, layers=layers,
                    sdpa_backend='flash' if device.type == 'cuda' else 'auto', mqar_hint=False)
    model = Model(config)
    # Tied embedding/head: стандартное малое начальное распределение,
    # иначе логит текущего токена порядка width при std=1.
    with torch.no_grad():
        model.embed.weight.normal_(0., .02)
    if arch == 'gdn':
        course = load_course()
        backend = 'fla' if device.type == 'cuda' else 'torch'
        cfg = course.Config(n_embd=width, n_head=heads, n_layer=layers, block_size=512,
                            vocab_size=1024, dropout=0., bias=False, expand_k=1., expand_v=1.,
                            scan_kernel=backend, chunk_size=64)
        # Сначала создан идентичный backbone, затем заменяются только token mixers.
        model.config = replace(config, arch="gdn")
        for i, block in enumerate(model.blocks):
            block.mixer = CourseMixer(course.GatedDeltaNet(cfg, layer_idx=i), course.gated_delta_scan, backend)
    return model.to(device)
