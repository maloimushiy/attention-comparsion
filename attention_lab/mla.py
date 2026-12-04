"""MLA с общим latent KV-cache и отдельным позиционным ключом (DeepSeek-V2 §2.1)."""
import torch
from torch import nn

from .model import Model, rope, sdpa, state_bytes


class MLAMixer(nn.Module):
    """В кеше только нормализованный latent и один RoPE-ключ на токен.

    Вариант reconstruct: up-projection всей используемой истории на каждом шаге.
    Не используется absorption; декомпрессия входит в измерение latency.
    """

    def __init__(self, config, rank: int, rope_dim: int):
        super().__init__()
        if rank < 1 or rope_dim < 2 or rope_dim >= config.head_dim or rope_dim % 2:
            raise ValueError('Некорректный rank или размер RoPE')
        self.c = config
        self.rank = rank
        self.rope_dim = rope_dim
        self.content_dim = config.head_dim - rope_dim
        h, d = config.heads, config.head_dim
        self.q = nn.Linear(config.width, h * d, bias=False)
        self.kv_down = nn.Linear(config.width, rank + rope_dim, bias=False)
        self.kv_norm = nn.RMSNorm(rank)
        self.kv_up = nn.Linear(rank, h * (self.content_dim + d), bias=False)
        self.out = nn.Linear(h * d, config.width, bias=False)

    def project(self, x, offset):
        b, t, _ = x.shape
        q = self.q(x).reshape(b, t, self.c.heads, self.c.head_dim).transpose(1, 2)
        qc, qr = q.split((self.content_dim, self.rope_dim), dim=-1)
        q = torch.cat((qc, rope(qr, offset)), dim=-1).contiguous()
        latent, pe = self.kv_down(x).split((self.rank, self.rope_dim), dim=-1)
        # RMSNorm с FP32-весами может повысить dtype при autocast.
        latent = self.kv_norm(latent).to(latent.dtype)
        pe = rope(pe.unsqueeze(1), offset).squeeze(1)
        return q, latent, pe

    def decompress(self, latent, pe):
        b, t, _ = latent.shape
        h, d = self.c.heads, self.c.head_dim
        kv = self.kv_up(latent).reshape(b, t, h, self.content_dim + d).transpose(1, 2)
        kc, v = kv.split((self.content_dim, d), dim=-1)
        k = torch.cat((kc, pe.unsqueeze(1).expand(-1, h, -1, -1)), dim=-1)
        # Последняя размерность stride=1; Flash SDPA не требует contiguous V.
        return k, v

    def forward(self, x, cache=None, use_cache=False, offset=0, capacity=None, warm=False):
        b, t, _ = x.shape
        if cache is not None and not use_cache:
            raise ValueError('Кеш требует use_cache=True')
        if offset < 0 or (cache is None and offset != 0):
            raise ValueError('Некорректный offset')
        q, latent, pe = self.project(x, offset)
        nxt = {}
        if use_cache:
            if cache is None:
                cap = t if capacity is None else capacity
                cache = {'latent': latent.new_empty(b, cap, self.rank),
                         'pe': pe.new_empty(b, cap, self.rope_dim)}
            end = offset + t
            if end > cache['latent'].shape[1]:
                raise ValueError('Превышена ёмкость кеша')
            cache['latent'][:, offset:end].copy_(latent)
            cache['pe'][:, offset:end].copy_(pe)
            latent, pe = cache['latent'][:, :end], cache['pe'][:, :end]
            nxt = cache
        k, v = self.decompress(latent, pe)
        if offset == 0:
            y = sdpa(q, k, v, self.c.sdpa_backend, causal=True)
        elif t == 1:
            # Все ключи уже находятся в допустимом причинном префиксе.
            y = sdpa(q, k, v, self.c.sdpa_backend)
        else:
            j = torch.arange(k.shape[2], device=x.device)
            p = torch.arange(offset, offset+t, device=x.device)
            y = sdpa(q, k, v, 'auto', mask=j[None, :] <= p[:, None])
        y = y.transpose(1, 2).reshape(b, t, -1).to(x.dtype)
        return self.out(y), nxt, x.new_zeros((), dtype=torch.float32)


def build_model(config, rank=None, rope_dim=16):
    """Контрольный MHA и MLA различаются только token mixer."""
    if config.arch != 'full' or config.mqar_hint:
        raise ValueError('Ожидается обычная MHA-конфигурация без MQAR hint')
    model = Model(config)
    model.mla_rank = rank
    model.mla_rope_dim = rope_dim if rank is not None else None
    if rank is not None:
        for block in model.blocks:
            block.mixer = MLAMixer(config, rank, rope_dim)
    return model


def check_cache(cache, model, batch, capacity, dtype):
    """Проверяем физические storage, а не только теоретическую формулу."""
    c = model.config
    rank = model.mla_rank
    assert len(cache) == c.layers
    if rank is None:
        shapes = {'k': (batch, c.heads, capacity, c.head_dim),
                  'v': (batch, c.heads, capacity, c.head_dim)}
        per_token = 2*c.heads*c.head_dim
    else:
        shapes = {'latent': (batch, capacity, rank),
                  'pe': (batch, capacity, model.mla_rope_dim)}
        per_token = rank + model.mla_rope_dim
    for layer in cache:
        assert set(layer) == set(shapes)
        for key, shape in shapes.items():
            tensor = layer[key]
            assert tensor.shape == shape and tensor.dtype == dtype and tensor.is_contiguous()
    expected = c.layers * batch * capacity * per_token * torch.empty((), dtype=dtype).element_size()
    actual = state_bytes(cache)
    assert actual == expected, (actual, expected)
    return actual
