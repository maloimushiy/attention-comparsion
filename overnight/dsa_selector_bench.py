"""Measure standalone indexer and checkpoint inference changes; run from the project root."""

from statistics import median
from types import MethodType

import torch

from overnight.dsa import RESULT, save_table
from overnight.dsa_selector import fast_forward, tiled_select
from text_lm import corpus, evaluate
from text_tasks import load_model


def scores(q, k, gate):
    products = q.transpose(1, 2) @ k.transpose(-2, -1)[:, None]
    return (products.relu() * gate.transpose(1, 2)[..., None]).sum(1)


def native(q, k, g):
    s = scores(q, k, g).float()
    return (
        s.masked_fill(
            torch.ones(s.shape[-2:], device=q.device, dtype=torch.bool).triu(1),
            -torch.inf,
        )
        .topk(min(16, s.size(-1)))
        .indices
    )


def bench(fn):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    times = []
    for _ in range(20):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        output = fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del output
    return dict(
        p50_ms=median(times),
        p20_ms=sorted(times)[4],
        p80_ms=sorted(times)[15],
        extra_peak_mib=(torch.cuda.max_memory_allocated() - initial) / 2**20,
    )


@torch.inference_mode()
def main():
    RESULT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(9908)
    dev = dict(device="cuda", dtype=torch.bfloat16)
    verified = []
    for t in (1, 9, 29, 127, 129, 513, 1031):
        for integer in (True, False):
            rng = (
                (lambda *shape: torch.randint(-2, 3, shape, device="cuda").bfloat16())
                if integer
                else (lambda *shape: torch.randn(*shape, **dev))
            )
            q = rng(2, t, 2, 16)
            k = rng(2, t, 16)
            g = rng(2, t, 2)
            s = scores(q, k, g).float()
            ki = torch.arange(t, device="cuda")
            future = ki[None, :] > ki[:, None]
            s.masked_fill_(future, -torch.inf)
            got = tiled_select(q, k, g).long()
            selected = s.gather(-1, got.clamp_min(0)).masked_fill(got < 0, -torch.inf)
            ideal, indices = s.flip(-1).sort(descending=True, stable=True)
            indices = (t - 1 - indices)[:, :, :16]
            n = min(t, 16)
            valid = ki[None, :, None] >= torch.arange(16, device="cuda")
            assert ((got >= 0) == valid).all() and (got <= ki[None, :, None]).all()
            assert ~(
                (got.sort(-1).values.diff(dim=-1) == 0)
                & (got.sort(-1).values[..., 1:] >= 0)
            ).any()
            regret = (
                (
                    (ideal[:, :, :n] - selected[:, :, :n]).masked_fill(
                        ~valid[:, :, :n], 0
                    )
                )
                .abs()
                .max()
                .item()
            )
            mismatch = ((got[:, :, :n] != indices) & valid[:, :, :n]).sum().item()
            # Integer inputs make all partial dot products and nonzero scores exact.
            if integer:
                assert mismatch == 0, (t, mismatch)
            torch.testing.assert_close(
                selected[:, :, :n], ideal[:, :, :n], rtol=0.02, atol=0.04
            )
            verified.append(
                dict(
                    t=t,
                    integer=integer,
                    max_score_delta=regret,
                    index_mismatches=mismatch,
                    valid_keys=int(valid.sum()) * q.shape[0],
                )
            )
    save_table(RESULT / "selector-correctness.csv", verified)
    rows = []
    for t in (1024, 2048, 4096, 8192, 10240):
        b = 1
        q, k, g = (
            torch.randn(b, t, 2, 16, **dev),
            torch.randn(b, t, 16, **dev),
            torch.randn(b, t, 2, **dev),
        )
        for tag, fn in [("native", native), ("tiled", tiled_select)]:
            row = dict(
                benchmark="indexer",
                context=t,
                batch=b,
                backend=tag,
                **bench(lambda: fn(q, k, g)),
            )
            print(row, flush=True)
            rows.append(row)
            save_table(RESULT / "selector-benchmark.csv", rows)
    _, (_, _, test) = corpus()
    quality = []
    for ct in (1024, 2048):
        model = load_model("dsa", 256, context=ct)
        inputs = test[: 8 * ct].cuda().reshape(8, ct)
        for tag in ("native", "tiled"):
            for block in model.blocks:
                if tag == "native":
                    block.sparse_backend = "triton"
                else:
                    block.forward = MethodType(fast_forward, block)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                row = dict(
                    benchmark="checkpoint",
                    context=ct,
                    batch=8,
                    backend=tag,
                    **bench(lambda: model(inputs)),
                )
            print(row, flush=True)
            rows.append(row)
            save_table(RESULT / "selector-benchmark.csv", rows)
            r = evaluate(model, test.cuda(), ct, 2, anchor=2048)
            quality.append(dict(backend=tag, **r))
            save_table(RESULT / "selector-quality.csv", quality)


if __name__ == "__main__":
    main()
