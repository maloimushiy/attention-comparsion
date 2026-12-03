"""Check the prefix backend against an explicit oracle and time trained-model forwards."""

import argparse

import torch
import torch.nn.functional as F

from fast_prefill import sharp_prefill
from sparse_bench import bench
from text_lm import corpus, evaluate
from text_tasks import load_model, save


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, choices=(1024, 2048), default=1024)
    ct = parser.parse_args().context
    suffix = "" if ct == 1024 else "-2048"
    torch.manual_seed(73)
    for t, d in ((1, 1), (31, 29), (32, 32), (95, 31), (128, 64)):
        q, k, v = [a.transpose(1, 2) for a in torch.randn(3, 2, t, 3, d, device="cuda")]
        q[:, :, 0].zero_()
        qf, kf = [
            (4 * d**0.5 * F.normalize(z.double(), dim=-1)).softmax(-1) for z in (q, k)
        ]
        weights = (qf @ kf.transpose(-2, -1)).tril()
        ref = (weights @ v.double()) / weights.sum(-1, keepdim=True).clamp_min(1.0e-6)
        torch.testing.assert_close(
            sharp_prefill(q, k, v).double(), ref, rtol=3e-4, atol=2e-5
        )
    _, (_, _, test) = corpus()
    x = test[: 8 * ct].reshape(8, ct).cuda()
    rows = []
    quality = []
    for mode in ("sharp", "hybrid"):
        model = load_model(mode, 256, context=ct)
        for t in (ct // 2, ct):
            for b in (1, 8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for backend in ("reference", "prefix"):
                        for block in model.blocks:
                            block.prefill_backend = backend
                        rows.append(
                            dict(
                                mode=mode,
                                width=256,
                                length=t,
                                batch=b,
                                backend=backend,
                                **bench(lambda model=model: model(x[:b, :t])),
                            )
                        )
        for backend in ("reference", "prefix"):
            for block in model.blocks:
                block.prefill_backend = backend
            quality.append(
                dict(
                    mode=mode,
                    backend=backend,
                    **evaluate(model, test.cuda(), ct, anchor=ct),
                )
            )
        del model
    save(f"prefill-bench{suffix}.csv", rows)
    save(f"prefill-quality{suffix}.csv", quality)
    print("FP64 prefix parity passed, including incomplete final blocks")


if __name__ == "__main__":
    main()
