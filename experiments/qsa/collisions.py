"""Accuracy split by whether the query key repeats in the random filler before the query.

The course generator fills everything outside the key-value prefix and the queries with uniform
random tokens, so a key can reappear there; the token after it then matches the query too.
Writes results/qsa/filler-collisions.csv.
"""
import torch

from qsa import ROOT, SparseRecallModel
from report import describe
from run import load_shards

MODELS = ("full", "dsa", "qsa-r1", "qsa-r4", "qsa-r4-d32", "qsa-r4-d64")
SEEDS = (73, 101, 137)


def main():
    shards, _ = load_shards()
    rows = []
    for keys in (8, 32, 128):
        x, pos, y = (t.cuda() for t in shards["test", 512, keys])
        t = torch.arange(x.size(1), device="cuda")
        repeat = ((x[:, None, :] == x.gather(1, pos)[..., None]) & (t >= 2 * keys) & (t < pos[..., None])).any(-1)
        for model in MODELS:
            kind, block, dim, _ = describe(model)
            for seed in SEEDS:
                m = SparseRecallModel(kind, block=block or 4, k=16 // (block or 4), index_dim=dim).cuda().eval()
                m.load_state_dict(torch.load(ROOT / f"runs/qsa/{model}-s{seed}/final.pt", weights_only=True))
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = torch.cat([m(x[i:i + 64], pos[i:i + 64])[0].argmax(-1) for i in range(0, len(x), 64)])
                ok = pred == y
                rows.append(dict(model=model, seed=seed, keys=keys, queries_repeat=int(repeat.sum()),
                                 correct_repeat=int(ok[repeat].sum()), queries_clean=int((~repeat).sum()),
                                 correct_clean=int(ok[~repeat].sum())))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/qsa/filler-collisions.csv", index=False)
    g = df.groupby(["keys", "model"]).sum(numeric_only=True)
    print((100 * g.correct_repeat / g.queries_repeat).rename("repeat_acc").to_frame()
          .join((100 * g.correct_clean / g.queries_clean).rename("clean_acc"))
          .join((100 * g.queries_repeat / (g.queries_repeat + g.queries_clean)).rename("repeat_share")).round(2))


if __name__ == "__main__":
    main()
