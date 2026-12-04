"""Fit the project's lexical tool router on the matched SFT split."""
import argparse
import hashlib
import json
from pathlib import Path

from tool_retrieval import choose, fit_schema_encoder, ranks, schema_text


def catalog_ranks(train, test, original):
    """Keep the original three schemas and add nested train-only distractor names."""
    extractor = fit_schema_encoder(train)
    catalog = sorted({(f["function"]["name"], schema_text(f)) for row in train for f in row["tools"]})
    q = extractor.transform([row["query"] for row in test])
    descriptions = extractor.transform([text for _, text in catalog])
    scores = (q @ descriptions.T).toarray() * 0.5
    sizes = ["3", "8", "32", "128", "all"]
    ranks_by_id = {}
    totals = {size: dict(top1=0, top3=0, reciprocal_rank=0., min_names=None, max_names=0) for size in sizes}
    for row, three, affinities in zip(test, original, scores):
        assert row["id"] == three["id"]
        all_names = {}
        for (name,_), score in zip(catalog, affinities):
            all_names[name] = max(score, all_names.get(name, 0.))
        menu = dict(zip(three["names"], three["schema"]))
        extras = sorted(all_names.keys() - menu.keys(),
                        key=lambda name: hashlib.sha256(f"{row['id']}:{name}".encode()).digest())
        ranks_by_id[row["id"]] = {}
        for size in sizes:
            count = len(extras) if size == "all" else int(size) - len(menu)
            expanded = dict(menu)
            expanded.update((n,all_names[n]) for n in extras[:count])
            ordered = sorted(expanded, key=lambda n: (-expanded[n], n))
            rank = ordered.index(three["gold"]) + 1
            ranks_by_id[row["id"]][size] = rank
            agg = totals[size]
            agg["top1"] += int(rank == 1)
            agg["top3"] += int(rank <= 3)
            agg["reciprocal_rank"] += 1/rank
            agg["min_names"] = min(agg["min_names"] or len(ordered), len(ordered))
            agg["max_names"] = max(agg["max_names"], len(ordered))
            if size == "3" and ordered[0] != choose(three, 0.):
                raise ValueError(f"Original-menu retrieval differs for {row['id']}")
    for v in totals.values():
        v["mrr"] = v.pop("reciprocal_rank") / len(test)
    return dict(training_catalog_names=len({n for n,_ in catalog}),
                training_catalog_schemas=len(catalog), by_size=totals, ranks_by_id=ranks_by_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/overnight/scaling-sft-data"))
    parser.add_argument("--out", type=Path, default=Path("results/overnight/scaling-sft"))
    args = parser.parse_args()
    splits = {}
    hashes = {}
    for split in ("train", "val", "test"):
        payload = (args.data / f"{split}.jsonl").read_bytes()
        hashes[split] = hashlib.sha256(payload).hexdigest()
        splits[split] = [row for line in payload.splitlines()
                         if (row := json.loads(line))["source"] == "tools"]
    development = ranks(splits["train"], splits["val"])
    weights = (0., .25, .5, .75, 1.)
    scores = {w: sum(choose(r, w) == r["gold"] for r in development) for w in weights}
    best = max(weights, key=scores.__getitem__)
    heldout = ranks(splits["train"], splits["test"])
    predictions = {r["id"]: choose(r, best) for r in heldout}
    output = dict(split_sha256=hashes, train=len(splits["train"]), val=len(development),
                  validation_correct=scores, selected_weight=best, test=len(heldout),
                  test_correct=sum(predictions[r["id"]] == r["gold"] for r in heldout),
                  predictions=predictions)
    output["catalog"] = catalog_ranks(splits["train"], splits["test"], heldout)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lexical-router.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
