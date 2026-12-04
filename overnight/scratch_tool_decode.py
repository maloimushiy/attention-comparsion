"""Constrain the function name and let the small instruction model generate arguments."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scratch_lm import load_gpt
from scratch_sft import DATA, OUTPUT, encode, generation, loss_batch, write_jsonl


@torch.inference_mode()
def prepare(model, tok, rows, reverse, lookup=None):
    prepared = []
    for row in rows:
        if reverse:
            row = {**row, "tools": list(reversed(row["tools"]))}
        ex = encode(row, tok)
        opening = '{"name":'
        # Candidate strings consist solely of the names listed in the prompt.
        names = [entry["function"]["name"] for entry in row["tools"]]
        if lookup is None:
            queries = []
            for name in names:
                queries.append({"pre": ex["pre"] + tok.encode(opening).ids,
                                "ans": tok.encode(json.dumps(name, ensure_ascii=False)).ids})
            losses = loss_batch(model, queries, False)
            j = min(range(len(names)), key=lambda k: losses[k]/len(queries[k]["ans"]))
            selected = names[j]
        else:
            selected = lookup[row["id"]]
            assert selected in names
        forced = opening + json.dumps(selected, ensure_ascii=False) + ',"arguments":'
        prepared.append({**ex, "pre": ex["pre"] + tok.encode(forced).ids, "forced_text": forced})
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    model = load_gpt(args.weights, device="cuda")
    tok = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    rows = [r for s in (DATA/"test.jsonl").read_text().splitlines() if (r:=json.loads(s))["source"]=="tools"]
    router_rows = [json.loads(s) for s in (OUTPUT/"retrieval-router.jsonl").read_text().splitlines()]
    lookup = {r["id"]: r["pred"] for r in router_rows}
    for label, reverse, route in (("original", False, None), ("reversed", True, None), ("retrieval", False, lookup)):
        group = prepare(model, tok, rows, reverse, route)
        preds = generation(model, tok, group)
        write_jsonl(OUTPUT/f"{args.name}-schema-{label}.jsonl", preds)


if __name__ == "__main__":
    main()
