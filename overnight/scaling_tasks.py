"""Score the same ten public tasks at a given pretraining or SFT checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from bench_likelihood import run as score_answers
from scratch_lm import load_gpt
from scratch_sft import qa, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",required=True,type=Path)
    parser.add_argument("--name",required=True)
    args = parser.parse_args()
    directory = Path("results/scaling/benchmarks")
    directory.mkdir(exist_ok=True,parents=True)
    questions = Path("runs/overnight/bench/questions.jsonl")
    manifest = json.loads((questions.parent/"manifest.json").read_text())
    assert hashlib.sha256(questions.read_bytes()).hexdigest() == manifest["questions_sha256"]
    model = load_gpt(args.weights,device="cuda")
    tok = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    rows = qa(model,tok)
    assert len(rows)==1252 and len({(r["task"],r["idx"]) for r in rows})==1252
    write_jsonl(directory/f"{args.name}-letter.jsonl",rows)
    del model
    torch.cuda.empty_cache()
    score_answers(SimpleNamespace(model="scratch",weights=args.weights,adapter=None,
                                  output=directory/f"{args.name}-answers.jsonl"))
    with args.weights.open("rb") as src:
        sha = hashlib.file_digest(src,"sha256").hexdigest()
    (directory/f"{args.name}-run.json").write_text(json.dumps(dict(checkpoint=str(args.weights),sha256=sha,
            questions_sha256=manifest["questions_sha256"], n=len(rows)),indent=2)+"\n")


if __name__ == "__main__":
    main()
