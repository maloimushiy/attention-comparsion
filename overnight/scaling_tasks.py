"""Score the same ten public tasks at a given pretraining or SFT checkpoint."""
import argparse
import hashlib
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from bench_likelihood import run as score_answers
from scratch_lm import load_gpt
from scratch_sft import qa, write_jsonl


def sha256(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def complete(metadata,checkpoint,questions,outputs):
    if not metadata.exists() or not all(p.is_file() for p in outputs):
        return False
    data = json.loads(metadata.read_text())
    return (data.get("sha256") == checkpoint and data.get("questions_sha256") == questions and
            data.get("prediction_sha256") == {p.name:sha256(p) for p in outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",required=True,type=Path)
    parser.add_argument("--name",required=True)
    args = parser.parse_args()
    directory = Path("results/scaling/benchmarks")
    directory.mkdir(exist_ok=True,parents=True)
    locks = Path("runs/overnight-scaling/checks")
    locks.mkdir(exist_ok=True,parents=True)
    with (locks/f"qa-{args.name}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluate(args,directory)


def evaluate(args,directory):
    questions = Path("runs/overnight/bench/questions.jsonl")
    manifest = json.loads((questions.parent/"manifest.json").read_text())
    assert hashlib.sha256(questions.read_bytes()).hexdigest() == manifest["questions_sha256"]
    output = directory/f"{args.name}-run.json"
    files = [directory/f"{args.name}-{method}.jsonl" for method in ("letter","answers")]
    checkpoint_hash = sha256(args.weights)
    if complete(output,checkpoint_hash,manifest["questions_sha256"],files):
        return
    model = load_gpt(args.weights,device="cuda")
    tok = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    rows = qa(model,tok)
    assert len(rows)==1252 and len({(r["task"],r["idx"]) for r in rows})==1252
    write_jsonl(directory/f"{args.name}-letter.jsonl",rows)
    del model
    torch.cuda.empty_cache()
    score_answers(SimpleNamespace(model="scratch",weights=args.weights,adapter=None,
                                  output=directory/f"{args.name}-answers.jsonl"))
    metadata = dict(checkpoint=str(args.weights),sha256=checkpoint_hash,
                    questions_sha256=manifest["questions_sha256"], n=len(rows),
                    prediction_sha256={p.name:sha256(p) for p in files})
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata,indent=2)+"\n")
    tmp.replace(output)


if __name__ == "__main__":
    main()
