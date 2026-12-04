"""Flag public QA items whose question text overlaps a training document."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import ahocorasick
import numpy as np
from tokenizers import Tokenizer


def words(text):
    return re.findall(r"[^\W_]+",text.lower(),flags=re.UNICODE)


def patterns(questions):
    mapping = defaultdict(set)
    for row in questions:
        stem = words(row["question"])
        # Short stems need an exact match of the entire question. Ignore
        # prompts below five words because matches there are uninformative.
        if len(stem)<5:
            continue
        width = min(len(stem),13)
        for i in range(len(stem)-width+1):
            mapping[" "+" ".join(stem[i:i+width])+" "].add((row["task"],row["idx"]))
    machine = ahocorasick.Automaton()
    for pattern, matches in mapping.items():
        machine.add_word(pattern,tuple(matches))
    machine.make_automaton()
    return machine


def scan(machine,text):
    return {key for _, group in machine.iter(" "+" ".join(words(text))+" ") for key in group}


def scan_source(machine, tok, folder):
    offsets = np.load(folder/"train.offsets.npy")
    ids = np.memmap(folder/"train.bin",dtype="<u2",mode="r")
    flagged = set()
    for left,right in zip(offsets[:-1],offsets[1:]):
        text = tok.decode(ids[left:right].tolist())
        flagged.update(scan(machine,text))
    return flagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/scaling/benchmarks/overlap.json"))
    args = parser.parse_args()
    questions = [json.loads(s) for s in Path("runs/overnight/bench/questions.jsonl").read_text().splitlines()]
    tok = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    machine = patterns(questions)
    found = {name:scan_source(machine,tok,Path(folder)) for name,folder in
             (("fineweb","runs/scaling-data/fineweb"),("pg19","runs/overnight-scratch/pg19"))}
    instructions = set()
    for s in Path("runs/overnight/sft/data/train.jsonl").read_text().splitlines():
        r = json.loads(s)
        instructions |= scan(machine, r["query"])
        instructions |= scan(machine, json.dumps(r["answer"],ensure_ascii=False))
    found["sft"] = instructions
    result = {"n":len(questions),"flagged":{k:sorted(v) for k,v in found.items()},
              "method":"case-insensitive 13-word contiguous question span, or complete 5–12-word stem; no matching across documents"}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print({k:len(v) for k,v in found.items()},flush=True)


if __name__ == "__main__":
    main()
