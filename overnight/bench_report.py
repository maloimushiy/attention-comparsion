"""Summarize paired public QA, instruction and long-context predictions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random

BASE = Path("results/overnight/bench")


def read(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def groups(label):
    output = defaultdict(dict)
    for task in ("qa", "likelihood", "long", "chat", "long-tool"):
        path = BASE / f"{label}-{task}.jsonl"
        if not path.exists():
            continue
        for row in read(path):
            idx = row["idx"]
            if task == "qa":
                output["choice_letter",row["task"]][idx] = row["correct"]
            elif task == "likelihood":
                for metric in ("norm","pmi"):
                    output["choice_"+metric,row["task"]][idx] = row[metric]["correct"]
            elif task == "chat":
                output["generation",row["task"]][idx] = row["correct"]
                output["truncated",row["task"]][idx] = row["truncated"]
            elif task == "long":
                name = ("missing" if row["removed"] else "present") + f'-{row["tokens"]}'
                output["register",name][idx] = row["correct"]
            else:
                key = f'{row["location"]}-{row["tokens"]}'
                output["call",key][idx,row["variant"]] = row["correct"]
                output["call_valid",key][idx,row["variant"]] = row["valid"]
                pairs = output["call_pair",key]
                pairs[idx] = pairs.get(idx, 1) * row["correct"]
    return output


def percentile_ci(deltas):
    rng = random.Random(345)
    n = len(deltas)
    draws = sorted(100*sum(rng.choices(deltas,k=n))/n for _ in range(2500))
    return draws[62], draws[2437]


def compare(base, candidate, directory):
    baseline, tuned = groups(base), groups(candidate)
    if baseline.keys() != tuned.keys():
        raise ValueError(f"Different completed evaluation groups: {baseline.keys() ^ tuned.keys()}")
    combined = []
    for (metric, task), b in baseline.items():
        t = tuned[metric, task]
        if b.keys() != t.keys():
            raise ValueError(f"Different example IDs for {metric} {task}")
        deltas = [t[k]-b[k] for k in b]
        lo, hi = percentile_ci(deltas)
        combined.append(dict(metric=metric, task=task, n=len(b), base_hits=sum(b.values()),
                             tuned_hits=sum(t.values()), delta_pp=round(100*sum(deltas)/len(b),2),
                             paired_95_low=round(lo,2), paired_95_high=round(hi,2)))
    if not combined:
        raise ValueError("No matching evaluations found")
    dest = directory / f"{base}-vs-{candidate}.csv"
    with dest.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    return combined


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    args = p.parse_args()
    compare(args.baseline, args.candidate, BASE)
