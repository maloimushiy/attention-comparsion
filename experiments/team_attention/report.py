"""Rebuild cross-method tables from per-run measurements and verify matched test sets."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results/team-attention"
RAW = RESULT / "raw"


def records(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def save(name, rows):
    if rows:
        with (RESULT / name).open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def shakespeare():
    groups = defaultdict(list)
    schedules = defaultdict(set)
    for path in sorted(RAW.glob("*-*/comparison.csv")):
        run = path.parent.name
        if not run.startswith(("kv-", "mla-")):
            continue
        meta = json.loads((path.parent / "metadata.json").read_text())
        for row in records(path):
            seed = int(row["seed"])
            assert meta["train_schedule_sha256"] == row["train_schedule_sha256"]
            schedules[seed].add((row["train_schedule_sha256"], meta["corpus_sha256"]))
            key = run.split("-")[0], row["architecture"], int(row["context"])
            groups[key].append(row)
    assert all(len(x) == 1 for x in schedules.values())
    result = []
    for (run, arch, length), rows in sorted(groups.items()):
        seeds = {row["seed"] for row in rows}
        assert len(rows) == len(seeds)
        assert len({r["test_targets"] for r in rows}) == 1
        result.append(dict(series=run, arch=arch, length=length, seeds=len(rows),
                           parameters=rows[0]["parameters"], targets_per_seed=rows[0]["test_targets"],
                           mean_ppl=mean(float(r["test_perplexity"]) for r in rows),
                           mean_nll=mean(float(r["test_nll"]) for r in rows),
                           train_tokens_s=mean(float(r["train_tokens"])/float(r["train_seconds"]) for r in rows),
                           decode_ms=mean(float(r["decode_p50_ms"]) for r in rows),
                           cache_mib_per_sequence=mean(float(r["cache_bytes_per_sequence"])/2**20 for r in rows)))
    save("shakespeare.csv", result)


def recall():
    old = ROOT / "results/attention-regimes/recall"
    hashes = {(r["length"], r["keys"]): r["sha256"] for r in json.loads((old/"data.json").read_text())["heldout"] if r["split"] == "test"}
    result = [dict(series="historical", arch=r["mode"], length=r["length"], keys=r["keys"], seeds=r["seeds"],
                   accuracy_pct=r["correct"], exact_pct=r["exact"], swap_pct=r["swap_correct"],
                   both_pct=r["both_correct"], stale_pct=r["stale"]) for r in records(old/"summary.csv")]
    groups = defaultdict(list)
    streams = defaultdict(set)
    for path in sorted((RAW/"paired").glob("*.json")):
        run = json.loads(path.read_text())
        streams[run["seed"]].add(run["training"]["training_stream_sha256"])
        for row in run["rows"]:
            assert hashes[row["length"], row["keys"]] == row["sha256"]
            groups[run["arch"], row["length"], row["keys"]].append((run["seed"], row))
    assert all(len(stream) == 1 for stream in streams.values())
    for (arch, length, keys), group in sorted(groups.items()):
        assert len(group) == len({seed for seed, _ in group})
        rows = [r for seed, r in group]
        row = dict(series="team_no_hint", arch=arch, length=length, keys=keys, seeds=len(rows))
        for name, num, den in [("accuracy_pct","correct","queries"),("exact_pct","exact","examples"),
                               ("swap_pct","swap_correct","queries"),("both_pct","both_correct","queries"),
                               ("stale_pct","stale","queries")]:
            row[name] = 100 * sum(r[num] for r in rows) / sum(r[den] for r in rows)
        result.append(row)
    save("recall.csv", result)
    native = []
    for path in sorted((RAW/"native-mqar").glob("*/cases/*.json")):
        case = json.loads(path.read_text())
        if case["status"] == "ok":
            native.extend(case["rows"])
    save("native-mqar.csv", native)


def main():
    from bpe_tables import build

    shakespeare()
    recall()
    build(RAW/"bpe", ROOT/"results/scaling", save, records)
    save("performance.csv", [json.loads(p.read_text()) for p in sorted((RAW/"performance").glob("*.json"))])


if __name__ == "__main__":
    main()
