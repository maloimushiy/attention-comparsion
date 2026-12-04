"""Independently verify split files and audit the actual 6,400-step deterministic sample."""

import collections
import hashlib
import json

import numpy as np

from scratch_lm import TOKENS_PER_STEP
from scratch_scaling import Source, recipe
from scratch_scaling_eval import RESULT, ROOTS


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def covered(intervals):
    total = 0
    current_end = -1
    for start, stop in sorted(intervals):
        if stop > current_end:
            total += stop - max(start, current_end)
            current_end = stop
    return total


def main():
    report = {"steps": 6400, "data_seed": 19073, "files": {}, "sample": {}}
    train = {}
    for domain, root in ROOTS.items():
        manifest = json.loads((root / "manifest.json").read_text())
        for split, ref in manifest["splits"].items():
            data = Source(root, split, domain == "pg19")
            assert file_hash(root / (split + ".bin")) == ref["sha256"]
            offhash = file_hash(root / (split + ".offsets.npy"))
            if domain == "fineweb":
                assert offhash == ref["offsets_sha256"]
            else:
                gold = np.asarray([0] + [r["tokens"] for r in ref["books"]]).cumsum()
                assert np.array_equal(data.offsets, gold)
            assert np.all(data.ids[data.offsets[1:] - 1] == 0)
            report["files"][domain + "/" + split] = dict(
                tokens=len(data.ids),
                documents=len(data.offsets) - 1,
                ids_sha256=ref["sha256"],
                offsets_sha256=offhash,
            )
            if split == "train":
                train[domain] = data
    intervals = collections.defaultdict(list)
    by_length = collections.Counter()
    hashers = {k: hashlib.sha256() for k in train}
    touched = collections.defaultdict(set)
    for step in range(1, 6401):
        domain, length = recipe(step)
        n = TOKENS_PER_STEP // length
        source = train[domain]
        starts = source.starts(length, n, np.random.default_rng([19073, step]))
        by_length[domain, length] += 1
        for start in starts:
            start = int(start)
            end = start + length + 1
            first = int(np.searchsorted(source.offsets, start, side="right") - 1)
            final = int(np.searchsorted(source.offsets, end - 1, side="right") - 1)
            if domain == "pg19":
                assert first == final
            touched[domain].update(range(first, final + 1))
            intervals[domain].append((start + 1, end))
            h = hashers[domain]
            h.update(np.asarray((step, start, length), dtype="<i8").tobytes())
            h.update(source.ids[start:end].tobytes())
    for domain, spans in intervals.items():
        total = sum(b - a for a, b in spans)
        unique = covered(spans)
        report["sample"][domain] = dict(
            predicted_positions=total,
            distinct_corpus_positions=unique,
            revisited_positions=total - unique,
            documents_touched=len(touched[domain]),
            schedule_and_input_sha256=hashers[domain].hexdigest(),
            steps_by_context={
                str(k): v for (d, k), v in sorted(by_length.items()) if d == domain
            },
        )
    RESULT.mkdir(exist_ok=True, parents=True)
    (RESULT / "input_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["sample"]))


if __name__ == "__main__":
    main()
