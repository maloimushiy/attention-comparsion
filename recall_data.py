"""Materialize the pinned course MQAR stream and verify split integrity."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from upstream.tasks.kv_retrieval import KVRetrievalTask

DATA = Path("data/mqar-v1")
LOADS = (8, 32, 128)
SPECS = [
    *((split, 512, k, n, seed + k) for split, n, seed in (
        ("train", 6400, 100073), ("val", 256, 713041), ("test", 512, 642017)) for k in LOADS),
    *(("long", 768, k, 512, 826311+k) for k in (32, 128, 192)),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate():
    DATA.parent.mkdir(exist_ok=True)
    if DATA.exists():
        manifest = json.loads((DATA / "manifest.json").read_text())
        for row in manifest["shards"]:
            assert sha(DATA / row["file"]) == row["sha256"]
        return
    with tempfile.TemporaryDirectory(dir=DATA.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        seen, shards = set(), []
        for split, length, keys, count, seed in SPECS:
            task = KVRetrievalTask(1024, length, keys, seed=seed)
            task.generate_val(0)
            x = np.empty((count, length), dtype=np.uint16)
            pos = np.empty((count, keys), dtype=np.uint16)
            y = np.empty_like(pos)
            for i in range(count):
                item = task.sample_train(1)[0]
                x[i] = item.prompt
                pos[i] = np.flatnonzero(item.labels >= 0)
                y[i] = item.labels[pos[i]]
                digest = hashlib.sha256(x[i].tobytes()).digest()
                if digest in seen:
                    raise ValueError("Repeated sequence")
                seen.add(digest)
                lookup = dict(zip(x[i, :2*keys:2], x[i, 1:2*keys:2]))
                if list(y[i]) != [lookup[key] for key in x[i, pos[i]]]:
                    raise ValueError("Invalid retrieval labels")
            path = stage / f"{split}-{length}-{keys}.npz"
            np.savez_compressed(path, tokens=x, positions=pos, targets=y)
            shards.append(dict(file=path.name, split=split, length=length, keys=keys, examples=count,
                               seed=seed, sha256=sha(path)))
        manifest = dict(version="mqar-v1", vocab=1024, generator_commit="30922c4100992a245a23103a790ad737ea8ede4c",
                        numpy=np.__version__, distinct_sequences=len(seen), shards=shards)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        os.rename(stage, DATA)


if __name__ == "__main__":
    generate()
