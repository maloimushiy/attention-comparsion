"""Prepare the first TinyStories train shard and official validation shard."""

import hashlib
import json
import subprocess
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA = Path("runs/overnight-scratch/data")
REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FILES = [
    "train-00000-of-00004-2d5a1467fff1081b.parquet",
    "validation-00000-of-00001-869c898b519ad725.parquet",
]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def batches(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        yield batch.column(0).to_pylist()


def key(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).digest()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = DATA / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/data/{name}"
            subprocess.run(
                ["curl", "-fLsS", "--retry", "3", url, "-o", str(tmp)], check=True
            )
            tmp.replace(path)
    reference = Path("results/overnight/scratch")
    expected = (
        json.loads((reference / "manifest.json").read_text())
        if (reference / "manifest.json").exists()
        else {}
    )
    source_hashes = {name: checksum(DATA / name) for name in FILES}
    if expected and source_hashes != expected["files"]:
        raise ValueError("Pinned TinyStories Parquet checksum mismatch.")
    train, heldout = [DATA / name for name in FILES]
    seen = set()
    val, test = [], []
    for batch in batches(heldout):
        for text in batch:
            digest = key(text)
            if digest not in seen:
                (val if digest[0] % 2 == 0 else test).append(text)
                seen.add(digest)

    def training_batches():
        taken = set(seen)
        for batch in batches(train):
            unique = []
            for doc in batch:
                digest = key(doc)
                if digest not in taken:
                    unique.append(doc)
                    taken.add(digest)
            yield unique

    def tokenizer_sample():
        for i, batch in enumerate(training_batches()):
            if i == 16:
                break
            yield batch

    if (reference / "tokenizer.json").exists():
        shutil.copyfile(reference / "tokenizer.json", DATA / "tokenizer.json")
        tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    else:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(
            tokenizer_sample(),
            trainers.BpeTrainer(
                vocab_size=4096,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=["<|endoftext|>"],
                show_progress=False,
            ),
        )
        tokenizer.save(str(DATA / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|endoftext|>")
    manifest = dict(
        revision=REV,
        files=source_hashes,
        splits={},
        vocab=tokenizer.get_vocab_size(),
        tokenizer_sha256=checksum(DATA / "tokenizer.json"),
    )
    for name, stream in [
        ("train", training_batches()),
        ("val", [val]),
        ("test", [test]),
    ]:
        path = DATA / f"{name}.bin"
        docs = count = 0
        with path.open("wb") as file:
            for batch in stream:
                encodings = tokenizer.encode_batch(batch)
                ids = [idx for enc in encodings for idx in (*enc.ids, eos)]
                np.asarray(ids, dtype="<u2").tofile(file)
                docs += len(batch)
                count += len(ids)
        manifest["splits"][name] = dict(
            documents=docs, tokens=count, sha256=checksum(path)
        )
        (DATA / f"{name}.count").write_text(str(count))
    (DATA / "test_examples.json").write_text(json.dumps(test[:200], ensure_ascii=False))
    if expected and manifest != expected:
        raise ValueError("Rebuilt data differs from the published training corpus.")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
