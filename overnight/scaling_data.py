"""Build the common FineWeb-Edu corpus with held-out website hosts."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FILE_SHA = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
SOURCE = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{REVISION}/sample/10BT/000_00000.parquet"
LIMIT = {"train":180_000_000, "val":2_500_000, "test":2_500_000}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def host_split(host):
    number = int.from_bytes(hashlib.blake2b(host.encode(), digest_size=8).digest(),"big") % 1000
    return "test" if number < 25 else "val" if number < 50 else "train"


def build(args):
    directory = args.directory
    source = directory/"raw/000.parquet"
    if sha(source) != FILE_SHA:
        raise ValueError(f"Incorrect source checksum. Expected {SOURCE}.")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.token_to_id("<|endoftext|>")
    assert eos == 0 and tokenizer.get_vocab_size() <= 65536
    parquet = pq.ParquetFile(source)
    row_groups = list(range(parquet.num_row_groups))
    random.Random(19073).shuffle(row_groups)
    seen, offsets, hosts = set(), {k:[0] for k in LIMIT}, {k:set() for k in LIMIT}
    reasons = Counter()
    with tempfile.TemporaryDirectory(dir=directory, prefix="build-") as name:
        tmp = Path(name)
        streams = {k:(tmp/f"{k}.bin").open("wb") for k in LIMIT}
        try:
            for batch in parquet.iter_batches(batch_size=512,row_groups=row_groups,columns=["text","url"]):
                items, texts = [], []
                for row in batch.to_pylist():
                    try:
                        host = (urlsplit(row["url"]).hostname or "").lower().rstrip(".").removeprefix("www.")
                    except ValueError:
                        host = ""
                    text = row["text"]
                    if not host or not isinstance(text,str) or not 80 <= len(text) <= 500_000:
                        reasons["invalid_or_length"] += 1
                        continue
                    if "gutenberg" in host or "project gutenberg" in (text[:4096]+text[-4096:]).lower():
                        reasons["gutenberg_marker"] += 1
                        continue
                    split = host_split(host)
                    if offsets[split][-1] >= LIMIT[split]:
                        continue
                    fingerprint = hashlib.sha256(" ".join(text.lower().split()).encode()).digest()
                    if fingerprint in seen:
                        reasons["duplicate_text"] += 1
                        continue
                    seen.add(fingerprint)
                    texts.append(text)
                    items.append((split,host))
                for (split, host), encoding in zip(items, tokenizer.encode_batch(texts,add_special_tokens=False)):
                    if offsets[split][-1] >= LIMIT[split]:
                        continue
                    ids = np.asarray(encoding.ids + [eos],dtype="<u2")
                    streams[split].write(ids.tobytes())
                    offsets[split].append(offsets[split][-1]+len(ids))
                    hosts[split].add(host)
                if all(offsets[k][-1] >= n for k,n in LIMIT.items()):
                    break
        finally:
            for stream in streams.values():
                stream.close()
        if any(offsets[k][-1] < n for k,n in LIMIT.items()):
            raise ValueError(f"Only got {[(k,v[-1]) for k,v in offsets.items()]}")
        assert not (hosts["train"] & hosts["test"] or hosts["train"] & hosts["val"] or hosts["val"] & hosts["test"])
        splits = {}
        for split, ends in offsets.items():
            np.save(tmp/f"{split}.offsets.npy", np.array(ends,dtype="<i8"))
            assert (tmp/f"{split}.bin").stat().st_size == 2*ends[-1]
            sizes = np.diff(ends)
            splits[split] = dict(tokens=ends[-1], documents=len(ends)-1, website_hosts=len(hosts[split]),
                                 length_p50_p90_p99=np.percentile(sizes,[50,90,99]).round().astype(int).tolist(),
                                 long_documents=int((sizes>=10241).sum()), sha256=sha(tmp/f"{split}.bin"),
                                 offsets_sha256=sha(tmp/f"{split}.offsets.npy"))
        manifest = dict(url=SOURCE, source_sha256=FILE_SHA, tokenizer_sha256=sha(args.tokenizer),
                        eos=eos,row_group_order_seed=19073, host_assignment="BLAKE2b-64(host) mod 1000, test <25, val <50",
                        exact_dedup="lowercase and collapse Unicode whitespace", excluded=dict(reasons), splits=splits)
        (tmp/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        for split in LIMIT:
            for suffix in (".bin",".offsets.npy"):
                os.replace(tmp/(split+suffix),directory/(split+suffix))
        os.replace(tmp/"manifest.json",directory/"manifest.json")
        print(json.dumps(splits), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,default=Path("runs/scaling-data/fineweb"))
    p.add_argument("--tokenizer",type=Path,default=Path("results/overnight/scratch/tokenizer.json"))
    build(p.parse_args())
