"""Reproduce the book-bounded PG-19 corpus used by the scaling experiment."""

import argparse
import base64
import csv
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("runs/overnight-scratch/pg19")
OUT = Path("results/overnight/scratch")
BUCKET = "deepmind-gutenberg"
TOKENIZER = OUT / "tokenizer.json"


def request(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as stream:
                return stream.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def list_books(split, n):
    # Sort eligible books by a deterministic hash rather than numeric Gutenberg ID.
    prefix = "validation" if split == "val" else split
    q = dict(
        prefix=prefix + "/",
        maxResults=1000,
        fields="nextPageToken,items(name,generation,md5Hash,size)",
    )
    rows = []
    while True:
        page = json.loads(
            request(
                f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?"
                + urllib.parse.urlencode(q)
            )
        )
        rows.extend(
            item
            for item in page["items"]
            if 80_000 <= int(item["size"]) <= 1_200_000
            and Path(item["name"]).stem not in {"11", "16", "55"}
        )
        if "nextPageToken" not in page:
            break
        q["pageToken"] = page["nextPageToken"]
    return sorted(
        rows,
        key=lambda x: hashlib.sha256(
            ("efficient-attention-pg19-v1:" + x["name"]).encode()
        ).digest(),
    )[:n]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    pin = OUT / "pg19_sources.json"
    if pin.exists():
        selections = json.loads(pin.read_text())
    else:
        selections = {
            split: list_books(split, n)
            for split, n in [("train", 512), ("val", 16), ("test", 16)]
        }
        pin.write_text(json.dumps(selections, indent=2))
    t = Tokenizer.from_file(str(TOKENIZER))
    report = dict(
        source="https://github.com/google-deepmind/pg19",
        bucket=BUCKET,
        tokenizer_sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        splits={},
    )
    for split, rows in selections.items():

        def fetch(row):
            url = f"https://storage.googleapis.com/{BUCKET}/{row['name']}?generation={row['generation']}"
            raw = request(url)
            if base64.b64encode(hashlib.md5(raw).digest()).decode() != row["md5Hash"]:
                raise ValueError(f"GCS MD5 mismatch: {row['name']}")
            text = raw.decode("utf-8-sig")
            ids = np.asarray(t.encode(text).ids + [0], dtype="<u2")
            return ids, {
                **row,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "tokens": len(ids),
            }

        doc_offsets = [0]
        books = []
        digest = hashlib.sha256()
        tmp = ROOT / (split + ".part")
        with (
            tmp.open("wb") as stream,
            concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool,
        ):
            for ids, metadata in pool.map(fetch, rows):
                ids.tofile(stream)
                digest.update(ids.tobytes())
                books.append(metadata)
                doc_offsets.append(doc_offsets[-1] + len(ids))
        os.replace(tmp, ROOT / (split + ".bin"))
        np.save(ROOT / (split + ".offsets.npy"), np.asarray(doc_offsets, dtype="<i8"))
        report["splits"][split] = dict(
            documents=len(books),
            tokens=doc_offsets[-1],
            sha256=digest.hexdigest(),
            books=books,
            offsets="int64 cumulative ends incl. 0",
        )
        print(split, len(books), doc_offsets[-1], flush=True)
    tmp = ROOT / "manifest.tmp"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(ROOT / "manifest.json")


def catalog():
    """Join the published corpus order and document boundaries to official book titles."""
    revision = "b0e1f2925359688af19f8784c23c3deeda52d3ea"
    url = f"https://raw.githubusercontent.com/google-deepmind/pg19/{revision}/metadata.csv"
    path = ROOT / "book_metadata.csv"
    if not path.exists():
        path.write_bytes(request(url))
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "fbb2fdb48522927b2e16aa52950f2afeb83c6fa8fed45f0c3dd834e9bc9b43b9"
    ):
        raise ValueError("unexpected official PG-19 metadata checksum")
    with path.open() as stream:
        metadata = {
            k: (title, year, link) for k, title, year, link in csv.reader(stream)
        }
    corpus = json.loads((ROOT / "manifest.json").read_text())
    with (OUT / "pg19_books.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "book_index",
                "gutenberg_id",
                "title",
                "publication_year",
                "bpe_tokens",
                "gutenberg_url",
            ]
        )
        for split, records in corpus["splits"].items():
            for i, book in enumerate(records["books"]):
                book_id = Path(book["name"]).stem
                title, year, link = metadata[book_id]
                writer.writerow([split, i, book_id, title, year, book["tokens"], link])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()
    if args.catalog_only:
        catalog()
    else:
        main()
