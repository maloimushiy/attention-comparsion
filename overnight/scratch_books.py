"""Evaluate contiguous long passages in three pinned English novels."""

import argparse
import hashlib
import json
import math
import re
import statistics
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scratch_eval import CONTEXTS, RESULT, STRIDE, gpu, predict, write_csv
from scratch_lm import DATA, load_gpt

BOOKS = [
    (
        "Alice-s-Adventures-in-Wonderland_11",
        "7f18748e114b994d5d9454d5793581bc0b9cf9d7",
        "11-0.txt",
        "49a0b2726606e1290ac03a63978fa1dd1bd38a8d805704d98265f393533ea094",
    ),
    (
        "The-Wonderful-Wizard-of-Oz_55",
        "d19a4315b7c6f4471de8840a1a81609b34841dff",
        "55.txt",
        "18274f31ae11aea07ea9b4f707998636c6f75d784c60d7e8fea0b4d5c2d77af6",
    ),
    (
        "Peter-Pan_16",
        "ab78bfda01b61a6649d5591e934d933e4856b460",
        "16-0.txt",
        "b1e7ade0c061259293c7b07fe3f8ba445b4cf3353e6c657c8cdcd0223bbe0eb8",
    ),
]


def load_books(tok):
    books = []
    for repo, rev, filename, digest in BOOKS:
        path = DATA / repo / filename
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/GITenberg/{repo}/{rev}/{filename}"
            path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{repo}: unexpected book checksum")
        text = raw.decode("utf-8-sig").replace("\r", "")
        body = re.split(
            r"^\*\*\* START OF THIS PROJECT GUTENBERG EBOOK.*$", text, flags=re.M
        )[1]
        body = re.split(
            r"^\*\*\* END OF THIS PROJECT GUTENBERG EBOOK.*$", body, flags=re.M
        )[0]
        body = "\n\n".join(
            " ".join(part.split())
            for part in re.split(r"\n\s*\n", body)
            if part.strip()
        )
        books.append(np.asarray(tok.encode(body).ids, dtype=np.int64))
    return books


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    model = load_gpt(state, "cuda")
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    books = load_books(tok)
    rows, summary = [], []
    for b, book in enumerate(books):
        donor = books[(b + 1) % len(books)]
        # 32 equally spaced target groups in each book; groups of 128 targets never overlap.
        ends = np.linspace(10240, len(book) - 1, num=32, dtype=int)
        assert np.min(np.diff(ends)) >= STRIDE
        for label in [str(c) for c in CONTEXTS] + ["10240_replace"]:
            length = 10240 if label.endswith("replace") else int(label)
            for i, end in enumerate(ends):
                seq = book[end - length : end].copy()
                if label.endswith("replace"):
                    other = int(np.linspace(10240, len(donor) - 1, num=32)[i])
                    seq[:-1024] = donor[other - length : other - 1024]
                target = gpu(book[end - STRIDE + 1 : end + 1])[0]
                logits = predict(model, gpu(seq), STRIDE)[0]
                nll = F.cross_entropy(logits, target).item()
                rows.append(
                    dict(
                        book=BOOKS[b][0], context=label, end=int(end), window=i, nll=nll
                    )
                )
            selected = rows[-len(ends) :]
            score = statistics.mean(row["nll"] for row in selected)
            summary.append(
                dict(
                    book=BOOKS[b][0],
                    context=label,
                    nll=score,
                    ppl=math.exp(score),
                    scored_tokens=32 * STRIDE,
                )
            )
    folder = RESULT / args.checkpoint.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "book_windows.csv", rows)
    manifest = [
        dict(repo=repo, revision=rev, file=f, sha256=h, bpe_tokens=len(book))
        for (repo, rev, f, h), book in zip(BOOKS, books)
    ]
    (folder / "books.json").write_text(
        json.dumps(dict(sources=manifest, scores=summary), indent=2)
    )
    print("books done", folder)


if __name__ == "__main__":
    main()
