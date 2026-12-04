"""Fit an ordinary lexical router, with no neural checkpoint or external calls."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

DATA = Path("runs/overnight/sft/data")
OUT = Path("results/overnight/scratch-sft")


def schema_text(fn):
    content = json.dumps(fn["function"], ensure_ascii=False)
    return re.sub(r"[_\W]+", " ", content).lower()


def split(name):
    records = [json.loads(row) for row in (DATA/f"{name}.jsonl").read_text().splitlines()]
    return [r for r in records if r["source"] == "tools"]


def fit_schema_encoder(train):
    extractor = FeatureUnion([("words", TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)),
                              ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True))])
    training_schemas = sorted({schema_text(f) for r in train for f in r["tools"]})
    extractor.fit([r["query"] for r in train] + training_schemas)
    return extractor


def ranks(train, target):
    extractor = fit_schema_encoder(train)
    train_features = extractor.transform([r["query"] for r in train])
    by_name = {}
    for i, row in enumerate(train):
        by_name.setdefault(row["answer"]["name"], []).append(i)
    vecs = extractor.transform([r["query"] for r in target])
    similarities = (vecs @ train_features.T).toarray() * 0.5
    schemas = extractor.transform([schema_text(f) for row in target for f in row["tools"]])
    output = []
    offset = 0
    for i, row in enumerate(target):
        names = [f["function"]["name"] for f in row["tools"]]
        desc = (vecs[i] @ schemas[offset:offset+len(names)].T).toarray()[0]*0.5
        offset += len(names)
        neighbors = [float(similarities[i,by_name[name]].max()) if name in by_name else 0. for name in names]
        output.append(dict(id=row["id"], names=names, schema=desc.tolist(), neighbors=neighbors,
                           gold=row["answer"]["name"], seen=row["answer"]["name"] in by_name))
    return output


def choose(row, alpha):
    scores = (1-alpha)*np.array(row["schema"]) + alpha*np.array(row["neighbors"])
    return row["names"][int(scores.argmax())]


def main():
    train, val, test = map(split, ("train","val","test"))
    assert not ({r["id"] for r in train} & {r["id"] for r in val+test})
    development = ranks(train,val)
    grid = (0., .25, .5, .75, 1.)
    scores = {a:sum(choose(r,a)==r["gold"] for r in development) for a in grid}
    alpha = max(grid,key=scores.__getitem__)
    test_rows = ranks(train,test)
    for r in test_rows:
        r.update(pred=choose(r,alpha), schema_only=choose(r,0.))
    (OUT/"retrieval-router.jsonl").write_text("".join(json.dumps(r)+"\n" for r in test_rows))
    report = dict(train=len(train),val=len(val),validation_correct=scores,alpha=alpha)
    for label, rows in (("all",test_rows),("seen",[r for r in test_rows if r["seen"]]),
                        ("unseen",[r for r in test_rows if not r["seen"]])):
        report[label] = dict(n=len(rows), schema_only=sum(r["schema_only"]==r["gold"] for r in rows),
                             retrieved=sum(r["pred"]==r["gold"] for r in rows))
    (OUT/"retrieval-router.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
