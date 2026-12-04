"""Rebuild the matched native SFT splits from pinned public data and frozen query IDs."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

from sft_prepare import fingerprint, read_rows

SOURCES = {
    'apigen.parquet': (
        'https://huggingface.co/datasets/argilla/apigen-function-calling/resolve/170a8a7e0832101f2495a00c9ad9ba1821d3a9b0/data/train-00000-of-00001.parquet',
        'e7a318d5369c67372770e5c6fbb9a3908c001bc2913e4781aedecb3ac9a076a5'),
    'dolly.jsonl': (
        'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl',
        '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'),
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('runs/overnight/scaling-sft-data'))
    p.add_argument('--cached', type=Path)
    p.add_argument('--ids', type=Path, default=Path('results/overnight/scaling-sft/split-ids.json.gz'))
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCES.items():
        dest = args.root/name
        if not dest.exists():
            tmp = dest.with_suffix('.partial')
            if args.cached and (args.cached/name).exists():
                shutil.copyfile(args.cached/name, tmp)
            else:
                with urllib.request.urlopen(url, timeout=120) as response, tmp.open('wb') as f:
                    shutil.copyfileobj(response, f)
            if digest(tmp) != sha:
                raise ValueError(f'wrong checksum: {tmp}')
            os.replace(tmp,dest)
        if digest(dest) != sha:
            raise ValueError(f'wrong checksum: {dest}')
    ids = json.loads(gzip.decompress(args.ids.read_bytes()))
    wanted = {k for values in ids.values() for k in values}
    if len(wanted) != sum(map(len, ids.values())):
        raise ValueError('overlapping or duplicate split IDs')
    selected = {}
    for row in read_rows(args.root):
        key = fingerprint(row['query'])
        if key in wanted and key not in selected:
            selected[key] = {**row, 'id':key}
    if selected.keys() != wanted:
        raise ValueError(f'missing {len(wanted - selected.keys())} frozen queries')
    report = {}
    for split, keys in ids.items():
        output = args.root/f'{split}.jsonl'
        tmp = output.with_suffix('.partial')
        with tmp.open('w') as f:
            for key in keys:
                print(json.dumps(selected[key], ensure_ascii=False), file=f)
        os.replace(tmp, output)
        report[split] = dict(examples=len(keys),sha256=digest(output))
    report['split_ids_sha256'] = digest(args.ids)
    report['sources'] = SOURCES
    (args.root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
