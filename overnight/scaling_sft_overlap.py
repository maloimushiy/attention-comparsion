"""Replay actual common pretraining windows and screen held-out prompts for overlap."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scaling_overlap import patterns, scan
from scratch_scaling import Source, TOKENS_PER_STEP, recipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results/overnight/scaling-sft'))
    args = parser.parse_args()
    root = Path('runs/overnight/scaling-sft-data')
    split = [json.loads(l) for l in (root/'test.jsonl').open()]
    selected = set(json.loads((args.out/'ifeval-ids.json').read_text()))
    questions = [dict(task=r['source'], idx=r['id'], question=r['query']) for r in split]
    for line in Path('runs/overnight/bench/chat/ifeval.jsonl').open():
        r = json.loads(line)
        if r['key'] in selected:
            questions.append(dict(task='ifeval', idx=r['key'], question=r['prompt']))
    machine = patterns(questions)
    tok = Tokenizer.from_file('results/overnight/scratch/tokenizer.json')
    config = json.loads(Path('runs/overnight-scaling/full-base-s723/config.json').read_text())
    src = {s: Source(Path(config[s]),'train',s=='pg19') for s in ('fineweb','pg19')}
    found = {name:set() for name in ('fineweb','pg19','sft')}
    budgets = Counter()
    for step in range(1,6401):
        domain, length = recipe(step)
        ds = src[domain]
        starts = ds.starts(length, TOKENS_PER_STEP//length, np.random.default_rng([config['data_seed'],step]))
        for pos in starts:
            window = ds.ids[pos:pos+length+1]
            # Split at actual train EOS so that no match bridges two documents.
            for sub in np.split(window, np.flatnonzero(window==0)) if np.any(window==0) else (window,):
                if len(sub) >= 5:
                    found[domain].update(scan(machine, tok.decode(sub.tolist())))
        budgets[domain] += len(starts) * length
    for line in (root/'train.jsonl').open():
        r = json.loads(line)
        found['sft'].update(scan(machine, r['query']))
        found['sft'].update(scan(machine, r['answer'] if isinstance(r['answer'],str) else json.dumps(r['answer'])))
    report = dict(steps=6400, seed=config['data_seed'], tokens=budgets,
        query_counts=dict(Counter(r['task'] for r in questions)), flagged={k:sorted(v) for k,v in found.items()},
        method='Case-insensitive exact contiguous 13-word prompt span, complete prompt for 5–12 words. '
               'Compare to each actual 6,400-step train window with document-boundary splitting, plus SFT training questions and answers. '
               'Shared text may be a source passage or instruction template and does not establish label exposure.')
    (args.out/'overlap.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:dict(Counter(task for task,_ in v)) for k,v in found.items()}, flush=True)


if __name__ == '__main__':
    main()
