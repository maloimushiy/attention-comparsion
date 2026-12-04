"""Measure teacher-forced loss of the tool name, argument object and wrapper."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

PARTS = ('wrapper', 'function_name', 'argument_object')


def part_ids(row, tokenizer):
    answer = row['answer']
    compact = lambda x: json.dumps(x, ensure_ascii=False, separators=(',', ':'))
    text = compact(answer)
    spans = {}
    cursor = 1  # opening brace
    for key, value in answer.items():
        start = cursor + len(compact(key)) + 1
        end = start + len(compact(value))
        spans[key] = (start,end)
        cursor = end + 1
    assert cursor == len(text)
    name_start, name_end = spans['name'][0] + 1, spans['name'][1] - 1
    arg_start, arg_end = spans['arguments']
    encoding = tokenizer.encode(text)
    roles = []
    for left, right in encoding.offsets:
        if left < name_end and right > name_start:
            roles.append(1)
        elif left < arg_end and right > arg_start:
            roles.append(2)
        else:
            roles.append(0)
    return roles + [0]  # terminal EOS is part of the output wrapper


def result(sums, counts):
    return {name:dict(tokens=count, mean_nll=total/count if count else None)
            for name,total,count in zip(PARTS,sums,counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--batch', type=int, default=3)
    args = parser.parse_args()
    from scratch_lm import load_gpt
    from scratch_sft import encode, evaluate_details

    root = Path('results/overnight/scaling-sft')
    tok = Tokenizer.from_file('results/overnight/scratch/tokenizer.json')
    test = [r for l in Path('runs/overnight/scaling-sft-data/test.jsonl').open()
            if (r:=json.loads(l))['source']=='tools']
    examples = [encode(r,tok) for r in test]
    roles = {r['id']:part_ids(r,tok) for r in test}
    for stage, path in [('base', Path(f'runs/overnight-scaling/{args.model}-s723/step-006400.pt')),
                        ('sft', Path(f'runs/overnight/scaling-sft/{args.model}/best.pt'))]:
        model = load_gpt(path,device=args.device)
        nll, stats = evaluate_details(model,examples,args.batch,roles)
        info = dict(device=args.device, test_nll=nll['tools'], pieces=stats)
        (root/f'{args.model}-{stage}-tool-parts.json').write_text(json.dumps(info,indent=2)+'\n')
        print(args.model,stage,info,flush=True)
        del model


if __name__ == '__main__':
    main()
