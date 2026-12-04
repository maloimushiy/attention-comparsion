"""Build assistant-only Qwen chat examples, disjoint by normalized user query."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import jsonschema
import pyarrow.parquet as pq

DOMAINS = re.compile(r"weather|temperature|recipe|cuisine|cook|ingredient|book|library|movie|film|music|sport|football|soccer|basketball|cricket|tennis|travel|flight|airport|train_|railway|bus_|hotel|tourism|tourist|geograph|geocod|location|latitude|longitude|distance|convert|conversion|calendar|date_|time_|duration|language|dictionary|translat|math|calculate|numer|planet|astronom|star_|animal|flower|botan|museum|artist|artwork|coffee|restaurant|food|fruit|currency|geometry|geometr|area_|volume|polygon|square|circumference|perimeter|color|paint|poem|literat|word_|sentence")
EXCLUDE = re.compile(r"malware|exploit|firearm|ammunition|shooting|hacking|phishing|dos attack|vulnerability|bomb|weapon|bioweapon|pathogen|poison|execute_command|shell_command|execute_code|sql_query|social.security|credit.card", re.I)


def fingerprint(query):
    norm = ' '.join(query.casefold().split())
    return hashlib.sha256(norm.encode()).hexdigest()


def read_rows(data):
    tools = {}
    calls = []
    for row in pq.read_table(data / 'apigen.parquet').to_pylist():
        if row['origin'] != 'distilabel':
            continue
        try:
            answers = json.loads(row['answers'])
            options = json.loads(row['tools'])
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(answers, list) or not isinstance(options, list) or len(answers) != 1 or not isinstance(answers[0], dict):
            continue
        answer = answers[0]
        if not DOMAINS.search(str(answer.get('name', '')).lower()):
            continue
        if EXCLUDE.search(row['query'] + str(answer)):
            continue
        for tool in options:
            f = tool.get('function', {}) if isinstance(tool, dict) else {}
            if f.get('name') != answer['name'] or EXCLUDE.search(str(f)):
                continue
            try:
                jsonschema.validate(answer['arguments'], f['parameters'])
            except (KeyError, jsonschema.ValidationError, jsonschema.SchemaError):
                continue
            key = json.dumps(tool, sort_keys=True, ensure_ascii=False)
            tools[key] = tool
            calls.append((row['query'], answer, key))
            break
    pool = sorted(tools)
    for query, answer, key in calls:
        rng = random.Random(fingerprint(query))
        distractors = []
        for candidate in rng.sample(pool, min(32, len(pool))):
            name = tools[candidate]['function']['name']
            if name != answer['name'] and name not in {d['function']['name'] for d in distractors}:
                distractors.append(tools[candidate])
            if len(distractors) == 2:
                break
        assert len(distractors) == 2
        options = [tools[key]] + distractors
        rng.shuffle(options)
        yield {'source': 'tools', 'query': query, 'answer': answer, 'tools': options}
    for line in (data / 'dolly.jsonl').open():
        row = json.loads(line)
        if row['category'] not in {'closed_qa', 'open_qa', 'summarization', 'classification', 'information_extraction'}:
            continue
        query = row['instruction'].strip()
        if row['context'].strip():
            query += '\n\n' + row['context'].strip()
        if EXCLUDE.search(query + ' ' + row['response']):
            continue
        yield {'source': 'dolly', 'query': query, 'answer': row['response'].strip(), 'category': row['category']}


def encode(tok, ex):
    msgs = [{'role': 'user', 'content': ex['query']}]
    args = {'tools': ex.get('tools')}
    prefix = tok.apply_chat_template(msgs, add_generation_prompt=True, **args)
    if ex['source'] == 'tools':
        reply = {'role': 'assistant', 'tool_calls': [{'type': 'function', 'function': ex['answer']}]}
    else:
        reply = {'role': 'assistant', 'content': ex['answer']}
    ids = tok.apply_chat_template(msgs + [reply], **args)
    if ids[:len(prefix)] != prefix:
        raise ValueError('Assistant token boundary does not match generation template')
    end = ids.index(tok.eos_token_id, len(prefix)) + 1
    return {'ids': ids[:end], 'prefix': len(prefix), **ex}


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('runs/overnight/sft'))
    parser.add_argument('--train-per-source', type=int, default=4096)
    args = parser.parse_args()
    data = args.root / 'data'
    tok = AutoTokenizer.from_pretrained(args.root / 'base')
    sizes = {'train': args.train_per_source, 'val': 96, 'test': 192}
    chosen = {split: [] for split in sizes}
    counts = Counter()
    seen = set()
    for ex in read_rows(data):
        key = fingerprint(ex['query'])
        if key in seen:
            continue
        seen.add(key)
        bucket = int(key[:8], 16) % 100
        split = 'test' if bucket < 10 else 'val' if bucket < 17 else 'train'
        row = encode(tok, ex)
        if len(row['ids']) > 768 or len(row['ids']) - row['prefix'] < 2:
            continue
        row.update(id=key)
        chosen[split].append(row)
        counts[split, row['source']] += 1
    selected = {}
    for split, rows in chosen.items():
        limit = min(sizes[split], counts[split, 'dolly'], counts[split, 'tools'])
        selected[split] = []
        for src in ('dolly', 'tools'):
            subset = [r for r in rows if r['source'] == src]
            subset.sort(key=lambda r: r['id'][8:])
            selected[split].extend(subset[:limit])
        random.Random(3891).shuffle(selected[split])
        with (data / f'{split}.jsonl').open('w') as f:
            for row in selected[split]:
                print(json.dumps(row, ensure_ascii=False), file=f)
    manifest = {}
    for split, rows in selected.items():
        manifest[split] = {}
        for src in ('dolly', 'tools'):
            items = [r for r in rows if r['source'] == src]
            manifest[split][src] = {
                'examples': len(items), 'eligible': counts[split, src],
                'input_plus_target_tokens': sum(len(r['ids']) for r in items),
                'target_tokens': sum(len(r['ids']) - r['prefix'] for r in items),
                'schema_names_or_categories': dict(Counter(
                    r['category'] if src == 'dolly' else r['answer']['name'] for r in items)),
            }
        manifest[split]['file_sha256'] = hashlib.sha256((data / f'{split}.jsonl').read_bytes()).hexdigest()
    (data / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print({s: {k: v['examples'] for k, v in info.items() if isinstance(v, dict)} for s, info in manifest.items()})


if __name__ == '__main__':
    main()
