"""Summarize matched instruction metrics and pair bootstrap changes by query ID."""
import argparse
import csv
import json
import random
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def predictions(path):
    return {row['id']: row for line in path.open() if (row := json.loads(line))}


def bootstrap(values):
    rng = random.Random(427)
    count = len(values)
    draws = sorted(sum(rng.choices(values, k=count)) / count for _ in range(2000))
    return {'delta':sum(values) / count, 'lo':draws[49], 'hi':draws[1949]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results/overnight/scaling-sft'))
    parser.add_argument('--partial', action='store_true', help='publish completed base/SFT pairs only')
    parser.add_argument('--data', type=Path, default=Path('runs/overnight/scaling-sft-data'))
    args = parser.parse_args()
    out = args.out
    names = {r['answer']['name'] for line in (args.data/'train.jsonl').open()
             if (r := json.loads(line))['source'] == 'tools'}
    test = predictions(args.data/'test.jsonl')
    router = load(out/'lexical-router.json')
    routed_names = router['predictions']
    overlap = load(out/'overlap.json')
    flagged = {tuple(key) for ids in overlap['flagged'].values() for key in ids}
    rows = []
    slices = []
    pieces = []
    call_counts = []
    dsa_audits = []
    routing = []
    summary = {}
    sft_predictions = {}
    for size in ('base','300m'):
        for mode in ('full','hybrid','dsa'):
            name = f'{mode}-{size}'
            if args.partial and not all((out/f'{name}-{s}-test.json').exists() for s in ('base','sft')):
                continue
            train = load(out/f'{name}-train.json')
            best = min(train['history'], key=lambda x: sum(x['val'].values()))
            stages = {}
            for stage in ('base','sft'):
                stats = load(out/f'{name}-{stage}-test.json')
                if stats['base_sha256'] != train['base_sha256']:
                    raise ValueError(f'pretraining checkpoint mismatch: {name}-{stage}')
                recipe = stats.get('score_recipe')
                expected_sha = train['base_sha256'] if stage == 'base' else train['output_sha256']
                if recipe and (recipe['model_sha256'] != expected_sha or recipe['test_sha256'] != train['data_sha256']['test']):
                    raise ValueError(f'weights or test split mismatch: {name}-{stage}')
                pred = predictions(out/f'{name}-{stage}-generation.jsonl')
                forced = predictions(out/f'{name}-{stage}-oracle-arguments.jsonl')
                assert set(pred) == set(test)
                assert set(forced) == {key for key, r in test.items() if r['source']=='tools'}
                if set(routed_names) != set(forced):
                    raise ValueError(f'router and generator ID mismatch: {name}-{stage}')
                for key, r in forced.items():
                    prefix = '{"name":' + json.dumps(routed_names[key], ensure_ascii=False) + ',"arguments":'
                    if not r['completion'].startswith(prefix):
                        raise ValueError(f'lexical prediction needs a new generation for {key}')
                deltas = [forced[k]['exact'] - pred[k]['exact'] for k in sorted(forced)]
                routing.append(dict(model=name, stage=stage, calls=len(deltas),
                                    plain=sum(pred[k]['exact'] for k in forced),
                                    routed=sum(r['exact'] for r in forced.values()),
                                    improved=sum(d > 0 for d in deltas), regressed=sum(d < 0 for d in deltas),
                                    **bootstrap(deltas)))
                stages[stage] = pred
                groups = {}
                for key, r in pred.items():
                    gold = test[key]
                    if gold['source'] == 'dolly':
                        label = gold['category']
                        metrics = ('word_f1','truncated')
                    else:
                        args_obj = gold['answer']['arguments']
                        nested = any(isinstance(v,(list,dict)) for v in args_obj.values())
                        label = ('nested' if nested else 'scalar') + ('_multi' if len(args_obj)>1 else '_single_or_empty')
                        metrics = ('name','arguments','schema','exact','truncated')
                    for metric in metrics:
                        groups.setdefault((gold['source'],label,metric),[]).append(r[metric])
                for (src,label,metric), values in sorted(groups.items()):
                    slices.append(dict(model=name, stage=stage, source=src, group=label, metric=metric,
                                       examples=len(values), mean=sum(values)/len(values)))
                m = stats['metrics']
                if mode == 'dsa':
                    audit = stats['cache_heldout_check']
                    dsa_audits.append(dict(model=name, stage=stage, **audit))
                tool_preds = [r for r in pred.values() if r['source'] == 'tools']
                buckets = dict(malformed=0, unoffered=0, wrong_offered=0, bad_schema=0,
                               wrong_values=0, exact=0)
                for r in tool_preds:
                    if not r['valid']:
                        bucket = 'malformed'
                    elif not r['offered']:
                        bucket = 'unoffered'
                    elif not r['name']:
                        bucket = 'wrong_offered'
                    elif not r['schema']:
                        bucket = 'bad_schema'
                    elif not r['exact']:
                        bucket = 'wrong_values'
                    else:
                        bucket = 'exact'
                    buckets[bucket] += 1
                call_counts.append(dict(model=name, stage=stage, **buckets))
                parts_file = out/f'{name}-{stage}-tool-parts.json'
                if parts_file.exists():
                    p = load(parts_file)
                    counts = p['pieces']
                    tokens = sum(x['tokens'] for x in counts.values())
                    combined = sum(x['tokens']*x['mean_nll'] for x in counts.values())/tokens
                    if abs(combined-p['test_nll']) > 1e-4:
                        raise ValueError(f'partition does not cover target loss: {parts_file}')
                    pieces.append(dict(model=name, stage=stage, device=p['device'], tokens=tokens,
                                       target_nll=p['test_nll'], primary_gpu_nll=stats['nll']['tools'],
                                       **{k:v['mean_nll'] for k,v in counts.items()},
                                       **{k+'_n':v['tokens'] for k,v in counts.items()}))
                row = dict(model=name, stage=stage, parameters=train['params'], base_step=train['base_step'],
                           updated_parameters=train.get('updated_parameters',train['params']), frozen_indexer=train.get('frozen_pretrained_indexer',0),
                           epoch=0 if stage == 'base' else best['epoch'],
                           dolly_nll=stats['nll']['dolly'], tools_nll=stats['nll']['tools'],
                           word_f1=m['dolly']['word_f1'], dolly_truncated=m['dolly']['truncated'],
                           tool_truncated=m['tools']['truncated'], valid_json=m['tools']['valid'],
                           offered=m['tools']['offered'], schema=m['tools']['schema'], correct_name=m['tools']['name'],
                           arguments=m['tools']['arguments'], exact=m['tools']['exact'],
                           oracle_arguments=stats['oracle_arguments']['arguments'],
                           oracle_schema=stats['oracle_arguments']['schema'])
                ifeval = stats['ifeval']
                row.update(ifeval_prompt=ifeval['strict_prompt_correct']/ifeval['prompts'],
                           ifeval_constraint=ifeval['strict_instruction_correct']/ifeval['constraints'],
                           ifeval_truncated=ifeval['truncated']/ifeval['prompts'])
                for src, measure in [('dolly','word_f1'), ('tools','exact')]:
                    clean = [r for k,r in pred.items() if r['source']==src and (src,k) not in flagged]
                    row[f'no_overlap_{src}_n'] = len(clean)
                    row[f'no_overlap_{measure}'] = sum(r[measure] for r in clean)/len(clean)
                for seen in [True,False]:
                    keys = [k for k in sorted(forced) if (test[k]['answer']['name'] in names) == seen]
                    label = 'seen' if seen else 'unseen'
                    row[f'{label}_tools_count'] = len(keys)
                    for metric in ('name','arguments','exact'):
                        row[f'{label}_{metric}'] = sum(pred[k][metric] for k in keys) / len(keys) if keys else None
                rows.append(row)
            sft_predictions[name] = stages['sft']
            paired = {}
            for src, metrics in [('dolly', ['word_f1']), ('tools', ['name','arguments','exact'])]:
                for metric in metrics:
                    diff = [stages['sft'][k][metric]-stages['base'][k][metric] for k in sorted(test) if test[k]['source']==src]
                    paired[metric] = bootstrap(diff)
            qa_base = predictions(out/f'{name}-base-ifeval.jsonl')
            qa_sft = predictions(out/f'{name}-sft-ifeval.jsonl')
            assert set(qa_base) == set(qa_sft)
            paired['ifeval_prompt'] = bootstrap([qa_sft[k]['prompt_strict']-qa_base[k]['prompt_strict'] for k in sorted(qa_base)])
            summary[name] = dict(paired=paired, selected_epoch=best['epoch'], base_sha256=train['base_sha256'],
                                 output_sha256=train['output_sha256'], selected_val_nll=best['val'])
    if not rows:
        raise ValueError('no completed base/SFT pairs')
    (out/'paired.json').write_text(json.dumps(summary, indent=2)+'\n')
    contrasts = [(f'{mode}-base',f'{mode}-300m') for mode in ('full','hybrid','dsa')]
    for size in ('base','300m'):
        contrasts.extend((f'{a}-{size}',f'{b}-{size}') for a,b in
                         [('full','hybrid'),('full','dsa'),('hybrid','dsa')])
    comparisons = []
    for left,right in contrasts:
        if left not in sft_predictions or right not in sft_predictions:
            continue
        a,b = sft_predictions[left],sft_predictions[right]
        for src, metric in [('tools','name'),('tools','arguments'),('tools','exact'),('dolly','word_f1')]:
            diff = [b[k][metric]-a[k][metric] for k in sorted(test) if test[k]['source']==src]
            comparisons.append(dict(left=left,right=right,source=src,metric=metric,examples=len(diff),
                                    improved=sum(x>0 for x in diff),regressed=sum(x<0 for x in diff),
                                    **bootstrap(diff)))
    if comparisons:
        with (out/'sft-comparisons.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=comparisons[0])
            writer.writeheader()
            writer.writerows(comparisons)
    with (out/'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (out/'slices.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=slices[0])
        writer.writeheader()
        writer.writerows(slices)
    lines = ['# Instruction tuning of the six in-house models', '',
             f'Base and SFT evaluation is complete for {len(summary)} of 6 models.', '',
             'Each decoder saw 65,536,000 pretraining tokens from the same FineWeb-Edu and PG-19 stream. The DSA variants branch from matching dense weights and Adam state at 32,768,000 tokens, warm the indexer for 64 steps, then train with sparse routing. SFT used 3,892 unique queries split evenly between the English-language Dolly corpus and the Argilla Distilabel portion of APIGen, 192 validation queries and 384 sealed test queries. '
             'With the 4,096-token BPE, one SFT epoch has 2,045,304 input-plus-target tokens and 301,838 assistant targets. The longest SFT training sequence is 1,481 BPE tokens. The separate long-context tests extend to 10,240 tokens. Full and hybrid update all weights. DSA holds its pretrained hard indexer fixed during SFT and updates the decoder weights. '
             'The selected epoch minimizes mean source validation NLL. Each test source contains 192 queries.', '',
             '| Model | Stage / epoch | Dolly NLL ↓ | Dolly F1 ↑ | Tool NLL ↓ | Valid schema | Correct name | Exact arguments | Exact full call | Arguments with gold name |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        stage = 'pretrain' if r['stage']=='base' else f"SFT / {r['epoch']}"
        lines.append(f"| {r['model']} | {stage} | {r['dolly_nll']:.3f} | {r['word_f1']:.3f} | {r['tools_nll']:.3f} | {r['schema']:.1%} | {r['correct_name']:.1%} | {r['arguments']:.1%} | {r['exact']:.1%} | {r['oracle_arguments']:.1%} |")
    lines += ['', '## First point of failure in each generated call', '',
              'Each row contains 192 held-out calls. Read each failure from left to right. An unoffered name can be a misspelling or an invented function. The wrong-values column contains schema-valid calls to the correct function with one or more argument differences.', '',
              '| Model after SFT | Malformed call | Unoffered name | Wrong offered name | Correct name, invalid schema | Correct name and schema, wrong values | Exact |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in call_counts:
        if r['stage'] == 'sft':
            lines.append(f"| {r['model']} | {r['malformed']} | {r['unoffered']} | {r['wrong_offered']} | {r['bad_schema']} | {r['wrong_values']} | {r['exact']} |")
    with (out/'routed-calls.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=routing[0])
        writer.writeheader()
        writer.writerows(routing)
    lines += ['', '## Selecting the function by lexical retrieval', '',
              f"The training split supplies the TF–IDF vocabulary. Validation selects the mixture of lexical query-to-schema and nearest-training-query similarity. The selected nearest-query weight is {router['selected_weight']:g} ({max(router['validation_correct'].values())}/{router['val']} validation names correct). The router selected the correct schema for {router['test_correct']}/{router['test']} test queries. Accordingly, every predicted-name JSON prefix exactly matches a previously generated argument-completion prefix on this split. We verified these prefixes by query ID and rescored complete calls. The reference argument values are never supplied to generation.", '',
              '| Model after SFT | End-to-end exact / 192 | Routed exact / 192 | Improved | Regressed | Matched difference, 95% query-bootstrap interval |',
              '|---|---:|---:|---:|---:|---:|']
    for r in routing:
        if r['stage'] == 'sft':
            lines.append(f"| {r['model']} | {r['plain']} | {r['routed']} | {r['improved']} | {r['regressed']} | {100*r['delta']:+.1f} pp [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}] |")
    catalog = router['catalog']
    lines += ['', f"The following CPU stress test expands each three-function menu with reproducibly sampled, nested distractors from {catalog['training_catalog_names']} training-catalog function names. The original three function descriptions stay fixed. For an added name with multiple training descriptions we use its highest similarity. The final row offers the entire training catalog plus the supplied test functions. These metrics measure lexical name ranking alone.", '',
              '| Candidate names | Top 1 / 192 | Top 3 / 192 | Mean reciprocal rank |',
              '|---:|---:|---:|---:|']
    for s, r in catalog['by_size'].items():
        size = s if s != 'all' else f"{r['min_names']}–{r['max_names']}"
        lines.append(f"| {size} | {r['top1']} | {r['top3']} | {r['mrr']:.3f} |")
    if pieces:
        with (out/'tool-target-loss.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=pieces[0])
            writer.writeheader()
            writer.writerows(pieces)
        lines += ['', '## Where the teacher-forced tool loss comes from', '',
                  '| Model | Stage | JSON wrapper NLL | Function-name NLL | Argument-object NLL | Device |',
                  '|---|---|---:|---:|---:|---|']
        for part in pieces:
            lines += [f"| {part['model']} | {part['stage']} | {part['wrapper']:.3f} | {part['function_name']:.3f} | {part['argument_object']:.3f} | {part['device']} |"]
        lines += ['', 'Subwords overlapping the name string go to the function-name column. Subwords overlapping the serialized argument object go to the argument column, including keys and punctuation inside that object. The remaining wrapper and EOS form the third group. The CSV records all token counts and the primary GPU NLL for comparison to retrospective CPU measurements.']
    if dsa_audits:
        lines += ['', '## DSA greedy decoding with and without a KV cache', '',
                  'The primary DSA tables use a full forward pass at each generated token. On 8 fixed Dolly and 8 fixed tool prompts, the same checkpoint also generated under cached and full-forward BF16 decoding with identical 8-example batches and a 192-token cap. Small numerical differences can change later greedy tokens.', '',
                  '| Model | Stage | Identical completions / 16 | Dolly F1 full / cached | Exact calls full / cached, out of 8 |',
                  '|---|---|---:|---:|---:|']
        for r in dsa_audits:
            lines.append(f"| {r['model']} | {r['stage']} | {r['identical']} | {r['dolly_word_f1_reference']:.3f} / {r['dolly_word_f1_cached']:.3f} | {round(8*r['tools_exact_reference'])} / {round(8*r['tools_exact_cached'])} |")
    lines += ['', '## General instruction following', '',
              '| Model | Stage | All IFEval constraints / 32 | Individual constraints / 51 | Truncated / 32 |',
              '|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['stage']} | {round(32*r['ifeval_prompt'])} | {round(51*r['ifeval_constraint'])} | {round(32*r['ifeval_truncated'])} |")
    lines += ['', 'These are the fixed first 32 IFEval IDs already sampled for the project, evaluated with the official strict checker and up to 512 generated 4k-BPE tokens. The table reports this fixed subset at the stated generation limit.', '',
              'Exact full calls require the correct name and argument object, parseable JSON and conformance with the offered JSON schema. The separate argument score checks that object even if the generated function name is wrong. The gold-name condition supplies the correct name and the opening JSON syntax before free generation. '
              'Every test menu contains three functions, including one matching answer. The scorer evaluates the generated single-turn name and argument text against its reference. The three-option tool menus are simple enough for lexical matching. Of 192 test targets, 160 function names never served as a positive training label. Some names can occur in training distractors. '
              'Dolly F1 measures whitespace-token overlap with one reference. Scores use greedy decoding capped at 192 generated tokens.',
              '', 'An exact text-overlap screen replayed the actual 6,400 pretraining steps. It found no held-out prompt overlapping the selected pretraining windows under the 13-word screen, and flagged 7 Dolly and 9 APIGen test prompts against SFT training. Screening includes embedded reference passages and may flag templates. metrics.csv includes comparable results excluding these 16 items. Per-query generated text and score flags are saved beside this report. metrics.csv includes truncation and seen/unseen function names. slices.csv breaks down Dolly by the five source task categories and tool calls by argument shape. sft-comparisons.csv contains matched differences between SFT architectures and sizes, with win/loss counts. paired.json contains paired 95% query-bootstrap intervals, selected epochs, and checkpoint hashes. '
              'The selected weights are stored on Beleriand under runs/overnight/scaling-sft/MODE-SCALE/best.pt, with scale base for 27M and 300m for 306M.',
              '', 'Rebuild the instruction data with python overnight/scaling_sft_data.py. It fetches the two pinned datasets and verifies every query against the saved split membership. '
              'The two sources are [Argilla APIGen, CC BY 4.0](https://huggingface.co/datasets/argilla/apigen-function-calling) and [Databricks Dolly, CC BY-SA 3.0](https://huggingface.co/datasets/databricks/databricks-dolly-15k).',
              '', 'Run bash overnight/scaling_sft_run.sh MODE SCALE train, then score, from the repository root with PYTHON_BIN and CUDA_VISIBLE_DEVICES set. Run python overnight/scaling_sft_overlap.py with the benchmark overlap dependency and python overnight/scaling_sft_report.py after all six evaluations.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
