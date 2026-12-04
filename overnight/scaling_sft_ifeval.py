"""Generate and score a frozen 32-prompt IFEval subset using Google's strict grader."""
import argparse
import json
import os
import sys
from pathlib import Path

from scratch_sft import encode, generation


def evaluate(model, tok, id_file, batch_size, decoder, cap=512):
    bench = Path('runs/overnight/bench')
    sys.path.insert(0, str((bench/'deps').resolve()))
    sys.path.insert(0, str((bench/'chat').resolve()))
    os.environ.setdefault('NLTK_DATA', str((bench/'nltk_data').resolve()))
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib as grader
    DetectorFactory.seed = 0

    selected = json.loads(id_file.read_text())
    source = {r['key']: r for line in (bench/'chat'/'ifeval.jsonl').open() if (r := json.loads(line))}
    samples = [encode({'source':'dolly','id':key,'query':source[key]['prompt'],'answer':''}, tok)
               for key in selected]
    results = []
    for row in generation(model, tok, samples, batch_size, decoder, cap):
        gold = source[row['id']]
        item = grader.InputExample(**gold)
        checked = grader.test_instruction_following_strict(item, {item.prompt:row['completion']})
        results.append(dict(id=row['id'], completion=row['completion'], truncated=row['truncated'],
                            constraint_ids=gold['instruction_id_list'], prompt_strict=int(checked.follow_all_instructions),
                            constraints=[int(hit) for hit in checked.follow_instruction_list]))
    count = sum(len(r['constraints']) for r in results)
    hits = sum(sum(r['constraints']) for r in results)
    summary = dict(prompts=len(results),constraints=count, cap=cap,
                   strict_prompt_correct=sum(r['prompt_strict'] for r in results),
                   strict_instruction_correct=hits, truncated=sum(r['truncated'] for r in results))
    return summary, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch only the pinned IFEval tasks and strict grader.")
    parser.add_argument("--prepare", required=True, action="store_true")
    parser.parse_args()
    from bench_chat import DATA, GRADER, IFEVAL, fetch
    sources = {"IFEval": fetch(IFEVAL, DATA / "ifeval.jsonl")}
    for name in ("evaluation_lib", "instructions", "instructions_util", "instructions_registry"):
        sources[name] = fetch(GRADER + f"{name}.py", DATA / "instruction_following_eval" / f"{name}.py")
    (DATA / "ifeval_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
