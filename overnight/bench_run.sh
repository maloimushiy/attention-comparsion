#!/usr/bin/env bash
# Run from the repository root; the caller sets CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
export PYTHONPATH="runs/overnight/bench/deps${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$PWD/runs/overnight/bench/nltk_data"
py="${PYTHON:-python3}"
out=results/overnight/bench
kind=${1:?specify qwen or scratch}
name=${2:?model label}
weights=${3:?weights path}
adapter=()
if [[ $# -ge 4 ]]; then adapter=(--adapter "$4"); fi
mkdir -p "$out"
if [[ $kind == qwen ]]; then
    for task in qa long; do
        if [[ ! -s "$out/$name-$task.jsonl" ]]; then
            "$py" overnight/bench_eval.py --base "$weights" "${adapter[@]}" --task "$task" --output "$out/$name-$task.jsonl"
        fi
    done
    if [[ ! -s "$out/$name-chat.jsonl" ]]; then
        # The public chat evaluation uses the canonical 0.5B base by default.
        "$py" overnight/bench_chat.py --base "$weights" "${adapter[@]}" --output "$out/$name-chat.jsonl"
    fi
    if [[ ! -s "$out/$name-long-tool.jsonl" ]]; then
        "$py" overnight/bench_long_tools.py --base "$weights" "${adapter[@]}" --output "$out/$name-long-tool.jsonl"
    fi
fi
if [[ ! -s "$out/$name-likelihood.jsonl" ]]; then
    "$py" overnight/bench_likelihood.py --model "$kind" --weights "$weights" "${adapter[@]}" --output "$out/$name-likelihood.jsonl"
fi
