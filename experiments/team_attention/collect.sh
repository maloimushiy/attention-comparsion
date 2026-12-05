#!/usr/bin/env bash
# Collect only metrics from two remote checkouts. Model weights stay with their runs.
set -euo pipefail
compact=${1:?host:path to teammate checkout}
scaling=${2:?host:path to scaling checkout}
out=results/team-attention/raw
mkdir -p "$out/native-mqar" "$out/bpe/curves" "$out/bpe/benchmarks" "$out/bpe/performance" "$out/bpe/sft" "$out/bpe/heldout"
rsync -a --include='/kv-*/' --include='/mla-*/' --include='/product-decode/' --include='/distractors/' --include='/text-probes/' --include='/recurrent-text/' --include='/paired/' --include='/performance/' --include='/gdn/' --include='*.json' --include='*.csv' --exclude='*' "$compact/runs/" "$out/"
rsync -a --include='*/' --include='*.json' --exclude='*' "$compact/results/lab/compare-dec-mqar/" "$out/native-mqar/"
rsync -a --include='/team_*/' --include='metrics/' --include='config.json' --include='step-*.json' --exclude='*' "$scaling/runs/overnight-scaling/" "$out/bpe/curves/"
for kind in benchmarks performance; do
    rsync -a --include='team_*' --include='full-*-step*' --exclude='*' "$scaling/results/scaling/$kind/" "$out/bpe/$kind/"
done
rsync -a --include='team_*.json' --include='team_*.jsonl' --exclude='*' "$scaling/results/overnight/scaling-sft/" "$out/bpe/sft/"
mkdir -p "$out/bpe/sft-receipts"
rsync -a --include='/team_*/' --include='*-generation.digest.json' --exclude='*' "$scaling/runs/overnight/scaling-sft/" "$out/bpe/sft-receipts/"
rsync -a --include='/team_*/' --include='/team_*/*.json' --include='/team_*/*.csv' --exclude='*' "$scaling/results/overnight/scaling-heldout/" "$out/bpe/heldout/"
python3 experiments/team_attention/report.py
