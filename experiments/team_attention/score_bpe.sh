#!/usr/bin/env bash
# Run from the main checkout with the teammate source on PYTHONPATH.
set -euo pipefail
mode=${1:?team mode}
scale=${2:?base or 300m}
microbatch=${3:?pretraining microbatch}
checkpoint_from=${4:?pretraining activation checkpoint length}
name="$mode-$scale"
py="${PYTHON_BIN:-python}"
weights="runs/overnight-scaling/$name-s723/step-006400.pt"
test -s "$weights"
mkdir -p runs/overnight-scaling/checks
"$py" overnight/scratch_scaling_eval.py --checkpoint "$weights"
"$py" overnight/scaling_tasks.py --weights "$weights" --name "$name"
"$py" overnight/scaling_perf.py --weights "$weights" --output "results/scaling/performance/$name.json" --microbatch "$microbatch" --checkpoint-from-length "$checkpoint_from"
bash overnight/scaling_sft_run.sh "$mode" "$scale" train
bash overnight/scaling_sft_run.sh "$mode" "$scale" score
"$py" overnight/scaling_tasks.py --weights "runs/overnight/scaling-sft/$name/best.pt" --name "$name-sft"
