#!/usr/bin/env bash
# Run from the repository root with a dedicated CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py="${PYTHON:-python3}"
phase=${1:?tasks, timing, or heldout}
mode=${2:?full or hybrid}
scale=${3:?base or 300m}
weights=${4:?checkpoint file}
label=${5:-$mode-$scale}
mkdir -p results/scaling/performance results/scaling/benchmarks
case "$phase" in
    tasks)
        "$py" overnight/scaling_tasks.py --weights "$weights" --name "$label"
        ;;
    heldout)
        "$py" overnight/scratch_scaling_eval.py --checkpoint "$weights"
        ;;
    timing)
        config="runs/overnight-scaling/$mode-$scale-s723/config.json"
        read -r mb ck <<< "$("$py" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["microbatch"],c["checkpoint_from_length"])' "$config")"
        "$py" overnight/scaling_perf.py --weights "$weights" --microbatch "$mb" --checkpoint-from-length "$ck" --output "results/scaling/performance/$label.json"
        ;;
    *) exit 2 ;;
esac
