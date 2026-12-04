#!/usr/bin/env bash
# Reproduce the two completed 27M TinyStories pilots on an available GPU.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PY=${PYTHON:-python}
RUN=runs/overnight-scratch
case "${1:-}" in
    pilots)
        for mode in full hybrid; do
            "$PY" -u overnight/scratch_lm.py "$mode" --steps 1200 --interval 200
            "$PY" -u overnight/scratch_eval.py "$RUN/$mode-s723/best.pt"
            "$PY" -u overnight/scratch_books.py "$RUN/$mode-s723/best.pt"
        done
        "$PY" -u overnight/scratch_kernel_bench.py "$RUN/hybrid-s723/best.pt"
        ;;
    *) echo "usage: bash overnight/scratch_batch.sh pilots" >&2; exit 2 ;;
esac
