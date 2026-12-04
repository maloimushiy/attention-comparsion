#!/usr/bin/env bash
# The supplied lane owns these exact models on one allocated GPU.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=runs/overnight-scaling
logs=runs/overnight/scaling-sft
out=results/overnight/scaling-sft
mkdir -p "$logs" "$out" "$root/checks"
models=("$@")
if [[ ${#models[@]} == 0 ]]; then
    models=(full-base hybrid-base dsa-base full-300m hybrid-300m dsa-300m)
fi
lane=$(IFS=_; echo "${models[*]}")
exec 9>"$logs/queue-$lane.lock"
flock -n 9
if [[ -n "${SFT_GPU_RELEASE_MARKER:-}" ]]; then
    while [[ ! -s "$SFT_GPU_RELEASE_MARKER" ]]; do sleep 10; done
fi
while true; do
    complete=0
    did_work=0
    for phase in train score; do
        for name in "${models[@]}"; do
            claim="$root/checks/sft-lane-$name"
            if [[ -s "$claim" && "$(cat "$claim")" != "${CUDA_VISIBLE_DEVICES:-}" ]]; then
                if [[ "$phase" == score ]]; then complete=$((complete+1)); fi
                continue
            fi
            [[ -s "$root/$name-s723/metrics/step-006400.json" ]] || continue
            ready="$root/checks/$name-sft-ready"
            scored="$out/$name-sft-test.json"
            if [[ "$phase" == train && -s "$ready" ]]; then continue; fi
            if [[ "$phase" == score && -s "$scored" ]]; then
                complete=$((complete+1))
                continue
            fi
            if [[ "$phase" == score && ! -s "$ready" ]]; then continue; fi
            date -u
            echo "$phase $name"
            if bash overnight/scaling_sft_run.sh "${name%-*}" "${name##*-}" "$phase" >> "$logs/$name-$phase.log" 2>&1; then
                did_work=1
                break 2
            else
                status=$?
                if [[ "$status" != 75 ]]; then exit "$status"; fi
            fi
        done
    done
    [[ "$complete" == "${#models[@]}" ]] && break
    if [[ "$did_work" == 0 ]]; then sleep 15; fi
done
