#!/usr/bin/env bash
# One matched checkpoint. Call only on an allocated GPU after pretraining ends.
set -euo pipefail
mode=${1:?full or hybrid}
scale=${2:?base or 300m}
phase=${3:?train or score}
case "$mode" in full|hybrid|dsa|team_gqa|team_mqa|team_mla32|team_mla64|team_course_gdn|team_gdn|team_gdn2|team_kda|team_mamba3) ;; *) exit 2 ;; esac
case "$scale" in base) microbatch=8; evalbatch=8; gc=4096 ;; 300m) microbatch=2; evalbatch=4; gc=1024 ;; *) exit 2 ;; esac
microbatch=${SFT_MICROBATCH:-$microbatch}
evalbatch=${SFT_EVAL_BATCH:-$evalbatch}
gc=${SFT_CHECKPOINT_FROM_LENGTH:-$gc}
generation_batch=${SFT_GENERATION_BATCH:-24}
name="$mode-$scale"
step=${SFT_PRETRAIN_STEP:-6400}
printf -v milestone 'step-%06d.pt' "$step"
base="runs/overnight-scaling/$name-s723/$milestone"
if [[ "$step" != 6400 ]]; then name="$name-step$step"; fi
mkdir -p "runs/overnight/scaling-sft/$name"
checks=runs/overnight-scaling/checks
stage=${SFT_SCORE_STAGE:-both}
lock_file=dispatch.lock
if [[ "$phase" == score && -z "${SFT_SCORE_STAGE:-}" && -s "$checks/sft-base-external-$name" ]]; then
    stage=sft
fi
if [[ "$phase" == score && "$stage" == base ]]; then lock_file=dispatch-base.lock; fi
exec 8>"runs/overnight/scaling-sft/$name/$lock_file"
flock -n 8 || exit 75
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
decoder=${SFT_DECODER:-cache}
if [[ "$mode" == dsa ]]; then decoder=${SFT_DSA_DECODER:-reference}; fi
"${PYTHON_BIN:-python}" -u overnight/scratch_sft.py \
    --name "$name" --base "$base" --require-pretrain-step "$step" --phase "$phase" --score-stage "$stage" \
    --data runs/overnight/scaling-sft-data --run-root runs/overnight/scaling-sft --output results/overnight/scaling-sft \
    --microbatch "$microbatch" --eval-batch "$evalbatch" --checkpoint-from-length "$gc" \
    --epochs 3 --resume --skip-qa --ifeval-ids results/overnight/scaling-sft/ifeval-ids.json --oracle-arguments --decode-cap 192 --generation-batch "$generation_batch" --decoder "$decoder"

if [[ "$phase" == train ]]; then
    checks=runs/overnight-scaling/checks
    mkdir -p "$checks"
    "${PYTHON_BIN:-python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_sha256"])' \
        "results/overnight/scaling-sft/$name-train.json" > "$checks/$name-sft-ready.tmp"
    mv "$checks/$name-sft-ready.tmp" "$checks/$name-sft-ready"
fi
if [[ "$phase" == score && "$scale" == base && "${CUDA_VISIBLE_DEVICES:-}" == 0 &&
      -s results/overnight/scaling-sft/full-base-sft-test.json &&
      -s results/overnight/scaling-sft/hybrid-base-sft-test.json ]]; then
    date -u > runs/overnight-scaling/checks/gpu0-sft-small-done.tmp
    mv runs/overnight-scaling/checks/gpu0-sft-small-done.tmp runs/overnight-scaling/checks/gpu0-sft-small-done
fi
if [[ "$phase" == score && "$name" == dsa-300m && "$stage" == base && "${CUDA_VISIBLE_DEVICES:-}" == 0 &&
      -s "results/overnight/scaling-sft/$name-base-test.json" ]]; then
    date -u > "$checks/gpu0-dsa-sftscore-done.tmp"
    mv "$checks/gpu0-dsa-sftscore-done.tmp" "$checks/gpu0-dsa-sftscore-done"
fi
if [[ "$phase" == score && "$name" == dsa-base && "${CUDA_VISIBLE_DEVICES:-}" == 3 &&
      -s "results/overnight/scaling-sft/$name-sft-test.json" ]]; then
    date -u > runs/overnight-scaling/checks/gpu3-dsa-sft-done.tmp
    mv runs/overnight-scaling/checks/gpu3-dsa-sft-done.tmp runs/overnight-scaling/checks/gpu3-dsa-sft-done
fi
