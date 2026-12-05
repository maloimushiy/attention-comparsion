#!/usr/bin/env bash
# Run from the main checkout with the teammate source on PYTHONPATH.
set -euo pipefail
mode=${1:?team mode}
scale=${2:?base or 300m}
microbatch=${3:?pretraining microbatch}
checkpoint_from=${4:?pretraining activation checkpoint length}
stem="$mode-$scale"
step=${5:-6400}
stages=${6:-all}
case "$stages" in all|pretrain) ;; *) exit 2 ;; esac
printf -v milestone 'step-%06d' "$step"
name="$stem"
if [[ "$step" != 6400 ]]; then name="$stem-step$step"; fi
py="${PYTHON_BIN:-python}"
weights="runs/overnight-scaling/$stem-s723/$milestone.pt"
tuned="runs/overnight/scaling-sft/$name/best.pt"
test -s "$weights"
lock=score.lock
if [[ "$step" != 6400 ]]; then lock="score-step$step.lock"; fi
exec 9>"runs/overnight-scaling/$stem-s723/$lock"
flock -n 9 || exit 75
mkdir -p runs/overnight-scaling/checks
# Only reuse stages tied to this checkpoint. The QA runner validates both prediction files.
completed=$("$py" - "$name" "$weights" "$tuned" <<'PY'
import hashlib, json, sys
from pathlib import Path
name, weights, tuned = sys.argv[1:]
def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}
base = sha(weights)
heldout = Path("results/overnight/scaling-heldout")
checkpoint = Path(weights)
run = load(heldout/checkpoint.parent.name/(checkpoint.stem+".json"))
if run.get("checkpoint_sha256") == base and run.get("protocol_sha256") == sha(heldout/"protocol.json"):
    print("heldout")
perf = load(Path("results/scaling/performance")/f"{name}.json")
if perf.get("checkpoint_sha256") == base and perf.get("results"):
    print("perf")
folder = Path("results/overnight/scaling-sft")
train = load(folder/f"{name}-train.json")
if train.get("base_sha256")==base and Path(tuned).is_file() and train.get("output_sha256")==sha(tuned):
    print("train")
    for stage, digest in (("base",base),("sft",train["output_sha256"])):
        test = load(folder/f"{name}-{stage}-test.json")
        if (test.get("base_sha256")==base and test.get("score_recipe",{}).get("model_sha256")==digest
                and "ifeval" in test and "oracle_arguments" in test):
            print(stage+"_test")
PY
)
ready() { grep -Fxq "$1" <<<"$completed"; }
status=0
ready heldout || "$py" overnight/scratch_scaling_eval.py --checkpoint "$weights" || status=1
"$py" overnight/scaling_tasks.py --weights "$weights" --name "$name" || status=1
ready perf || "$py" overnight/scaling_perf.py --weights "$weights" --output "results/scaling/performance/$name.json" --microbatch "$microbatch" --checkpoint-from-length "$checkpoint_from" || status=1
if [[ "$stages" == pretrain ]]; then exit "$status"; fi
export SFT_PRETRAIN_STEP="$step"
if ready train || bash overnight/scaling_sft_run.sh "$mode" "$scale" train; then
    "$py" overnight/scaling_tasks.py --weights "$tuned" --name "$name-sft" || status=1
    for stage in sft base; do
        ready "${stage}_test" || SFT_SCORE_STAGE="$stage" bash overnight/scaling_sft_run.sh "$mode" "$scale" score || status=1
    done
else
    status=1
fi
exit "$status"
