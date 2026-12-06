#!/usr/bin/env bash
# Phase 2 training launcher (docs/RESEARCH_PLAN_2026_12_04.md, section 4: oracle-first 2x2 factorial).
# Per training seed s it trains, with the ctx10ns/twin recipe (scripts/phase2/check_recipe.py verifies it):
#   $CKPT_ROOT/phase2_seed<s>/B   bc_no_memory (B0) + baseline_no_memory (B1) in ONE run (shared initialisation)
#   $CKPT_ROOT/phase2_seed<s>/O0  context_no_memory + bag-of-words oracle code, condition dropout 0.2, no policy Mamba
#   $CKPT_ROOT/phase2_seed<s>/O1  as O0 plus the policy temporal Mamba
# One job per GPU in GPUS. With more than one GPU the B run is split into two --worker-variant jobs; after both
# finish, a parent `--resume` writes B/COMPLETE and the combined summary (see README.md). Completed runs (COMPLETE
# marker) are skipped; an interrupted run is resumed with the runner's --resume when its manifest.json exists.
#
# Environment (defaults in brackets):
#   ROOT [repo of this script]  PY [~/.venvs/align-ablation/bin/python, or `python` when ACTIVATE is set]
#   ACTIVATE [unset]  space-separated scripts sourced first (remote: .../env/activate_align312.sh)
#   CKPT_ROOT [checkpoints/phase2, relative to ROOT]  SEEDS ["42 43 44"]  ARMS ["B O0 O1"]  GPUS ["0"]
#   B_SPLIT [auto: split when GPUS has >1 id; 1 or 0 to force]  CHECKPOINT_STAGING_DIR [unset; runtime only]
#   EXTRA_ARGS [unset; extra runner flags, e.g. runtime overrides; check_recipe.py sees them]
#   MANIFEST_WAIT [3600 s: how long the B1 worker waits for the B0 worker's manifest]  POLL [30 s]
#   INITIAL_GRIPPER_STATE [closed, as ctx10ns/twin; open differs from the reference and check_recipe.py flags it]
#   DRY_RUN=1  print the jobs and commands only.   PRINT_ARGV=1  print the fresh argv per arm/seed (check_recipe.py).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../.." && pwd)}
if [[ -n ${ACTIVATE:-} ]]; then
  set +eu
  for script in $ACTIVATE; do source "$script"; done
  set -eu
fi
if [[ -z ${PY:-} ]]; then
  if [[ -n ${ACTIVATE:-} ]]; then PY=python; else PY=$HOME/.venvs/align-ablation/bin/python; fi
fi
SEEDS=${SEEDS:-"42 43 44"}
ARMS=${ARMS:-"B O0 O1"}
CKPT_ROOT=${CKPT_ROOT:-checkpoints/phase2}
GPUS=${GPUS:-0}
B_SPLIT=${B_SPLIT:-auto}
DRY_RUN=${DRY_RUN:-0}
PRINT_ARGV=${PRINT_ARGV:-0}
MANIFEST_WAIT=${MANIFEST_WAIT:-3600}
POLL=${POLL:-30}
INITIAL_GRIPPER_STATE=${INITIAL_GRIPPER_STATE:-closed}
read -r -a GPU_IDS <<< "$GPUS"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
RUNTIME=("${EXTRA[@]}")
[[ -n ${CHECKPOINT_STAGING_DIR:-} ]] && RUNTIME+=(--checkpoint-staging-dir "$CHECKPOINT_STAGING_DIR")
if [[ $B_SPLIT == auto ]]; then
  if (( ${#GPU_IDS[@]} > 1 )); then B_SPLIT=1; else B_SPLIT=0; fi
fi
(( ${#GPU_IDS[@]} > 0 )) || { echo "GPUS is empty" >&2; exit 2; }
cd "$ROOT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}

# The ctx10ns recipe (manifest of context_10_cp32_head256_temp512x2_new_student). Relative paths as in that manifest.
RECIPE=(
  --data data/libero_goal.h5 --cache data/libero_goal.dinov2
  # The runner now defaults to dinov2_vitl14; ctx10ns/twin and data/libero_goal.dinov2 are ViT-B/14 (raw_dim 768).
  --vision-backbone dinov2_vitb14
  --temporal-sampling episode --supervision-points 32
  --epochs 300 --batch-size 32 --micro-batch-size 2 --head-window-batch-size 16
  --lr 3e-4 --weight-decay 1e-4 --grad-clip 1.0
  --action-backbone transformer --transformer-layers 4 --transformer-heads 8
  --head-type diffusion --diffusion-train-steps 100 --diffusion-loss-repeats 4 --diffusion-clip-sample
  --compressed-dim 32 --head-d-model 256 --state-dim 64 --chunk-size 4 --history-size 1
  --gripper-state-source causal --selection-metric pos_mse
  # ctx10ns/twin predate --initial-gripper-state (closed at t = 0). Resumed arms keep closed from their manifest, so
  # fresh arms must match: change INITIAL_GRIPPER_STATE only for a factorial with no existing arm manifests.
  --initial-gripper-state "$INITIAL_GRIPPER_STATE"
  --task-context-fusion aci --task-context-fusion-dim 128
  --task-context-checkpoint checkpoints/task_context_piper_384_epoch_sweep_20261125/observer_frozen.pt
  --task-context-split-manifest reports/task_context_piper_384_20261023/targets/manifest.json
  --policy-temporal-width 512 --policy-temporal-layers 2
  --memory-patch-retrieval
  --num-workers 0 --gpu-memory-fraction 1.0
  # ctx10ns/twin predate micro-batch length sorting (commit 1a59f2e); keep their micro-batch composition.
  --no-length-sorted-micro-batches
)
# Oracle code: bag-of-words instruction embedding in the task+execution slots, condition dropout 0.2.
CODE=(--use-task-text --text-encoder-type bag --text-dim 128 --task-context-bag-text --task-context-dropout 0.2)

arm_args() {
  case $1 in
    # bc_* drops the policy Mamba by name; baseline_* requires the flag.
    B)  ARM_ARGS=(--variants bc_no_memory baseline_no_memory --policy-temporal-mamba --policy-temporal-input plain --memory-consolidation-key temporal) ;;
    # Temporal memory consolidation needs the policy Mamba; memory-only key, no memory bank here.
    O0) ARM_ARGS=(--variants context_no_memory "${CODE[@]}") ;;
    O1) ARM_ARGS=(--variants context_no_memory "${CODE[@]}" --policy-temporal-mamba --policy-temporal-input plain --memory-consolidation-key temporal) ;;
    *)  echo "Unknown arm '$1' (expected B, O0 or O1)" >&2; return 2 ;;
  esac
}

fresh_argv() {  # seed arm -> FRESH (runner arguments)
  arm_args "$2"
  FRESH=("${RECIPE[@]}" "${ARM_ARGS[@]}" --seed "$1" --output "$CKPT_ROOT/phase2_seed$1/$2" "${RUNTIME[@]}")
}

if [[ $PRINT_ARGV == 1 ]]; then
  for seed in $SEEDS; do for arm in $ARMS; do
    fresh_argv "$seed" "$arm"
    printf 'ARGV\t%s\t%s\t' "$arm" "$seed"; printf '%q ' "${FRESH[@]}"; printf '\n'
  done; done
  exit 0
fi

# Job = "seed arm kind"; kind is `run` (whole run) or a variant name (one --worker-variant job of the B run).
JOBS=()
for seed in $SEEDS; do
  for arm in $ARMS; do
    arm_args "$arm" >/dev/null
    if [[ $arm == B && $B_SPLIT == 1 ]]; then
      JOBS+=("$seed B bc_no_memory" "$seed B baseline_no_memory")
    else
      JOBS+=("$seed $arm run")
    fi
  done
done

job_state() {  # seed arm kind -> OUT LOG STATE CMD
  local seed=$1 arm=$2 kind=$3 worker=()
  OUT=$CKPT_ROOT/phase2_seed$seed/$arm
  if [[ $kind == run ]]; then LOG=$OUT.log; else LOG=$OUT.$kind.log; worker=(--worker-variant "$kind"); fi
  if [[ -f $OUT/COMPLETE || ( $kind != run && -f $OUT/$kind/COMPLETE ) ]]; then STATE=complete; CMD=(); return; fi
  if [[ -f $OUT/manifest.json ]]; then
    STATE=resume
  elif [[ $kind == baseline_no_memory ]]; then
    STATE=resume-after-B0-manifest   # the bc_no_memory worker writes the shared manifest first
  else
    STATE=fresh
  fi
  if [[ $STATE == fresh ]]; then
    fresh_argv "$seed" "$arm"
    CMD=("$PY" -u scripts/run_intention_ablation.py "${FRESH[@]}" "${worker[@]}")
  else
    # Saved settings come from the run manifest; only runtime options are passed again.
    CMD=("$PY" -u scripts/run_intention_ablation.py --output "$OUT" --resume "${worker[@]}" "${RUNTIME[@]}")
  fi
}

consolidate_cmd() {  # seed -> CMD for the parent resume that reports both worker variants and writes B/COMPLETE
  CMD=("$PY" -u scripts/run_intention_ablation.py --output "$CKPT_ROOT/phase2_seed$1/B" --resume "${RUNTIME[@]}")
}

run_job() {  # job gpu; runs in a background subshell
  set +e
  local seed arm kind gpu=$2 waited=0 rc
  read -r seed arm kind <<< "$1"
  job_state "$seed" "$arm" "$kind"
  if [[ $STATE == resume-after-B0-manifest ]]; then
    until [[ -f $OUT/manifest.json ]]; do
      if [[ -f $OUT.bc_no_memory.rc ]] || (( waited >= MANIFEST_WAIT )); then
        echo "$(date '+%F %T') FAIL seed=$seed $arm/$kind: no $OUT/manifest.json from the bc_no_memory worker" | tee -a "$LOG"
        echo 3 > "$OUT.$kind.rc"; return 3
      fi
      sleep 10; waited=$((waited + 10))
    done
  fi
  echo "$(date '+%F %T') START seed=$seed $arm/$kind gpu=$gpu $STATE: $(printf '%q ' "${CMD[@]}")" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$gpu "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null
  rc=$?
  echo "$rc" > "$OUT.$kind.rc"
  echo "$(date '+%F %T') END seed=$seed $arm/$kind gpu=$gpu exit $rc" | tee -a "$LOG"
  return "$rc"
}

TODO=()
done_count=0
for job in "${JOBS[@]}"; do
  read -r seed arm kind <<< "$job"
  job_state "$seed" "$arm" "$kind"
  if [[ $STATE == complete ]]; then done_count=$((done_count + 1)); else TODO+=("$job"); fi
done
echo "Phase 2 training: ${#JOBS[@]} jobs (${#TODO[@]} to run, $done_count complete); seeds [$SEEDS] arms [$ARMS]" \
     "GPUs [${GPU_IDS[*]}] B_SPLIT=$B_SPLIT ROOT=$ROOT CKPT_ROOT=$CKPT_ROOT PY=$PY"

if [[ $DRY_RUN == 1 ]]; then
  for job in "${JOBS[@]}"; do
    read -r seed arm kind <<< "$job"
    job_state "$seed" "$arm" "$kind"
    if [[ $STATE == complete ]]; then echo "[complete] seed=$seed $arm/$kind"; continue; fi
    echo "[$STATE] seed=$seed $arm/$kind: CUDA_VISIBLE_DEVICES=<gpu> $(printf '%q ' "${CMD[@]}")>> $LOG 2>&1"
  done
  if [[ $B_SPLIT == 1 && " $ARMS " == *" B "* ]]; then
    for seed in $SEEDS; do
      [[ -f $CKPT_ROOT/phase2_seed$seed/B/COMPLETE ]] && continue
      consolidate_cmd "$seed"
      echo "[after both B workers] seed=$seed B/consolidate: CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} $(printf '%q ' "${CMD[@]}")>> $CKPT_ROOT/phase2_seed$seed/B.consolidate.log 2>&1"
    done
  fi
  exit 0
fi

# Exit-code files of this invocation only: clear stale ones before any job starts (the B1 worker reads B0's).
for job in "${TODO[@]}"; do
  read -r seed arm kind <<< "$job"
  mkdir -p "$CKPT_ROOT/phase2_seed$seed"
  rm -f "$CKPT_ROOT/phase2_seed$seed/$arm.$kind.rc"
done
# GPU pool: one job per GPU; jobs start in list order, so a B0 worker always starts before its B1 worker.
FREE=("${GPU_IDS[@]}")
declare -A PID_GPU=() PID_JOB=()
failures=0
reap() {
  local pid rc
  for pid in "${!PID_GPU[@]}"; do
    kill -0 "$pid" 2>/dev/null && continue
    wait "$pid" && rc=0 || rc=$?
    (( rc == 0 )) || { failures=$((failures + 1)); echo "FAILED (exit $rc): ${PID_JOB[$pid]}" >&2; }
    FREE+=("${PID_GPU[$pid]}")
    unset "PID_GPU[$pid]" "PID_JOB[$pid]"
  done
}
for job in "${TODO[@]}"; do
  while (( ${#FREE[@]} == 0 )); do sleep "$POLL"; reap; done
  gpu=${FREE[0]}; FREE=("${FREE[@]:1}")
  run_job "$job" "$gpu" &
  PID_GPU[$!]=$gpu; PID_JOB[$!]=$job
done
while (( ${#PID_GPU[@]} > 0 )); do sleep "$POLL"; reap; done

if [[ $B_SPLIT == 1 && " $ARMS " == *" B "* ]]; then
  for seed in $SEEDS; do
    B=$CKPT_ROOT/phase2_seed$seed/B
    [[ -f $B/COMPLETE ]] && continue
    if [[ -f $B/bc_no_memory/COMPLETE && -f $B/baseline_no_memory/COMPLETE ]]; then
      consolidate_cmd "$seed"
      echo "$(date '+%F %T') CONSOLIDATE seed=$seed B gpu=${GPU_IDS[0]}" | tee -a "$B.consolidate.log"
      CUDA_VISIBLE_DEVICES=${GPU_IDS[0]} "${CMD[@]}" >> "$B.consolidate.log" 2>&1 < /dev/null \
        || { failures=$((failures + 1)); echo "FAILED: consolidate seed=$seed B (see $B.consolidate.log)" >&2; }
    else
      echo "seed=$seed B: worker variants not both COMPLETE; not consolidated" >&2
    fi
  done
fi
echo "$(date '+%F %T') Phase 2 training finished: $failures failure(s)"
exit $(( failures > 0 ))
