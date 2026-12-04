#!/usr/bin/env bash
# Phase 2 evaluation launcher (docs/RESEARCH_PLAN_2026_12_04.md, section 4). Evaluates every arm x training seed x cell
# x evaluation seed with eval/eval_libero_v4_trajectory.py and writes
#   $EVAL_ROOT/<arm>/train_seed_<s>/<cell>/eval_seed_<e>/result.json   (log: .../<cell>/eval_seed_<e>.log)
# Arms: B0 = B/bc_no_memory, B1 = B/baseline_no_memory, O0 = O0/context_no_memory, O1 = O1/context_no_memory under
# $CKPT_ROOT/phase2_seed<s>/. Cells: ho_<f> handover at f (f=0: dynamic context, no prefix), sw_<f> live X-VLA
# switching with first-turn cap f; O arms also <ho cell>__wrong (donor task code), __null (code hidden) and
# __cfg<w> (classifier-free guidance weight w). --record-goal-matrix on every O-arm cell and on B-arm handover cells.
# A job is finished only if its result.json parses, has evaluation_complete true and requested_episodes ==
# n_evaluated_episodes == N_EPISODES; finished jobs are skipped. A job whose result.json fails that check is stale:
# right before its re-run its out-dir (and log) is moved aside to <out-dir>.stale.<time>[.log], never deleted.
# Jobs whose training has no COMPLETE marker are blocked, not run. Exit status is non-zero if any job failed
# (xargs) or any run job lacks a finished result.json.
#
# Environment (defaults in brackets):
#   ROOT [repo of this script]  ACTIVATE [unset; space-separated scripts sourced first, e.g. the remote
#   activate_align312.sh and mps_gpu0.sh]  PY [~/.venvs/align-ablation/bin/python; `python` with ACTIVATE]
#   PY_XVLA [~/.venvs/align-xvla/bin/python; `python` with ACTIVATE] (switching cells)
#   HF_HUB_CACHE [/media/whinnoy/Extreme-Linux/huggingface/hub]  XVLA [$HF_HUB_CACHE/models--lerobot--xvla-libero/
#   snapshots/12e8783e996944f5c97e490d37d4c145484ed70a]  LIBERO_PATH [~/.local/share/align/LIBERO; only without ACTIVATE]
#   CKPT_ROOT [checkpoints/phase2]  CKPT_NAME [intention_best.pt]  EVAL_ROOT [reports/phase2_eval] (relative to ROOT)
#   SEEDS ["42 43 44" training seeds]  EVAL_SEEDS ["42 43 44"]  ARMS ["B0 B1 O0 O1"]  CELLS [all; filter]
#   DONORS [configs/phase2/wrong_task_donors.json]  N_EPISODES [44]  MAX_STEPS [300]
#   P [6 parallel jobs]  GPUS ["0"; jobs round-robin]  REQUIRE_COMPLETE [1]  PREFLIGHT [1: evaluator has the flags]
#   DRY_RUN=1  print the job list, the commands and the job count only.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../.." && pwd)}
if [[ -n ${ACTIVATE:-} ]]; then
  set +eu
  for script in $ACTIVATE; do source "$script"; done
  set -eu
  PY=${PY:-python}; PY_XVLA=${PY_XVLA:-python}
else
  PY=${PY:-$HOME/.venvs/align-ablation/bin/python}; PY_XVLA=${PY_XVLA:-$HOME/.venvs/align-xvla/bin/python}
  export PYTHONPATH=${LIBERO_PATH:-$HOME/.local/share/align/LIBERO}${PYTHONPATH:+:$PYTHONPATH}
  export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-/media/whinnoy/Extreme-Linux/huggingface/hub}
export XVLA=${XVLA:-$HF_HUB_CACHE/models--lerobot--xvla-libero/snapshots/12e8783e996944f5c97e490d37d4c145484ed70a}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export PY PY_XVLA
export CKPT_ROOT=${CKPT_ROOT:-checkpoints/phase2} CKPT_NAME=${CKPT_NAME:-intention_best.pt}
export EVAL_ROOT=${EVAL_ROOT:-reports/phase2_eval} DONORS=${DONORS:-configs/phase2/wrong_task_donors.json}
export N_EPISODES=${N_EPISODES:-44} MAX_STEPS=${MAX_STEPS:-300} REQUIRE_COMPLETE=${REQUIRE_COMPLETE:-1}
SEEDS=${SEEDS:-"42 43 44"}
EVAL_SEEDS=${EVAL_SEEDS:-"42 43 44"}
ARMS=${ARMS:-"B0 B1 O0 O1"}
P=${P:-6}
DRY_RUN=${DRY_RUN:-0}
PREFLIGHT=${PREFLIGHT:-1}
read -r -a GPU_IDS <<< "${GPUS:-0}"
cd "$ROOT"

# Cell order = launch priority: the gate/C1 cell first, then the primary handover endpoints, then the rest.
B_CELLS="ho_0.0 ho_0.1 ho_0.2 ho_0.4 sw_0.2 sw_0.4"
O_ONLY_CELLS="ho_0.0__null ho_0.0__wrong ho_0.2__null ho_0.2__wrong ho_0.0__cfg2 ho_0.0__cfg3 ho_0.2__cfg2 ho_0.2__cfg3"
ALL_CELLS="$B_CELLS $O_ONLY_CELLS"
CELLS=${CELLS:-$ALL_CELLS}
for cell in $CELLS; do
  [[ " $ALL_CELLS " == *" $cell "* ]] || { echo "Unknown cell '$cell'; known: $ALL_CELLS" >&2; exit 2; }
done
for arm in $ARMS; do
  [[ $arm =~ ^(B0|B1|O0|O1)$ ]] || { echo "Unknown arm '$arm' (expected B0 B1 O0 O1)" >&2; exit 2; }
done

arm_cells() {  # arm -> cells of this arm, in CELLS order
  local cell
  for cell in $CELLS; do
    if [[ $1 == O* || " $B_CELLS " == *" $cell "* ]]; then printf '%s ' "$cell"; fi
  done
}

build_job() {  # arm train_seed cell eval_seed -> CKPT RUN_DIR OUT LOG CMD
  local arm=$1 ts=$2 cell=$3 es=$4 kind frac mod mode extra=()
  case $arm in
    B0) RUN_DIR=$CKPT_ROOT/phase2_seed$ts/B/bc_no_memory ;;
    B1) RUN_DIR=$CKPT_ROOT/phase2_seed$ts/B/baseline_no_memory ;;
    O0) RUN_DIR=$CKPT_ROOT/phase2_seed$ts/O0/context_no_memory ;;
    O1) RUN_DIR=$CKPT_ROOT/phase2_seed$ts/O1/context_no_memory ;;
  esac
  CKPT=$RUN_DIR/$CKPT_NAME
  OUT=$EVAL_ROOT/$arm/train_seed_$ts/$cell/eval_seed_$es
  LOG=$OUT.log
  kind=${cell%%_*}; frac=${cell#*_}; mod=
  if [[ $frac == *__* ]]; then mod=${frac#*__}; frac=${frac%%__*}; fi
  case $mod in
    '') ;;
    wrong) extra+=(--task-code wrong --task-code-donors "$DONORS") ;;
    null) extra+=(--task-code null) ;;
    cfg*) extra+=(--cfg-weight "${mod#cfg}") ;;
  esac
  if [[ $arm == O* || $kind == ho ]]; then extra+=(--record-goal-matrix); fi
  local common=(--checkpoint "$CKPT" --data data/libero_goal.h5 --expert-data data/libero_goal_xvla_native.h5
    --n-episodes "$N_EPISODES" --seed "$es" --max-steps "$MAX_STEPS" --action-horizon 1 --physics-backend mujoco
    --device cuda --no-video --no-plot --out-dir "$OUT")
  if [[ $kind == ho ]]; then
    # A handover snapshot needs a prefix: at f=0 the evaluator requires dynamic (or freeze) context.
    if [[ $frac =~ ^0(\.0*)?$ ]]; then mode=dynamic; else mode=handover; fi
    CMD=("$PY" eval/eval_libero_v4_trajectory.py "${common[@]}" --switch-at "$frac" --task-context-mode "$mode" "${extra[@]}")
  else
    CMD=("$PY_XVLA" eval/eval_libero_v4_trajectory.py "${common[@]}" --protocol switching --switching-schedule full
      --switching-first-fraction "$frac" --task-context-mode dynamic --switching-xvla-checkpoint "$XVLA"
      --hf-cache-dir "$HF_HUB_CACHE" "${extra[@]}")
  fi
}

result_state() {  # out-dir -> prints "finished", "stale <reason>" or "none" (no result.json); fails if PY cannot run
  [[ -e $1/result.json ]] || { echo none; return 0; }
  "$PY" -I - "$1/result.json" "$N_EPISODES" <<'EOF'
import json, sys
path, n = sys.argv[1], int(sys.argv[2])
try:
    with open(path) as f:
        data = json.load(f)
except (OSError, ValueError) as error:
    print(f'stale result.json unparsable ({type(error).__name__})'); sys.exit()
if not isinstance(data, dict):
    print('stale result.json is not a JSON object'); sys.exit()
problems = [] if data.get('evaluation_complete') is True else [f"evaluation_complete={data.get('evaluation_complete')}"]
problems += [f'{key}={data.get(key)} != N_EPISODES={n}' for key in ('requested_episodes', 'n_evaluated_episodes')
             if data.get(key) != n]
print('stale ' + '; '.join(problems) if problems else 'finished')
EOF
}

trained() {  # run dir -> 0 when training finished (worker or whole-run COMPLETE marker)
  [[ $REQUIRE_COMPLETE != 1 || -f $1/COMPLETE || -f $1/../COMPLETE ]]
}

run_one() {  # "arm ts cell es gpu"
  set +e
  local arm ts cell es gpu rc state aside
  read -r arm ts cell es gpu <<< "$1"
  build_job "$arm" "$ts" "$cell" "$es"
  state=$(result_state "$OUT") || { echo "ERROR: cannot check $OUT/result.json with $PY" >&2; return 1; }
  if [[ $state == finished ]]; then echo "skip $arm $ts $cell $es"; return 0; fi
  if [[ $state == stale* ]]; then  # keep the stale result for inspection; the re-run starts from an empty out-dir
    aside=$OUT.stale.$(date +%Y%m%dT%H%M%S)
    if [[ -e $aside || -e $aside.log ]]; then aside=$aside.$$; fi
    mv "$OUT" "$aside" || { echo "ERROR: cannot move stale $OUT aside" >&2; return 1; }
    if [[ -f $LOG ]]; then mv "$LOG" "$aside.log" || { echo "ERROR: cannot move $LOG aside" >&2; return 1; }; fi
    echo "$(date '+%F %T') $arm train=$ts $cell eval=$es: ${state#stale } -> moved to $aside, re-running"
  fi
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$gpu "${CMD[@]}" > "$LOG" 2>&1 < /dev/null
  rc=$?
  echo "$(date '+%F %T') $arm train=$ts $cell eval=$es gpu=$gpu exit $rc"
  return "$rc"
}
export -f build_job result_state run_one

TODO=() ; LISTING=() ; total=0 ; done_count=0 ; blocked=0 ; stale=0 ; need_sw=0 ; need_wrong=0
declare -A BLOCKED_RUNS=() STALE_REASON=()
for cell in $CELLS; do for es in $EVAL_SEEDS; do for ts in $SEEDS; do for arm in $ARMS; do
  [[ " $(arm_cells "$arm") " == *" $cell "* ]] || continue
  total=$((total + 1))
  build_job "$arm" "$ts" "$cell" "$es"
  state=$(result_state "$OUT") || { echo "ERROR: cannot check $OUT/result.json with $PY" >&2; exit 2; }
  if [[ $state == finished ]]; then done_count=$((done_count + 1)); LISTING+=("finished - $arm $ts $cell $es"); continue; fi
  if [[ $state == stale* ]]; then STALE_REASON[$OUT]=${state#stale }; fi
  if [[ $cell == sw_* ]]; then need_sw=1; fi
  if [[ $cell == *__wrong ]]; then need_wrong=1; fi
  if [[ ! -f $CKPT ]] || ! trained "$RUN_DIR"; then
    blocked=$((blocked + 1)); BLOCKED_RUNS[$RUN_DIR]=1; LISTING+=("blocked - $arm $ts $cell $es")
    if [[ $state == stale* ]]; then STALE_REASON[$OUT]+="; blocked, not re-run"; fi
    continue
  fi
  gpu=${GPU_IDS[$(( ${#TODO[@]} % ${#GPU_IDS[@]} ))]}
  TODO+=("$arm $ts $cell $es $gpu")
  if [[ $state == stale* ]]; then stale=$((stale + 1)); LISTING+=("stale $gpu $arm $ts $cell $es")
  else LISTING+=("todo $gpu $arm $ts $cell $es"); fi
done; done; done; done
echo "Phase 2 evaluation: $total jobs: $(( ${#TODO[@]} - stale )) to run, $stale stale (moved aside and re-run)," \
     "$done_count finished, $blocked blocked (training not COMPLETE or no $CKPT_NAME); P=$P GPUs [${GPU_IDS[*]}]" \
     "EVAL_ROOT=$EVAL_ROOT CKPT_ROOT=$CKPT_ROOT"
for run in "${!BLOCKED_RUNS[@]}"; do echo "  blocked: $run" ; done | sort
for out in "${!STALE_REASON[@]}"; do echo "  stale: $out (${STALE_REASON[$out]})" ; done | sort

problems=()
[[ -x $(command -v "$PY" 2>/dev/null || true) ]] || problems+=("PY not executable: $PY")
if (( need_sw )); then
  [[ -x $(command -v "$PY_XVLA" 2>/dev/null || true) ]] || problems+=("PY_XVLA not executable: $PY_XVLA")
  [[ -d $XVLA ]] || problems+=("X-VLA checkpoint directory missing: $XVLA")
fi
if (( need_wrong )) && [[ ! -f $DONORS ]]; then problems+=("donor map missing: $DONORS"); fi

if [[ $DRY_RUN == 1 ]]; then
  for job in "${LISTING[@]}"; do  # state gpu arm ts cell es; blocked jobs show the command they will run
    read -r state gpu arm ts cell es <<< "$job"
    build_job "$arm" "$ts" "$cell" "$es"
    if [[ $state == stale ]]; then state="stale: ${STALE_REASON[$OUT]}; mv to $OUT.stale.<time>, re-run"; fi
    echo "[$state] $arm train=$ts $cell eval=$es: CUDA_VISIBLE_DEVICES=$gpu $(printf '%q ' "${CMD[@]}")> $LOG 2>&1"
  done
  for problem in "${problems[@]}"; do echo "WARNING: $problem"; done
  echo "Job count: $total ($(( ${#TODO[@]} - stale )) to run, $stale stale to re-run, $done_count finished," \
       "$blocked blocked)"
  exit 0
fi
if (( ${#problems[@]} )); then printf 'ERROR: %s\n' "${problems[@]}" >&2; exit 2; fi
(( ${#TODO[@]} )) || { echo "Nothing to run."; exit 0; }
if [[ $PREFLIGHT == 1 ]]; then
  help=$("$PY" eval/eval_libero_v4_trajectory.py --help 2>&1) || { echo "$help" | tail -5 >&2; echo "ERROR: evaluator --help failed" >&2; exit 2; }
  for flag in --task-code --task-code-donors --cfg-weight --record-goal-matrix; do
    grep -qE -- "${flag}([^-a-z]|\$)" <<< "$help" || { echo "ERROR: evaluator lacks $flag (Phase 2 evaluator not installed in $ROOT)" >&2; exit 2; }
  done
fi

status=0
printf '%s\n' "${TODO[@]}" | xargs -d '\n' -P "$P" -I{} bash -c 'run_one "$1"' _ {} || status=$?
missing=0
for job in "${TODO[@]}"; do
  read -r arm ts cell es gpu <<< "$job"
  build_job "$arm" "$ts" "$cell" "$es"
  state=$(result_state "$OUT") || state='result.json check failed'
  [[ $state == finished ]] || { missing=$((missing + 1)); echo "not finished: $OUT: ${state/#none/no result.json} (log $LOG)" >&2; }
done
echo "$(date '+%F %T') Phase 2 evaluation finished: $(( ${#TODO[@]} - missing ))/${#TODO[@]} new results (xargs status $status)"
if (( status != 0 )); then echo "ERROR: at least one job failed (xargs status $status); see the logs" >&2; fi
(( missing == 0 && status == 0 ))
