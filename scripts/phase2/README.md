# Phase 2 launchers: oracle-first 2x2 factorial

These scripts implement Phase 2 of `docs/RESEARCH_PLAN_2026_12_04.md` (section 4). The model is LIBERO-Goal `ALIGNIntentionModel` with an ACI diffusion head and a transformer backbone. Every arm uses no memory.

| Arm | Checkpoint (`$CKPT_ROOT/phase2_seed<s>/...`) | Run | History (policy Mamba) | Oracle task code |
|---|---|---|---|---|
| B0 (bc) | `B/bc_no_memory` | B | | |
| B1 (history) | `B/baseline_no_memory` | B | ✓ | |
| O0 (code) | `O0/context_no_memory` | O0 | | ✓ |
| O1 (history + code) | `O1/context_no_memory` | O1 | ✓ | ✓ |

- **Oracle code.** `--use-task-text --text-encoder-type bag --text-dim 128 --task-context-bag-text --task-context-dropout 0.2`. A bag-of-words instruction embedding fills the task and execution slots. On 20% of training windows the slots are hidden, which also trains the null-code policy used by `__null` and `__cfg<w>`.
- **History input.** The history arms (B1, O1) use `--policy-temporal-mamba --policy-temporal-input plain`. Their Mamba reads a plain per-frame projection of CLS + 2×2 cells + state + time. It has the same architecture as the observer summary, but is freshly initialised and trained end to end by the action loss at the policy learning rate. The frozen, teacher-trained observer summary (task-group contrast) is not in the policy path; it is the Phase 2b side arm (`--policy-temporal-input observer_summary`, the runner default and the ctx10ns/twin setting). B0 and O0 have no Mamba, so the option does not apply to them.
- **One B run.** B0 and B1 train in one run and share initialisation: `--variants bc_no_memory baseline_no_memory --policy-temporal-mamba --policy-temporal-input plain`, and `bc_*` drops the Mamba (and its projection) by name.
- **O runs.** O0 and O1 are separate runs because `--policy-temporal-mamba` is a global flag. They use the same seed, but their initialisation is not shared weight for weight.
- **Seeds.** 3 training seeds (42 43 44): 9 runs and 12 models.

## Recipe

`train_arms.sh` holds the recipe in `RECIPE`. It is the ctx10ns/twin recipe from `context_10_cp32_head256_temp512x2_new_student/manifest.json`:

- data `data/libero_goal.h5` and cache `data/libero_goal.dinov2` (ViT-B/14)
- episode sampling with 32 supervision points
- 300 epochs, batch 32, micro-batch 2, head windows 16
- lr 3e-4, weight decay 1e-4, grad clip 1
- transformer with 4 layers and 8 heads
- diffusion with 100 steps, 4 loss repeats and clipping
- compressed_dim 32, head 256, state 64, chunk 4, history 1
- causal gripper state; selection metric `pos_mse`
- ACI fusion width 128; policy temporal width 512 with 2 layers
- observer `checkpoints/task_context_piper_384_epoch_sweep_20261125/observer_frozen.pt` and split `reports/task_context_piper_384_20261023/targets/manifest.json`. The observer still supplies the state normalisation, frame rate, split binding and DINO slot layout. With `--policy-temporal-input plain` its trained summary weights no longer reach the policy.
- **Change from ctx10ns/twin:** `--policy-temporal-input plain` for B and O1 (the plan's base). New Phase 2 numbers for B1 are therefore not directly comparable with the twin's.
- `--num-workers 0 --gpu-memory-fraction 1.0`

Two flags are pinned because the runner's current defaults differ from the reference run:

- **`--vision-backbone dinov2_vitb14`.** The runner now defaults to ViT-L/14, which does not match the cache, so the runner would refuse to start.
- **`--no-length-sorted-micro-batches`.** ctx10ns and the twin predate this option (commit 1a59f2e). Sorting would change micro-batch composition. It would save about 17% of padded steps.

To verify the recipe, run:

```bash
~/.venvs/align-ablation/bin/python scripts/phase2/check_recipe.py [--reference <ctx10ns manifest.json>] [--no-data]
```

The checker gets each arm's arguments from `PRINT_ARGV=1 train_arms.sh` (the same environment, including `EXTRA_ARGS`). It validates them with `parse_args` and compares every key with the reference manifest. Any difference not listed below makes it exit 1.

It also checks:
- the observer and split-manifest SHA-256 hashes
- the 384/44 train/validation episodes
- that the cache is ViT-B/14
- that `pool_out_dim` is 16384

Run it on each training machine before launching, with `--reference` pointing at a copy of the ctx10ns `manifest.json` on that machine (the default path exists only on the local disk). The runner's own `manifest.json` (`$CKPT_ROOT/phase2_seed<s>/<run>/manifest.json`) records `task_context_bundle_sha256`, the SHA-256 of the observer bundle each run actually loaded, so the observer can be audited later; a resume refuses a different bundle.

The current result is PASS for all 9 arm/seed combinations. The documented differences are:

- **All arms:** `output`, `seed` (43 and 44), and `variants`.
- **O0 and O1:** `use_task_text`/`use_text`, `text_encoder_type` (bag), `task_context_bag_text`, `task_context_dropout` (0.2), and `text_vocab` (24 training words).
- **O0 only:** `policy_temporal_mamba` is false. `memory_consolidation_key` is `perceptual` because `temporal` requires the Mamba. That key is memory-only, and no-memory models store `perceptual` anyway.
- **Treated as irrelevant:** memory-only keys (every arm is `*_no_memory`) and runtime-only keys (workers, threads, staging and checkpoint files). They are reported, but they do not fail the check.

## Training

Cost: about 70 s per epoch and about 6 h per 300-epoch model on one H100 (ctx10ns: 73 s per epoch at the start, 63 s at the end; peak memory 2.7 GiB). 12 models take about 72 GPU-hours.

```bash
# local (one GPU: B runs both variants in sequence, about 12 h)
GPUS=0 bash scripts/phase2/train_arms.sh
# helios / anubis: from a checkout of this branch; list that machine's GPU ids
cd <checkout> && ROOT=$PWD ACTIVATE=/mnt/bigdata/00_students/wee_ucl/ALIGN_eval_20261201/env/activate_align312.sh \
  GPUS="0 1" nohup bash scripts/phase2/train_arms.sh > phase2_train.log 2>&1 &
# all arms of a seed on one machine, e.g. SEEDS="42 43" on helios and SEEDS=44 on anubis
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ROOT` | this repository | repository root; the runner uses repository-relative paths |
| `PY` | `~/.venvs/align-ablation/bin/python` | `python` when `ACTIVATE` is set |
| `ACTIVATE` | unset | scripts sourced first |
| `CKPT_ROOT` | `checkpoints/phase2` | output root |
| `SEEDS` | `42 43 44` | training seeds |
| `ARMS` | `B O0 O1` | runs to train |
| `GPUS` | `0` | one job per listed id; an id may repeat to share a GPU (untested for speed) |
| `B_SPLIT` | auto | splits B when more than one GPU is listed |
| `CHECKPOINT_STAGING_DIR` | unset | local disk when `CKPT_ROOT` is on NFS |
| `EXTRA_ARGS` | unset | runtime overrides; `check_recipe.py` sees them |
| `DRY_RUN=1` | | prints jobs and commands only |

Logs are written next to the outputs (`phase2_seed<s>/{B,O0,O1}.log`, `B.<variant>.log`). A run with a `COMPLETE` marker is skipped. Rerunning the script resumes interrupted runs: when `manifest.json` exists it uses `--output <run> --resume [--worker-variant v]`, and the saved manifest is authoritative.

Splitting the B run (`B_SPLIT=1`) follows the runner's rules. The runner refuses a fresh start when `manifest.json` exists, so two fresh workers would race.

1. **B0 worker.** On GPU a: `run_intention_ablation.py <B recipe> --output B --worker-variant bc_no_memory`. This is a fresh run and writes `B/manifest.json`.
2. **B1 worker.** On GPU b, once that manifest exists: `run_intention_ablation.py --output B --resume --worker-variant baseline_no_memory`. The worker rebuilds `bc_no_memory` first and copies its common weights, so the initialisation matches the sequential run. It starts at epoch 1 because the variant has no directory yet.
3. **Interrupted worker.** Rerun step 2's form with that worker's own `--worker-variant`.
4. **Consolidation.** When `B/bc_no_memory/COMPLETE` and `B/baseline_no_memory/COMPLETE` exist, run `run_intention_ablation.py --output B --resume` without a worker variant. It skips both finished variants and writes `B/summary.json`, `comparison.md` and `B/COMPLETE`.

`train_arms.sh` does all four steps itself. Step 4 runs after all jobs have finished.

## Evaluation

```bash
DRY_RUN=1 bash scripts/phase2/eval_arms.sh            # job list and count
ARMS=O1 CELLS=ho_0.0 bash scripts/phase2/eval_arms.sh # gate G1 first
# helios ($R = the eval root set by activate_align312.sh; MPS daemon on GPU 0, as in the twin evaluation)
cd <checkout> && ROOT=$PWD CKPT_ROOT=<training CKPT_ROOT> P=6 \
  ACTIVATE="/mnt/bigdata/00_students/wee_ucl/ALIGN_eval_20261201/env/activate_align312.sh /mnt/bigdata/00_students/wee_ucl/ALIGN_eval_20261201/env/mps_gpu0.sh" \
  nohup bash scripts/phase2/eval_arms.sh > phase2_eval.log 2>&1 &
```

Results go to `$EVAL_ROOT/<arm>/train_seed_<s>/<cell>/eval_seed_<e>/result.json`, with the log at `.../<cell>/eval_seed_<e>.log`. The default `EVAL_ROOT` is `reports/phase2_eval`.

The common flags come from `reports/twin_eval_20261202/run_all.sh`: 44 episodes, `--max-steps 300`, `--action-horizon 1`, mujoco, and `--expert-data data/libero_goal_xvla_native.h5`.

| Cell | Protocol |
|---|---|
| `ho_<f>`, f in 0.0 0.1 0.2 0.4 | handover after an expert prefix of f, with `--task-context-mode handover`; at f = 0 there is no prefix, so the evaluator requires `dynamic` |
| `sw_<f>`, f in 0.2 0.4 | live X-VLA switching with the first turn capped at f (`--switching-schedule full --task-context-mode dynamic`); uses `PY_XVLA`, `XVLA` and `HF_HUB_CACHE` |
| `ho_<f>__wrong`, f in 0.0 0.2 | O arms only: `--task-code wrong --task-code-donors configs/phase2/wrong_task_donors.json` |
| `ho_<f>__null`, f in 0.0 0.2 | O arms only: `--task-code null` |
| `ho_<f>__cfg<w>`, f in 0.0 0.2, w in 2 3 | O arms only: `--cfg-weight w` (w = 1 is the plain cell) |

`--record-goal-matrix` is added to every O-arm cell and to every B-arm handover cell.

| Arm | Cells | Jobs (3 train x 3 eval seeds) |
|---|---|---|
| B0, B1 | 6 each | 54 each |
| O0, O1 | 14 each | 126 each |
| **Total** | | **360** (72 switching) |

- **Cost.** The twin evaluation ran 12 jobs in 32 min on helios at P = 6, about 2.7 min per job. So 360 jobs take about 16 h plus the longer f = 0 rollouts: 1 to 2 days, as the plan says.
- **Skipping, stale jobs and blocking.** A job is finished, and skipped, only if its `result.json` parses as JSON, has `evaluation_complete` true, and has `requested_episodes` and `n_evaluated_episodes` equal to `N_EPISODES`. A job with any other `result.json` is stale: right before its re-run, its out-dir and log are moved aside to `<out-dir>.stale.<time>` and `<out-dir>.stale.<time>.log` (never deleted; `analyze.py` does not use them and lists them under ignored paths). A job with no `result.json` is re-run in place. Jobs whose training has no `COMPLETE` marker are reported as blocked and not run (`REQUIRE_COMPLETE=0` overrides this). `DRY_RUN=1` prints the finished / to run / stale / blocked counts and each stale job's reason.
- **Exit status.** Non-zero if any job failed (xargs status) or any job that was run has no finished `result.json` afterwards. The evaluator writes `result.json` atomically (temporary file, then rename), so a killed job never leaves a truncated one.
- **Preflight.** It checks that the evaluator has `--task-code`, `--task-code-donors`, `--cfg-weight` and `--record-goal-matrix`.
- **Filters.** `ARMS`, `CELLS`, `SEEDS`, `EVAL_SEEDS`, `GPUS` (round-robin) and `P`.

## Analysis

When the evaluation has finished (or at any point, for a partial report), run:

```bash
~/.venvs/align-ablation/bin/python scripts/phase2/analyze.py --eval-root reports/phase2_eval --out reports/phase2_eval/analysis --train-seeds 42 43 44 --eval-seeds 42 43 44
```

It reads only the raw `result.json` files and writes two files to `--out`:

- **`tables.md`.** In order:
  - data completeness: every expected run that is absent, failed, unreadable or does not hold 44 episodes
  - gate G1 with its verdict
  - success by arm and cell (correct code), with bootstrap 95% CIs
  - paired contrasts in percentage points
  - the family breakdown
  - steering under the wrong code (donor goal reached, from the goal matrix)
  - CFG success against w
  - null code against the no-code baselines
  - per-training-seed successes per 44 and IQM
- **`stats.json`.** The same numbers in machine-readable form: `completeness`, `missing`, `warnings`, `policy_ineligible`, `gate_G1`, `levels`, `families`, `contrasts`, `contrasts_by_family`, `steering`, `cfg` and `null`, plus the method, the donor map and its SHA-256, and the episode-to-task list.

Families: bowl = the three put-the-bowl-on tasks (plate, stove, top of the cabinet; 15 episodes), wine = both wine-bottle tasks (9), drawer = open the middle drawer and open the top drawer and put the bowl inside (8), others = push the plate, the cream cheese and turn on the stove (12). G1 is judged on the 15-episode bowl family.

Missing data are never dropped silently. Every statistic that touches an incomplete cell is flagged partial. The G1 verdict reads `PROVISIONAL PASS` or `PROVISIONAL FAIL` when there are fewer than 3 training seeds or the data are partial. Passing `--train-seeds` and `--eval-seeds` makes a missing seed show up as missing data rather than shrinking the expected layout.

## Selection rule, gate and caveat

- **Selection.** `CKPT_NAME=intention_best.pt` (the default) is the epoch with the lowest validation `pos_mse` within the fixed 300-epoch budget. This is the rule the twin/ctx10ns evaluations used, and it is a fixed rule under Phase 0 item 3. `training_last.pt` (epoch 300) is the other permitted choice. Choose one before looking at success rates and do not switch afterwards. `--save-all-checkpoints` is off, so no other checkpoints exist.
- **Gate G1.** O1 with the correct code at f = 0 (cell `ho_0.0`, over all training and evaluation seeds) must reach at least 70% overall and at least 80% on the bowl family. The bowl family is put the bowl on the plate, put the bowl on the stove and put the bowl on top of the cabinet: 15 of the 44 episodes (5 each). It is not the four-task bowl cycle of the donor map: open the top drawer and put the bowl inside belongs to the drawer family. If G1 fails, the problem is motor competence and intent work waits.
- **Caveat.** The 44 development episodes are still both the selection set and the test set. They are the 44 validation episodes behind `pos_mse` and also the 44 episodes the evaluator rolls out. This holds until the Phase 0 held-out set (official initial states) exists. Evaluation seeds are near-replicates, so the effective n is 44.

## Known deviations from the plan

1. **Resolved: the history input is plain.** Decided 2026-12-04: B1's and O1's Mamba reads the plain trained projection (`--policy-temporal-input plain`), as the plan's base requires. The frozen teacher summary is reserved for the Phase 2b side arm. `check_recipe.py` fails if a history arm reads the observer summary. The remaining link to the observer is non-learned: the state mean/std normalisation and the frame-rate constant used for the time feature.
2. **Initialisation is only partly matched.**
   - B0 and B1 share initialisation inside the B run.
   - O0's head initialisation happens to equal B0's for the same seed.
   - O1's initialisation does not equal B1's, because B1 inherits bc's same-shape tensors.

   This adds initialisation variance to O1 - B1. The seed-level bootstrap absorbs it.
3. **`ho_0.0` cells use `--task-context-mode dynamic`.** The evaluator rejects handover at switch step 0. For these arms, the result is the same as a step-0 snapshot.
4. **GPU rollouts are not bit-reproducible from run to run.** This predates Phase 2: the CUDA kernels are nondeterministic. Paired comparisons are therefore paired by initial state, not by trajectory.
