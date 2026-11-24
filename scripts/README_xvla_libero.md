# XVLA LIBERO through ALIGN's simulator evaluator

## Native XVLA control on the same 44 cases

Use `eval/eval_xvla_libero_native.py` for the author client's native absolute
OSC control, full 30-action chunks, 10 delta-mode settling steps, and previous
chunk target as proprioception. The Goal limit is 800 policy steps, excluding
settling. There is no expert prefix, delta conversion, or action ensembling.
The default episode file is the same 44-case held-out list used in ALIGN.

From `/home/whinnoy/ALIGN`:

```bash
export PYTHONPATH=/home/whinnoy/.local/share/align/LIBERO
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HUB_CACHE=/media/whinnoy/Extreme-Linux/huggingface/hub

.venv-xvla-eval/bin/python eval/eval_xvla_libero_native.py \
  --checkpoint "$HF_HUB_CACHE/models--lerobot--xvla-libero/snapshots/12e8783e996944f5c97e490d37d4c145484ed70a" \
  --hf-cache-dir "$HF_HUB_CACHE" \
  --data data/libero_goal.h5 \
  --val-episodes checkpoints/piper_v4_ablation_val_episodes.txt \
  --reference-results checkpoints/xvla/1000/xvla.mujoco_eval_0.0_val.json \
  --device cuda --dtype bfloat16 \
  --out-dir eval/libero_results/xvla_native_goal_44
```

`--reference-results` checks the complete episode/task selection and reuses its
recorded per-episode seeds. Without it, the evaluator derives the same seeds
from `--seed 42` and each episode key. Add `--validate-only` to check selection
without loading weights or starting a simulator; add `--n-episodes 1
--max-steps 31` and a separate output directory for an integration smoke test.
`--save-video` optionally writes both camera views.

The HDF5 currently has no demonstration simulator initial states. These are
the same 44 episode/task labels and seeded reset procedure, **not the original
demonstration states or the official benchmark's fixed states**. Settling also
changes the pose at which the policy starts relative to the old evaluator.
The script saves the pre-settling states to `initial_states.npz`; subsequent
runs can pass `--initial-states <that-file>` to pair their resets explicitly.
It uses an embedded HDF `initial_sim_state` when available, unless overridden
by the supplied NPZ. Exact historical states cannot be recovered from seeds
alone across different simulator versions or reset implementations.

The default `--proprio-mode author` follows the released author client's
previous-chunk-final-target convention. Use `--proprio-mode measured` for the
LeRobot port's current measured-pose convention; record this as a separate
experiment. Native action execution and complete chunks apply to both modes.

Outputs include an atomically updated `xvla_native_eval.json`, total and per-task
success counts, reset states, and each episode's raw EE6D chunks, executed
absolute commands and measured pre-action positions in NPZ files. Success uses
LIBERO's task predicate, never timeout alone. Completed episode results remain
available if a later episode fails. Existing result directories are protected
from overwriting; use a new `--out-dir` for each run.

## X-VLA rollouts as an expert-prefix dataset

`tools/record_xvla_expert_dataset.py` turns successful native rollouts into an
ALIGN-schema HDF5 that the evaluator can use as the expert prefix. No model is
loaded: each rollout is rebuilt from its saved pre-settling state and executed
absolute commands. With several `--native-results` directories, each episode
uses the first successful rollout in that order.

The current dataset has all 44 episodes: 43 from the main native evaluation
(`eval/libero_results/xvla_native_goal_44`) and `ep_000318` from a re-run on the
same pinned scene. That episode timed out with the original sampling seed 42
(again on re-run), and succeeded with sampling seeds 43-47
(`reports/xvla_ep318_rerun_20261129`); seed 43 is used. Because that episode was
retried until it succeeded, the dataset is a set of successful demonstrations,
not a success-rate sample; X-VLA's evaluated success rate remains 43/44.

```bash
export PYTHONPATH=/home/whinnoy/.local/share/align/LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
/home/whinnoy/.venvs/align-ablation/bin/python tools/record_xvla_expert_dataset.py \
  --native-results eval/libero_results/xvla_native_goal_44 reports/xvla_ep318_rerun_20261129/seed_43 \
  --out /media/whinnoy/Extreme-Linux/ALIGN_data/expert_datasets/libero_goal_xvla_native_44.h5 \
  --episode-list reports/xvla_expert_dataset_20261129/with_ep318/episodes.txt \
  --report reports/xvla_expert_dataset_20261129/with_ep318/recording_report.json
```

`data/libero_goal_xvla_native.h5` links to this 44-episode file. The earlier
43-episode file (`expert_datasets/libero_goal_xvla_native.h5`, reports in
`reports/xvla_expert_dataset_20261129/`) is kept unchanged.

Recording contract:

- X-VLA commands absolute OSC goals. In the recorded episodes, 303 of 4,481
  steps (6.8%) would need a delta beyond the controller's input range (15% of
  all native steps, counting the failed 800-step episode), so actions are stored as executed absolute
  commands, `[x, y, z, rx, ry, rz]` world frame, axis-angle, with the gripper in
  ALIGN's 0=closed/1=open convention. `meta/action_space` is `absolute_osc`
  (`eval/expert_dataset.py`). `actions_delta_equivalent` holds the unclipped
  delta command for the same goal as a reference; it is not replayable.
- Pass 1 reproduces the evaluated rollout in the native reset path (same success
  step, measured pre-action positions within 2 mm; observed about 0.56 mm).
- Pass 2 records frames, poses and actions from the evaluator's own reset path
  (`env.reset()`, then restoring the post-settling `initial_sim_state`). That
  restore is not bit-identical to the native run (up to about 1.6 cm), so the
  recorded trajectory is the open-loop replay of X-VLA's commands from that
  state, holding the final goal for up to 50 steps if it finishes late. An
  episode that no longer succeeds is dropped and listed in the report.
- `initial_sim_state` is the post-settling state, so every evaluator seed starts
  from the same scene. Replays are bit-exact only with `--seed 42` (the
  recording seed); the seed still affects the environment's prior reset, and
  with `--seed 43` all 43 replays still pass (mean EEF error at most 2.9 mm)
  but 12 finish a step or so off. Demonstration lengths are X-VLA's step counts,
  so `--switch-at` handover steps differ from the original demonstrations.
- Episode lengths, divergences and hold steps are stored as group attributes and
  in the JSON report.

Recorded 2026-11-29 (44-episode file): none dropped; the 43 shared episodes are
identical to the earlier 43-episode file. The evaluator `--replay-only` check
with the standard 44-episode list passes 44/44 (max mean EEF error 1.1e-8 m,
success on the recorded final step); see
`reports/xvla_expert_dataset_20261129/with_ep318/`. Earlier 43-episode figures:
43 episodes, none dropped. Native-path reproduction is
within 0.66 mm. Evaluator-path trajectories differ from the native run by up to
4.2 cm (12 episodes over 5 mm), and 8 episodes needed 1-4 held-goal steps.
The evaluator's `--replay-only` check on all 43 passes (max mean EEF error
1.1e-8 m, success on the recorded final step);
see `reports/xvla_expert_dataset_20261129/`.

Use it with the base dataset, which still defines episode selection and the
checkpoint's protected split:

```bash
python eval/eval_libero_v4_trajectory.py --checkpoint <ckpt> \
  --data data/libero_goal.h5 \
  --expert-data data/libero_goal_xvla_native.h5 \
  --val-episodes checkpoints/piper_v4_ablation_val_episodes.txt \
  --switch-at 0.4 ...
```

With `absolute_osc` expert data the evaluator replays and executes expert steps
with the absolute controller and switches to delta control at the handover step,
before the policy's first action. It requires `--physics-backend mujoco`,
rejects `--initial-states` and expert noise above 1e-4 (units are metres and
radians), and records the expert file's path, SHA-256 and provenance in the
result protocol. Delta datasets behave exactly as before.

## Shared ALIGN rollout protocol

Use `lerobot/xvla-libero` as a policy backend in
`eval/eval_libero_v4_trajectory.py`. ALIGN remains the default backend.
Both backends share task matching, HDF5 episode selection, per-episode reset
seeds, control frequency, rollout limit, action horizon, temporal ensembling,
expert-prefix handover, videos, timing and success reporting.

## Runtime

The tested optional runtime is `.venv-xvla-eval`, with LeRobot 0.6.1 and
Transformers 5.5.4. Existing training packages are unchanged. It reuses CUDA
PyTorch and the simulator packages from the existing align-ablation environment.
To recreate this layout from the repository root:

```bash
/home/whinnoy/.venvs/align-ablation/bin/python -m venv --system-site-packages .venv-xvla-eval
.venv-xvla-eval/bin/python - <<'PY'
import pathlib, site
(pathlib.Path(site.getsitepackages()[0]) / 'align_simulator_dependencies.pth').write_text(
    '/home/whinnoy/.venvs/align-ablation/lib/python3.12/site-packages\n')
PY
.venv-xvla-eval/bin/python -m pip install -r scripts/requirements_xvla_eval.txt
```

## Model cache and command

The downloaded checkpoint is in the standard HF cache:

`/media/whinnoy/Extreme-Linux/huggingface/hub/models--lerobot--xvla-libero`

Pinned model revision: `12e8783e996944f5c97e490d37d4c145484ed70a`.
The adapter accepts that cache directory, a specific snapshot directory, or a
Hub repo ID. A cache directory with no main ref is accepted when it contains
exactly one snapshot. Snapshot paths provide the strongest reproducibility. BART tokenizer
files are cached separately on the same drive; no BART model weights are needed.

```bash
export PYTHONPATH=/home/whinnoy/.local/share/align/LIBERO
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HUB_CACHE=/media/whinnoy/Extreme-Linux/huggingface/hub

.venv-xvla-eval/bin/python eval/eval_libero_v4_trajectory.py \
  --policy-type xvla \
  --checkpoint "$HF_HUB_CACHE/models--lerobot--xvla-libero/snapshots/12e8783e996944f5c97e490d37d4c145484ed70a" \
  --hf-cache-dir "$HF_HUB_CACHE" \
  --xvla-tokenizer "$HF_HUB_CACHE/models--facebook--bart-large/snapshots/cb48c1365bd826bd521f650dc2e0940aee54720c" \
  --data data/libero_goal.h5 \
  --device cuda --xvla-dtype bfloat16 \
  --n-episodes 1 --seed 42 --max-steps 300 \
  --switch-at 0 --alpha 1 --action-horizon 1 \
  --out-dir eval/libero_results/xvla_goal
```

For the same held-out comparison, add `--val-episodes <episode-key-file>` and
`--n-episodes 44`, using the same episode file and reset options as the ALIGN run.
Use `--no-video --no-plot` for faster evaluation. To run on CPU, use
`--device cpu --xvla-dtype float32`. Native sampling uses 10 flow steps;
`--xvla-denoising-steps` is an explicit experimental override. The native model
predicts 30 actions; the shared evaluator executes only the configured horizon
before making a fresh prediction. `--action-horizon 1` matches ALIGN's usual
comparison setting; native XVLA's longer chunk execution is a separate experiment.

## Verified policy contracts

- Native XVLA LIBERO proprioception is 20-D: current XYZ, the first two rotation
  matrix columns concatenated, zero gripper, and ten inactive-arm zeros. This
  follows the policy-specific XVLA environment processor. The checkpoint's 8-D
  `input_features` metadata is legacy; the generic LeRobot 8-D LIBERO state and
  the Piper adapter are different contracts.
- Raw simulator agentview is flipped in both H/W; wrist stays unflipped. Inputs
  receive ImageNet normalization. The missing third view is padded and masked by
  XVLAPolicy. The shared evaluator's display flips do not change native policy
  preprocessing.
- Saved checkpoint tokenizer settings are used: BART, right padding, length 50.
  Saved domain ID is 3. State/action normalization is identity. Unsupported
  normalization/configurations fail instead of silently applying another policy's
  conventions.
- Native actions are absolute XYZ + rotation-6D + close probability for the active
  arm, plus inactive-arm outputs. Rotation-6D uses consecutive columns, unlike the
  Piper branch's interleaved convention. Absolute targets stay in the shared
  horizon/ensemble queue. At execution, convert against the current actual pose,
  invert the live OSC controller's scaling, and respect its input limits. This
  keeps the same delta controller as ALIGN. Inactive-arm outputs are unused.
- XVLA close probability is converted to ALIGN's 0=closed, 1=open convention;
  the shared loop then performs the single simulator +/-1 conversion. Each episode
  resets the policy's queues and cached instruction tokens.

Result JSONs are written in `--out-dir` (never inside the model cache) and include
checkpoint revision, package versions, native contracts, precision, sampling
steps, and all evaluation arguments. The same evaluator still uses seeded random
resets rather than official LIBERO fixed initial states; compare both policies
under identical settings and describe this protocol explicitly. The pretrained
model's training data may overlap LIBERO tasks/demonstrations, so this is a
pretrained baseline rather than a matched-data ablation.

Sources:
- https://huggingface.co/lerobot/xvla-libero
- https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/xvla/processor_xvla.py
- https://github.com/2toinf/X-VLA/blob/main/evaluation/libero/libero_client.py

## Verification on this machine (2026-10-16)

- Downloaded all six model repository files; weights are 3,519,073,692 bytes and
  contain 903 safetensors entries. Real weights load strictly through LeRobot.
- 37 tests passed, covering camera/pose conversion, controller scaling, rotation
  column layout, gripper polarity, queue execution against the current pose,
  cache-root resolution, headless cleanup, and existing ALIGN inference contracts.
- Real CPU/FP32 LIBERO smoke test completed with offline Hub access, one episode,
  three simulator steps, horizon two, two native 30-action predictions, an expert
  replay, three-panel MP4, JSON output, and clean exit. This checks integration;
  three steps do not measure task success. GPU inference was not exercised because
  other jobs left only about 1.9 GiB free.
- Artifacts: `reports/xvla_libero_adapter_2026_10_16/cpu_smoke_final/` and
  `reports/xvla_libero_adapter_2026_10_16/download_manifest.json`.

## Train an X-VLA action transformer on the ALIGN Goal split

Use the canonical ALIGN split with 384 training episodes and 44 held-out
episodes. The trainer loads only the Florence-2 weights from the encoder source,
freezes that entire module, and initializes a fresh action transformer and soft
prompts. With the LIBERO checkpoint as the encoder source, the frozen encoder may
already have seen LIBERO data.

```bash
.venv-xvla-eval/bin/python scripts/train_xvla_libero.py \
  --encoder-source /path/to/local/xvla-libero/snapshot \
  --tokenizer /path/to/local/bart-large/snapshot \
  --output runs/xvla_goal --epochs 100 --batch-size 4 --chunk-size 4
```

Training uses the two recorded RGB views and the first recorded instruction.
EE6D chunks use the measured pose at frame t+1 as the target for each command at
frame t, with the recorded gripper command converted to X-VLA polarity. The
loader includes only complete chunks within each episode. The held-out episodes
select the best checkpoint by mean validation loss. Point the LIBERO X-VLA
evaluator at the output directory's `best/` subdirectory.

For a smoke test, append `--max-batches 1` and set `--epochs 1 --batch-size 1`.
