# Sequential intention/memory ablations

For `data/libero_goal.h5`, this ablation runner defaults to the exact Piper
384 training and 44 held-out episodes saved in
`configs/splits/libero_goal_piper_384_44.json`, regardless of seed or
`--validation-fraction`. Context-token variants also default to the matching
pretrained target manifest when an observer checkpoint is supplied. This split
default applies to the ablation and context-token paths.

Pretrained task-context policy variants are also available. See the
[context-policy integration guide](../tools/README_task_context_policy.md) for
the protected pretraining split, new ablation arms, and checkpoint/rollout path.
`--variants context_no_memory context_history --plain-history-size 4` compares
current-observation context conditioning against context tokens plus an ordered
four-frame visual/state window at the action head. Supply the observer checkpoint
and protected split manifest as described in that guide. The context encoder
still observes the full causal episode; `context_history` adds no memory bank.

`run_intention_ablation.py` trains these four models **in sequence**, finishing
all epochs of each before starting the next:

1. No intention tokens, no memory.
2. Intention tokens, no memory.
3. No intention tokens, memory enabled.
4. Intention tokens and memory enabled.

All models receive the same CLI arguments. Only the intention/memory flags
change. Shared parameters start from identical initial weights; the episode
split, training supervision schedule, batch order and validation RNG seeds also match.
Disabled-intention models omit the Mamba encoder entirely. Memory-only models
still retrieve perceptual/state information.

Run from the ALIGN repository using a Python environment with CUDA PyTorch,
`mamba_ssm`, h5py and the project dependencies installed:

```bash
python scripts/run_intention_ablation.py \
  --data data/libero_goal.h5 \
  --cache data/libero_goal.dinov2 \
  --output checkpoints/ablation_goal_sequential \
  --epochs 80 \
  --batch-size 2 \
  --history-size 1 \
  --segment-length 20 \
  --chunk-size 8 \
  --head-type diffusion \
  --lr 1e-4
```

Use the spatial `.h5`/`.dinov2` paths to evaluate LIBERO Spatial instead.
The default cameras are `image wrist_image`; `--cameras` must match the cache's
camera order. The cache must contain 256 patches and one CLS token per camera,
each with width 768. Frozen raw-image vision stays on CPU during cached training.

Run `python scripts/run_intention_ablation.py --help` for every argument.

| Shared setting | Argument | Default |
|---|---|---:|
| Epochs per model | `--epochs` | 80 |
| Batch size | `--batch-size` | 2 |
| Optimizer updates per epoch (legacy manifests: micro-batches) | `--max-steps` | 0: full loader |
| Length-sort micro-batches inside each accumulation group and validation | `--length-sorted-micro-batches` | on (legacy resumes: off) |
| Observation window / initial warmup | `--history-size` | 1 |
| Training segment length | `--segment-length` | 20 |
| Action chunk length | `--chunk-size` | 8 |
| Action head | `--head-type` | diffusion |
| Learning rate | `--lr` | 0.0001 |
| Weight decay | `--weight-decay` | 0.0001 |
| Gradient norm clipping; 0 disables | `--grad-clip` | 1 |
| State embedding width | `--state-dim` | 64 |
| Compressed patch width | `--compressed-dim` | 4 |
| Action head width | `--head-d-model` | 64 |
| Legacy Mamba hidden projection width | `--mamba-output-dim` | 128 |
| Mamba state / convolution / expansion | `--mamba-d-state`, `--mamba-d-conv`, `--mamba-expand` | 16 / 4 / 2 |
| Tokens in intention-enabled variants | `--num-intent-tokens` | 1 |
| Intent embedding width | `--intent-dim` | 128 |
| Memory capacity | `--memory-bank-len` | 16 |
| Gripper loss weight | `--gripper-loss-weight` | 1.0 |
| Predicted gripper accuracy cutoff | `--gripper-threshold` | 0.5 for binary 0/1 |
| Validation fraction per task | `--validation-fraction` | 0.1 |
| Random seed | `--seed` | 42 |
| Per-process CUDA allocator fraction | `--gpu-memory-fraction` | 0.40 |
| CPU threads | `--cpu-threads` | 2 |

History size 1 gives the action head the current observation. Mamba retains
causal context across every observation in the episode. The default
`--temporal-sampling episode` resets memory and Mamba between episodes, retains
all intervening observations, and samples `--supervision-points 16` deterministic
action-loss anchors per episode. Targets are contiguous future action chunks.
`--temporal-sampling crop` restores the bounded segment protocol;
`--segment-length` controls that mode. Validation uses the same sampling mode
with fixed anchors. The default runs all batches. Select `flow_matching` to run the same four comparisons with that
head. Training and validation both apply the configured gripper loss weight.

Each variant gets its own configuration, epoch metrics, best checkpoint and
latest model/optimizer recovery checkpoint. The output root stores the shared
manifest and combined `comparison.md`/`summary.json`. Existing outputs are
protected against accidental overwrite. `--resume` automatically loads the saved
arguments from the output root's `manifest.json` before validating the configuration:

```bash
python scripts/run_intention_ablation.py \
  --output checkpoints/ablation_goal_sequential --resume

# Extend to 200 total epochs, preserving the saved model and training settings.
python scripts/run_intention_ablation.py \
  --output checkpoints/ablation_goal_sequential --resume --epochs 200
```

Omitting `--epochs` retains the saved target. Explicit permitted runtime options
(for example `--num-workers`, `--micro-batch-size`, and `--gpu-memory-fraction`)
override their saved values. Existing architecture/data compatibility checks still
reject changes to the experiment. Completed variants are skipped. To resume only
one variant, add `--worker-variant NAME`, or pass its subdirectory as `--output`;
the latter loads the common parent manifest and selects that variant automatically.
The parent manifest is required because per-variant `config.json` contains derived
settings that cannot safely replace the common run configuration.

Manifests record `max_steps_unit`. New runs count `--max-steps` in optimizer
steps (the loader advances `--max-steps` x `batch_size / micro_batch_size`
micro-batches); manifests without the key keep counting micro-batches on resume. `--length-sorted-micro-batches` keeps each
accumulation group's episodes and only orders them by length before splitting (no
change when the micro-batch is the whole batch), and orders validation by (length, index). It is fixed per run: legacy manifests resume
without it, and `--evaluate-existing` uses the same validation order. A resume also
rejects a changed episode split or cached feature width.

Attempts lacking an optimizer checkpoint are archived and restarted rather than
pretending to resume exactly. Missing or unreadable manifests fail before training.

To recover an OOM caused by flattened visual memory, patch retrieval can be
enabled in the same run:

```bash
python scripts/run_intention_ablation.py \
  --output checkpoints/YOUR_RUN --resume --memory-patch-retrieval
```

Completed non-memory variants remain completed. If the failed memory attempt has
no recovery checkpoint, it restarts with patch retrieval. If a memory checkpoint
exists, training continues at its next epoch with compatible policy/encoder,
state-stream memory, and cognitive-stream memory weights retained. Changed perceptual-memory
retrieval/gating projections are freshly initialized, the optimizer starts with
fresh moments, and best-checkpoint selection restarts for the new architecture.
This is an architecture migration, not an exact optimizer continuation.

The old checkpoint files are preserved as hard links in timestamped
`memory_patch_before_*` directories beside their originals (including checkpoint
staging). Old config/metrics and migration metadata are retained as well. Saved
configs record `memory_patch_migration`, and later ordinary resumes keep the new
flag and restore the new optimizer normally. Other architecture checks remain
enforced. A completed memory checkpoint is skipped unless `--epochs` is increased
to give the new architecture more training epochs.

For a smoke run, add `--epochs 1 --max-steps 1` and use a new output directory.
For the four-model sequential workflow, leave `--variants` and
`--worker-variant` unset. Those options are retained for selected-model and
parallel-worker workflows.

### Checkpoints on shared storage

When the output directory is on NFS, add:

```bash
--checkpoint-staging-dir /path/on/local-ssd/align-checkpoints
```

Checkpoint files are completed on fast local storage, then mirrored to the
original output directory in a background thread. The mirror reads immutable
files; training can continue without changing its snapshot. It coalesces pending
`training_last.pt` and best-model generations if the network is slower than
training, keeping the newest selected state. Explicit per-epoch archives are
never discarded and apply backpressure when their queue fills. The previous NFS
file stays valid until the new copy is complete and atomically renamed.

Model tensors are copied to CPU once per epoch and shared by local best/archive/
recovery saves. All saves omit reconstructible frozen vision weights. Optimizer
state and tensor dtypes are preserved. Resume checks both local and output
checkpoints and selects the highest saved epoch, loading through CPU/mmap rather
than temporarily allocating the full checkpoint on CUDA. Summary metadata alone
does not mark a variant complete.

The staging location is a runtime setting and can be added when resuming an
existing run. Keep all model, split and optimizer arguments unchanged. Reserve
space for the current local checkpoint, an active mirror, and a new generation;
best-model files add to that requirement. Disk exhaustion or mirror errors stop
the run visibly while preserving previously completed files.

On Helios the large existing flat-memory checkpoint needs more space than the
free local SSD provides. `/dev/shm/wee_ucl-align-checkpoints` can be used while
RAM capacity permits, but it is memory-backed storage: it survives a process
restart, not a host reboot. Until a background copy finishes, NFS recovery may
lag behind the newest local epoch. Normal completion waits for final mirroring.
`checkpoint_io` in epoch metrics reports local staging, pending files, and the
last successfully mirrored epochs. `checkpoint_save_s` measures foreground
snapshot/local-save time; it does not claim the NFS copy is already finished.

The existing synchronous save behavior remains available by omitting this flag.

### Patch-memory full training on Helios

The tested source snapshot is at
`/data/wee_ucl/align-fast-checkpoint-20261018-v2/code`. From that directory,
the following starts a new no-text intention/memory diffusion run. Checkpoints
and their staging directory stay on local SSD; inputs remain on NFS.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/wee_ucl/miniconda3/envs/align/bin/python scripts/run_intention_ablation.py \
  --data /mnt/bigdata/00_students/wee_ucl/ALIGN/data/libero_goal.h5 \
  --cache /mnt/bigdata/00_students/wee_ucl/ALIGN/data/libero_goal.dinov2 \
  --output /data/wee_ucl/align-runs/goal_patch_memory_c32_200ep \
  --checkpoint-staging-dir /data/wee_ucl/align-checkpoint-staging \
  --variants intent_memory \
  --visual-context-mode multiscale --memory-intent-query \
  --memory-retrieval-depth 2 --memory-bank-len 16 \
  --compressed-dim 32 --num-intent-tokens 1 \
  --history-size 1 --chunk-size 8 \
  --temporal-sampling episode --supervision-points 16 \
  --head-type diffusion --epochs 200 --max-steps 0 --max-val-batches 0 \
  --batch-size 32 --micro-batch-size 2 --num-workers 2 --prefetch-factor 1 \
  --lr 0.0002 --gripper-state-source causal --gripper-loss-weight 1.0 \
  --gpu-memory-fraction 0.95 --profile-data-stages
```

This uses full episodes with ordered intention/memory accumulation and 16
supervised action anchors per training episode, plus all 44 held-out episodes.
Repeat with `--resume` to continue to the same or a larger total epoch target.
The successful checkpoint/resume smoke test used 20-frame crops and one batch
per phase; full-episode throughput and policy quality are not yet established.
See [measured checkpoint test](../reports/helios_fast_checkpoint_test_2026_10_18.md).

### Sampling, gripper, and saved-head diagnostics

Action chunk length is independent of denoising steps. Diffusion and flow
validation use the head's default 10 solver steps, matching deployment. Fresh
diffusion heads use a normalized cosine schedule with a positive terminal
signal and train on noisy indices 1..100 by default (`--diffusion-train-steps 100`).
`--diffusion-loss-repeats 4` draws independent noise/timestep samples per
condition. `--diffusion-clip-sample` clips predicted clean actions to normalized
motion bounds and the binary gripper range. The denoiser and DDIM inversion use FP32 even under outer BF16 autocast.
Legacy checkpoints keep their original
buffers; sampling skips their singular zero-signal endpoint.

New training gives gripper the same loss weight as each motion dimension,
rather than 0.01. To resume the old 80-epoch experiment, explicitly use
`--gripper-loss-weight 0.01` so its saved configuration remains consistent.
For binary LIBERO actions, both validation and simulator execution use cutoff
0.5. Simulator feedback carries the last **executed binary command** in dataset
units, while pose action scaling applies to the first six dimensions.

Measure dependence of existing diffusion checkpoints without changing weights:

```bash
python scripts/probe_condition_dependence.py \
  --run checkpoints/ablation_libero_goal_h1_e80_20261008 \
  --output checkpoints/condition_dependence
```

This uses all held-out episodes, fixed validation crops, matched noise draws,
and cross-task shuffles. It compares final-head intention zeroing/shuffling,
whole-memory bypass, and bank-content shuffling, restoring each episode's real
memory after interventions. Zeroed visual/state controls and an identical-input
control help interpret the result. Dependence does not establish policy benefit.

### Episodic memory and policy selection

New runs use `--memory-mode episodic`, detached raw writes, and timestamp age
encoding on retrieval keys. `--memory-write-fused` and
`--no-memory-detach-writes` expose controlled write-policy comparisons.
`--memory-patch-retrieval` preserves spatial tokens;
`--visual-token-attention` adds a residual visual cross-attention path in the
diffusion/flow U-Net. These architecture options default off and require
matched ablations. Legacy checkpoints load with their original contracts.

Use `--warm-start EXISTING_RUN` for exploratory adaptation; matching weights
are copied but the diffusion schedule is fresh. Different variant warm starts
do not give a controlled cross-model comparison. Within-model memory
interventions remain paired. Add `--episode-anchors` to the condition probe
for beginning/middle/end diagnostics on full-episode runs.

Training checkpoint selection by position error is provisional. Add
`--keep-epoch-checkpoints`, then use `scripts/select_policy_checkpoint.py`
with immutable `--candidates`, a shared `--episodes` file, and
`--interventions normal bypass empty`. It selects by simulator success. Use
independent episodes/seeds for final reporting, and keep task and action
protocols identical between candidates.

`--observation-dropout-prob` is an optional training-only missing-camera
experiment (default 0). Visibility masks are deterministic per episode/epoch
and shared across variants; targets stay unchanged and validation stays fully
observed. Hidden cameras contribute neither current CLS tokens nor encoded
patches. Use `--visual-occlusion` in the condition probe for paired current-view
latent dropout with correct, shuffled and bypassed history. Report these
partial-observation diagnostics separately from unmodified simulator success.

`--drop-state-with-all-views` extends that experiment to complete observation
packet loss. Current state features are then unavailable along with the cameras;
completely missing packets are excluded from bank writes. Streaming
`encode_step`/`IntentionStream.observe` accept the corresponding camera/state
availability masks and preserve physical observation indices across outages.

`--memory-context-only` is an opt-in experiment: the retrieved branch uses historical attention output in its FFN and residual, with current features preserved separately by the fusion gate. Existing checkpoints default to the original query-residual branch. Its LIBERO policy benefit is not established; compare correct and cross-task shuffled histories before adopting it.

`--memory-patch-temporal` is a second opt-in experiment requiring `--memory-patch-retrieval`: each fixed camera/grid slot retrieves across its own past frames. This avoids global averaging over all historical patches in the four-channel pilot representation and reduces attention score size from N²L to NL. It restricts spatial search; deployment benefit must be measured rather than assumed. `probe_memory_retrieval.py` measures stored, attention, retrieved, and gated history differences before the head.

`--memory-value-preserving` is an opt-in warm-start compatibility experiment: learn historical attention selection using Q/K projections, but return a weighted combination of raw encoded bank values. The historical value projection, output projection, FFN, and output normalization are bypassed; unused downstream layers are frozen. It replaces `--memory-context-only` and requires `--memory-patch-temporal` when patch retrieval is enabled. Existing checkpoint defaults remain unchanged. Controlled diffusion recall required 4,000 updates to pass the 95% threshold; real-data usefulness is tested separately.

`--use-task-text --text-dim 128` is an explicit-goal ablation for the cached
diffusion/flow trainer. It uses the first recorded instruction in each episode's
`texts` field, a trainable word-average encoder with vocabulary built only from
training episodes, and a zero-initialized projection added to the generative
head's condition. The same instruction is supplied once per simulator episode
by the synchronous and async V4 evaluators; `--task-text` overrides it for a
controlled rollout. This encoder is task-specific and is **not** pretrained
CLIP or an unseen-language generalization test. The run does not mask text;
compare it with the original no-text checkpoint and test wrong-task text to
establish that the head actually uses the instruction.

### Gripper state and transition supervision

New runs default to `--gripper-state-source causal`: use measured gripper
observations when available, otherwise the **previous** executed action command.
The first frame uses the episode `initial_gripper` attribute (default 0). Neither
the current action label nor a future command enters the state. This applies to
dense and sparse cached loaders. Gripper commands use 0=closed, 1=open.

The default remains uniform sampling (`--gripper-transition-fraction 0`).
Opt-in `--gripper-transition-fraction 0.25` reserves up to one quarter of episode
training anchors for actual consecutive-command changes. Remaining anchors are
sampled without replacement from the rest of the episode, retaining the same
supervision budget. Episodes with few/no switches automatically use more uniform
anchors. Validation stays uniformly sampled. This is an experimental learning
setting; compare transition recall **and** false switches, not just overall
accuracy. Use `--gripper-transition-fraction 0` for the uniform control or crop
sampling.

Old ablation manifests predate this contract. To reproduce/resume their behavior,
explicitly pass `--gripper-state-source legacy_zero --gripper-transition-fraction 0`.
A fresh output directory is required for a corrected-input training comparison;
resume rejects silently changing these settings. Old weights are not repaired by
changing the loader. `--evaluate-existing` preserves the manifest's convention,
including the legacy default when metadata is absent.

Compression experiments should start with `--variants no_intent_no_memory
--use-task-text`, changing only `--compressed-dim 8`, `16`, or `32` and using
separate output directories. Full training and closed-loop evaluation are needed
to select a width; short pilot errors are not simulator success rates. The flat
memory architecture grows much faster with width than this plain baseline.

### Short checkpoint smoke tests

Use `--max-steps 1 --max-val-batches 1 --num-workers 0` with a fresh output
directory to test training and checkpoint I/O on a small number of actual
batches. Validation remains complete by default (`--max-val-batches 0`). A
limited run is an infrastructure smoke test, not a policy-quality result.
The validation limit is recorded in the manifest and must stay fixed on resume.
After a successful run, repeat the command with `--resume --epochs N` to extend
the total epoch target, keeping all model/data/training-budget settings fixed.

An isolated deployed source snapshot may include `source_snapshot.json` at its
root, containing the original `commit` and a `source_sha256` of the deployed
source files. These are recorded as source provenance in the run manifest;
normal Git checkouts continue to record their current HEAD.
