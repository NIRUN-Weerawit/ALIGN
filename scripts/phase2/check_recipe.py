#!/usr/bin/env python3
"""Check that every Phase 2 training arm reproduces the ctx10ns/twin recipe.

Runs `scripts/phase2/train_arms.sh` with PRINT_ARGV=1 (the environment is passed through, so SEEDS, ARMS,
CKPT_ROOT, EXTRA_ARGS and CHECKPOINT_STAGING_DIR are checked as they will be used), validates each argv with
scripts.run_intention_ablation.parse_args, and compares every key of vars(args) -- with the manifest-time
derivations of main() for text_encoder_type/use_text -- against the reference run manifest. Keys absent from the
reference take the runner's legacy resume defaults, i.e. the value the reference run actually used.

Each difference is classified as `expected` (a documented arm difference), `irrelevant` (memory-only keys, since
no Phase 2 arm has a memory bank, or runtime-only keys) or `UNDOCUMENTED` (exit 1). With data checks (default)
it also verifies the observer bundle and split-manifest hashes, the train/validation episodes, the cached feature
width (pool_out_dim) and reports the bag-of-words vocabulary that the O arms will add to their manifest.

It also prints the documented plan deviations (PLAN_DEVIATIONS; scripts/phase2/README.md, "Known deviations
from the plan") as notes. They match the reference recipe, so they are not failures.

Usage: ~/.venvs/align-ablation/bin/python scripts/phase2/check_recipe.py [--reference MANIFEST] [--no-data]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = os.environ.get('PHASE2_REFERENCE_MANIFEST',
    '/media/whinnoy/Extreme-Linux/ALIGN_data/checkpoints/context_new/'
    'context_10_cp32_head256_temp512x2_new_student/manifest.json')

INVOCATION = {'help', 'output', 'resume', 'evaluate_existing', 'worker_variant'}
CODE_KEYS = {'use_task_text', 'use_text', 'text_encoder_type', 'text_dim', 'text_vocab',
             'task_context_bag_text', 'task_context_dropout'}
MEMORY_ONLY = {'memory_mode', 'memory_detach_writes', 'memory_write_fused', 'memory_perceptual_recency',
               'memory_field_masks', 'memory_pre_state_visual', 'memory_value_preserving', 'memory_patch_temporal',
               'memory_context_only', 'memory_patch_retrieval', 'memory_retrieval_depth', 'memory_intent_query',
               'memory_bank_len', 'memory_temporal_cognitive', 'memory_consolidation_key', 'memory_merge_timestamp'}
RUNTIME = {'checkpoint_staging_dir', 'num_workers', 'prefetch_factor', 'cpu_threads', 'gpu_memory_fraction',
           'pin_memory', 'profile_data_stages', 'save_all_checkpoints', 'keep_epoch_checkpoints'}
EXPECTED = {  # arm -> keys that are documented arm differences
    'B': {'output', 'seed', 'variants', 'policy_temporal_input'},
    'O0': {'output', 'seed', 'variants', 'policy_temporal_mamba', 'memory_consolidation_key'} | CODE_KEYS,
    'O1': {'output', 'seed', 'variants', 'policy_temporal_input'} | CODE_KEYS,
}
REASONS = {
    'output': 'per-arm, per-seed output directory',
    'seed': 'training seed; the episode split comes from the split manifest, not the seed',
    'variants': 'B = bc_no_memory + baseline_no_memory in one run; O = context_no_memory',
    'use_task_text': 'oracle code (bag-of-words instruction embedding)',
    'use_text': 'oracle code (manifest copy of use_task_text)',
    'text_encoder_type': 'oracle code: bag encoder (manifest records clip when text is off)',
    'text_dim': 'oracle code width (128, the default)',
    'task_context_bag_text': 'oracle code replaces the task and execution slots',
    'task_context_dropout': 'oracle code condition dropout p=0.2 (null code, CFG)',
    'policy_temporal_mamba': 'O0 has no history: no policy temporal Mamba',
    'policy_temporal_input': ('plan base: the history Mamba reads a plain per-frame projection trained by the policy '
                              'loss, not the frozen teacher summary (that is the Phase 2b side arm); bc_* ignores it'),
    'memory_consolidation_key': 'memory-only (no memory bank; temporal needs the policy Mamba; '
                                'no-memory models store perceptual anyway)',
}
# Deviations from docs/RESEARCH_PLAN_2026_12_04.md that the recipe keeps on purpose: printed as notes, never failures.
PLAN_DEVIATIONS = {
    'frozen observer summary': (
        'the policy Mamba of {arms} reads the FROZEN observer summary of {observer} (teacher-trained with '
        'task-group contrast). The plan\'s base (docs/RESEARCH_PLAN_2026_12_04.md section 2.1 and Phase 1) calls '
        'for the plain end-to-end-trained projection (--policy-temporal-input plain); the teacher summary is the '
        'Phase 2b side arm. Consequence: the history factor includes a task-contrastively pretrained feature.'),
}
# Runner defaults for keys that predate these flags (scripts/run_intention_ablation.py, resume checks).
POLICY_TEMPORAL_DEFAULTS = dict(task_context_source='student', task_context_teacher_targets=None,
    task_context_teacher_provenance=None, policy_temporal_mamba=False, policy_temporal_width=128,
    policy_temporal_layers=1, task_context_dropout=0., policy_temporal_input='observer_summary')
MISSING = object()


def normal(value):
    return json.loads(json.dumps(value, default=str))


def arm_argvs():
    env = dict(os.environ, PRINT_ARGV='1', DRY_RUN='0')
    out = subprocess.run(['bash', str(ROOT / 'scripts/phase2/train_arms.sh')], env=env, cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        if line.startswith('ARGV\t'):
            _, arm, seed, argv = line.split('\t', 3)
            rows.append((arm, int(seed), shlex.split(argv)))
    if not rows:
        raise SystemExit('train_arms.sh printed no ARGV lines')
    return rows


def reference_value(reference, legacy, key):
    if key in reference:
        return reference[key], 'manifest'
    if key in legacy:
        return legacy[key], 'legacy default'
    if key in POLICY_TEMPORAL_DEFAULTS:
        return POLICY_TEMPORAL_DEFAULTS[key], 'legacy default'
    return MISSING, 'absent'


def classify(arm, key):
    if key in EXPECTED[arm]:
        return 'expected', REASONS.get(key, '')
    if key in MEMORY_ONLY:
        return 'irrelevant', 'memory-only key; every Phase 2 arm is *_no_memory'
    if key in RUNTIME:
        return 'irrelevant', 'runtime-only (loader/IO/checkpoint files); no effect on the optimisation'
    return 'UNDOCUMENTED', ''


def data_checks(args, reference, code_arm):
    """Mirror main(): split, feature width, bag vocabulary. Returns (problems, notes)."""
    from data.multi_dataset import open_datasets
    from data.task_context_dataset import file_hash
    from data.task_context_policy_dataset import policy_episode_split
    from models.task_context_observer import load_observer_bundle
    problems, notes = [], []
    bundle = file_hash(args.task_context_checkpoint)
    if bundle != reference.get('task_context_bundle_sha256'):
        problems.append(f'observer bundle sha256 {bundle[:16]} != reference '
                        f'{str(reference.get("task_context_bundle_sha256"))[:16]}')
    split_hash = file_hash(args.task_context_split_manifest)
    if split_hash != (reference.get('task_context_split') or {}).get('sha256'):
        problems.append(f'split manifest sha256 {split_hash[:16]} differs from the reference')
    dataset = open_datasets(args.data, args.cache, mode='head', cameras=args.cameras, traj_window=args.segment_length)
    try:
        metadata = load_observer_bundle(args.task_context_checkpoint)['metadata']
        train, val, record = policy_episode_split(dataset, args.task_context_split_manifest, metadata,
                                                  allow_unbound_manifest=args.task_context_split_override)
        keys = lambda eps: [dataset._episode_keys[ep] for ep in eps]
        if keys(train) != reference['train_episodes'] or keys(val) != reference['val_episodes']:
            problems.append('train/validation episodes differ from the reference')
        rest = lambda r: {k: v for k, v in (r or {}).items() if k != 'path'}
        if normal(rest(record)) != normal(rest(reference.get('task_context_split'))):
            problems.append('task_context_split record (excluding its machine-specific path) differs')
        from models.vision_config import validate_cache
        for source in getattr(dataset, 'datasets', [dataset]):  # as main(): cache must match the backbone
            sample = source._read_frames_dinov2(0, 0, 1)  # also loads the cache index
            try:
                validate_cache(source._dinov2_index['__meta__'], args.vision_backbone, args.raw_dim)
            except ValueError as error:
                problems.append(str(error))
        pool_out_dim = (sample.shape[-2] - len(args.cameras)) * args.compressed_dim
        if pool_out_dim != reference.get('pool_out_dim'):
            problems.append(f'pool_out_dim {pool_out_dim} != reference {reference.get("pool_out_dim")}')
        notes.append(f'split {len(train)}/{len(val)} episodes and pool_out_dim {pool_out_dim} match the reference')
        if code_arm:
            vocab = sorted({w for ep in train for w in re.findall(r'[a-z0-9]+', dataset._read_text(ep).lower())})
            texts = sorted({dataset._read_text(ep) for ep in train})
            notes.append(f'O-arm text_vocab ({len(vocab)} words, reference []): {" ".join(vocab)}')
            notes.append(f'{len(texts)} distinct training instructions')
    finally:
        dataset.close()
    return problems, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', default=DEFAULT_REFERENCE, help='ctx10ns manifest.json')
    parser.add_argument('--no-data', action='store_true', help='skip the dataset/hash checks')
    options = parser.parse_args()
    reference_path = Path(options.reference)
    if not reference_path.is_file():
        raise SystemExit(f'Reference manifest not found: {reference_path} (pass --reference)')
    reference = json.loads(reference_path.read_text())
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)  # the recipe uses repository-relative paths, as the reference run did
    from scripts.run_intention_ablation import parse_args, legacy_resume_defaults
    legacy = legacy_resume_defaults(reference)
    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print(f'Reference: {reference_path}\n  commit {reference.get("commit", "?")[:7]} (now {head or "?"}), '
          f'variants {reference.get("variants")}, gpu {reference.get("gpu")}')
    failures, checked_data, summaries = 0, set(), []
    history = {}  # arm -> observer bundles read by its policy temporal Mamba (B: the B1 variant)
    for arm, seed, argv in arm_argvs():
        if arm not in EXPECTED:
            print(f'\n{arm} seed {seed}: unknown arm'); failures += 1; continue
        try:
            args = parse_args(argv)
        except SystemExit as error:
            print(f'\n{arm} seed {seed}: parse_args rejected the argv (exit {error.code})'); failures += 1; continue
        if args.policy_temporal_mamba and args.policy_temporal_input != 'plain':
            history.setdefault({'B': 'B1'}.get(arm, arm), set()).add(args.task_context_checkpoint)
        if arm in ('B', 'O1') and args.policy_temporal_input != 'plain':
            print(f'\n{arm} seed {seed}: history arm must use --policy-temporal-input plain (plan base)'); failures += 1
        if any(not v.endswith('no_memory') for v in args.variants):
            print(f'\n{arm} seed {seed}: memory variant {args.variants}; memory keys would matter'); failures += 1
        mine = normal(vars(args))
        mine['use_text'] = args.use_task_text
        mine['text_encoder_type'] = args.text_encoder_type if args.use_task_text else 'clip'
        rows, counts = [], dict(expected=0, irrelevant=0, UNDOCUMENTED=0)
        for key in sorted(mine):
            if key in INVOCATION - {'output'}:
                continue
            value, source = reference_value(reference, legacy, key)
            value = normal(value) if value is not MISSING else value
            if value is not MISSING and value == mine[key]:
                continue
            category, reason = classify(arm, key)
            if value is MISSING and category == 'UNDOCUMENTED':
                reason = 'new key, absent from the reference and the legacy defaults'
            counts[category] += 1
            rows.append((key, '<absent>' if value is MISSING else json.dumps(value)[:48], json.dumps(mine[key])[:48],
                         category, reason + (' [ref: legacy default]' if source == 'legacy default' else '')))
        if arm in ('O0', 'O1'):  # derived in main(), not a parse_args key
            counts['expected'] += 1
            rows.append(('text_vocab', '[]', '<bag vocabulary of the training split>', 'expected',
                         'oracle code: computed from the training instructions'))
        print(f'\n{arm} seed {seed}: {len(rows)} differences ' + ', '.join(f'{v} {k}' for k, v in counts.items()))
        width = [max(len(r[i]) for r in rows + [('key', 'reference', 'phase2', 'category', '')]) for i in range(4)]
        print(f'  {"key":<{width[0]}}  {"reference":<{width[1]}}  {"phase2":<{width[2]}}  {"category":<{width[3]}}  reason')
        for row in rows:
            print(f'  {row[0]:<{width[0]}}  {row[1]:<{width[1]}}  {row[2]:<{width[2]}}  {row[3]:<{width[3]}}  {row[4]}')
        failures += counts['UNDOCUMENTED']
        summaries.append(f'{arm} seed {seed}: {counts["UNDOCUMENTED"]} undocumented')
        code_arm = arm in ('O0', 'O1')
        if not options.no_data and code_arm not in checked_data:
            checked_data.add(code_arm)
            problems, notes = data_checks(args, reference, code_arm)
            for note in notes:
                print(f'  data: {note}')
            for problem in problems:
                print(f'  DATA MISMATCH: {problem}')
            failures += len(problems)
    print('\nPlan deviations (scripts/phase2/README.md; notes, not failures):')
    if not history:
        print('  none in the policy path: every history arm reads the plain per-frame projection')
    for name, note in (PLAN_DEVIATIONS.items() if history else ()):
        print(f'  {name}: ' + note.format(arms=' and '.join(sorted(history)),
                                         observer=', '.join(sorted(set().union(*history.values())))))
    print('\nSummary: ' + '; '.join(summaries))
    print('PASS: only documented differences' if not failures else f'FAIL: {failures} problem(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
