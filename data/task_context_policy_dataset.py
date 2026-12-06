"""Enforce pretraining episode partitions for every action-policy ablation arm."""
import json
from pathlib import Path

import torch

from data.task_context_dataset import SCHEMA, json_hash, file_hash


def policy_episode_split(dataset, path, observer_metadata=None, allow_unbound_manifest=False):
    path = Path(path)
    m = json.loads(path.read_text())
    if m.get('schema') != SCHEMA or json_hash({k:v for k,v in m.items() if k != 'manifest_sha256'}) != m.get('manifest_sha256'):
        raise ValueError('Invalid pretrained target split manifest')
    from data.multi_dataset import MultiEpisodeDataset

    if isinstance(dataset, MultiEpisodeDataset):
        declared = {record['source']: record for record in m.get('sources', [])}
        if set(declared) != {str(source.h5_path.resolve()) for source in dataset.datasets}:
            raise ValueError('Pretrained split sources differ from policy data sources')
        for source in dataset.datasets:
            h5 = source.h5_path.resolve()
            stat = h5.stat()
            record = declared[str(h5)]
            if record['source_stat'] != dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns):
                raise ValueError(f'Policy source changed since target preparation: {h5}')
            if record['cache_index_sha256'] != file_hash(source.dinov2_path / 'index.json'):
                raise ValueError(f'Policy feature index differs from target preparation: {h5}')
    partitions = m['split']
    flat = [k for rows in partitions.values() for k in rows]
    if len(flat) != len(set(flat)) or set(flat) != set(dataset._episode_keys):
        raise ValueError('Pretrained split overlaps or does not match policy dataset episodes')
    if list(dataset.cameras) != m['cameras']:
        raise ValueError('Pretrained split camera order differs from policy observations')
    override = None
    if observer_metadata and observer_metadata['target_manifest_sha256'] != m['manifest_sha256']:
        if not allow_unbound_manifest:
            raise ValueError('Observer and policy split are not bound to the same target manifest')
        # Explicit, recorded repoint: the frozen observer's forward pass does not
        # depend on episode membership; this only relaxes the bookkeeping bind.
        override = dict(allowed_by='--task-context-split-override',
            observer_target_manifest_sha256=observer_metadata['target_manifest_sha256'],
            policy_manifest_sha256=m['manifest_sha256'])
    mapping = {k:i for i,k in enumerate(dataset._episode_keys)}
    from data.training_split import validation_partition
    evaluation_partition = validation_partition(partitions)
    for k in flat:
        if dataset._get_episode_length(mapping[k]) != m['episodes'][k]['length']:
            raise ValueError(f'Policy dataset episode length differs from pretraining: {k}')
    record: dict = dict(path=str(path.resolve()), sha256=file_hash(path), manifest_sha256=m['manifest_sha256'],
        train_episodes=partitions['train'], development_episodes=partitions['development'],
        confirmation_episodes=partitions['confirmation'], fps=m['fps'], cameras=m['cameras'])
    record['evaluation_partition'] = evaluation_partition
    if isinstance(dataset, MultiEpisodeDataset):
        record['sources'] = [str(source.h5_path.resolve()) for source in dataset.datasets]
    if override is not None:
        record['split_override'] = override
    return [mapping[k] for k in partitions['train']], [mapping[k] for k in partitions[evaluation_partition]], record


def policy_split_matches(previous, current):
    """Resume check; pre-fix multi-dataset records named the last HDF5 as path/sha256."""
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict) or 'sources' in previous or not current.get('sources'):
        return False
    rest = lambda r: {k:v for k,v in r.items() if k not in ('path', 'sha256', 'sources')}
    return previous.get('path') == current['sources'][-1] and rest(previous) == rest(current)


def add_context_policy_arguments(parser):
    parser.add_argument('--task-context-source', choices=('student', 'teacher'), default='student',
        help='Task-token source during training/validation; execution tokens always remain live')
    parser.add_argument('--task-context-teacher-targets', default=None,
        help='Exported frozen_latents directory containing manifest.json and episode task-token NPZs')
    parser.add_argument('--task-context-checkpoint', default=None, help='Pretrained observer bundle; context variants replace legacy intention')
    parser.add_argument('--task-context-split-manifest', default=None, help='Exact teacher target manifest; required for context-policy runs and shared by all arms')
    parser.add_argument('--task-context-split-override', action='store_true',
        help='Allow a split manifest that is not hash-bound to the observer bundle (e.g. repointing to another '
             "family's train/val episodes). All other manifest checks still apply; the override is recorded in the checkpoint config.")
    parser.add_argument('--num-task-tokens','--task-context-tokens',type=int,default=None,
        help='Expected task-token count; inferred from observer when omitted. Requires matching pretraining.')
    parser.add_argument('--task-context-trainable', '--unfreeze-task-context-encoder', action='store_true',
        help='Train the student context encoder and readouts with policy action loss')
    parser.add_argument('--task-context-summary-trainable', '--unfreeze-summary-encoder', action='store_true',
        help='Train the observation summary encoder with policy action loss')
    parser.add_argument('--task-context-lr', '--task-context-encoder-lr', type=float, default=None,
        help='Student encoder learning rate; default 0.1 times policy LR, or policy LR for scratch')
    parser.add_argument('--task-context-summary-lr', type=float, default=None,
        help='Observation summary learning rate; default 0.1 times policy LR')
    parser.add_argument('--task-context-fusion', choices=('additive', 'gated_residual', 'film', 'cross_attention', 'aci'),
        default='additive', help='Context conditioning; aci selects alternating action-to-context/observation attention')
    parser.add_argument('--task-context-fusion-dim', type=int, default=128,
        help='Hidden width for context fusion/ACI attention (divisible by 4 for attention modes)')
    parser.add_argument('--policy-temporal-mamba', action='store_true',
        help='Train a separate recurrent policy token alongside the frozen pretrained observer (ACI only)')
    import argparse
    parser.add_argument('--task-context-bag-text', action='store_true', help='Replace task and execution context slots with bag-of-words instruction embeddings')
    parser.add_argument('--task-context-dropout', type=float, default=0.,
        help='Condition dropout: probability that a training window hides its task/execution slots '
             '(ACI context variants only). Trains the no-code policy in the same network and enables '
             'classifier-free guidance at evaluation (eval --cfg-weight).')
    parser.add_argument('--memory-temporal-cognitive', action=argparse.BooleanOptionalAction, default=True,
        help='Store and retrieve the live policy temporal token in context-model cognitive memory')
    parser.add_argument('--memory-consolidation-key', choices=('perceptual', 'temporal'), default='perceptual',
        help='Select adjacent merges by perceptual features or policy temporal cognitive features')
    parser.add_argument('--memory-merge-timestamp', choices=('latest', 'mean'), default='latest',
        help='Timestamp retained by consolidated entries; mean reproduces historical checkpoints')
    parser.add_argument('--policy-temporal-width', type=int, default=128)
    parser.add_argument('--policy-temporal-layers', type=int, default=1)
    parser.add_argument('--policy-temporal-input', choices=('observer_summary', 'plain'), default='observer_summary',
        help="Per-frame input of the policy temporal Mamba: the observer's frozen teacher-trained summary, "
             'or a plain projection of the same inputs (CLS + 2x2 cells + state + time) trained by the policy loss')
    parser.add_argument('--policy-temporal-recurrence', choices=('mamba', 'none'), default='mamba',
        help="Blocks of the policy temporal encoder: Mamba (default), or 'none', the same residual stack with the "
             "convolution and selective scan removed, so the token depends on the current frame's input only "
             '(visual, state and elapsed time; see --policy-temporal-time) (ablation)')
    parser.add_argument('--policy-temporal-time', choices=('on', 'off'), default='on',
        help="'off' zeroes elapsed time in the policy temporal encoder's per-frame input (clock ablation)")
    parser.add_argument('--policy-warm-start', default=None, help='Copy shape-compatible common policy weights from an existing checkpoint; context weights remain from the observer')


def context_policy_options(model):
    branch = getattr(model, 'task_context', None)
    return dict(memory_temporal_cognitive=model.memory_temporal_cognitive,
        memory_consolidation_key=model.memory_consolidation_key,
        memory_merge_timestamp=model.memory_merge_timestamp, task_context_source=getattr(model, 'task_context_source', 'student'), task_context_tokens=branch.config['encoder_config']['tokens'] if branch is not None else None,
        task_context_config=branch.config if branch is not None else None,
        task_context_trainable=branch.trainable if branch is not None else False,
        task_context_summary_trainable=branch.summary_trainable if branch is not None else False,
        task_context_initialization=branch.initialization if branch is not None else 'pretrained',
        task_context_fusion=getattr(model, 'task_context_fusion', 'additive'),
        task_context_fusion_dim=getattr(model, 'task_context_fusion_dim', 128),
        policy_temporal_mamba=getattr(model, 'policy_temporal_mamba', False),
        policy_temporal_width=getattr(model, 'policy_temporal_width', 128),
        policy_temporal_layers=getattr(model, 'policy_temporal_layers', 1),
        policy_temporal_input=getattr(model, 'policy_temporal_input', 'observer_summary'),
        policy_temporal_recurrence=getattr(model, 'policy_temporal_recurrence', 'mamba'),
        policy_temporal_time=getattr(model, 'policy_temporal_time', True),
        task_context_strip_tokens=getattr(model, 'task_context_strip_tokens', False),
        task_context_dropout=getattr(model, 'task_context_dropout', 0.))


def policy_parameter_groups(model, lr, task_context_lr=None, task_context_summary_lr=None):
    """Give each unfrozen context module its own optimizer group."""
    branch = getattr(model, 'task_context', None)
    if branch is None or not (branch.trainable or branch.summary_trainable):
        return [p for p in model.parameters() if p.requires_grad]
    encoder = [p for p in getattr(branch.observer,'encoder',torch.nn.Identity()).parameters() if p.requires_grad]
    summary = [p for p in branch.observer.summary.parameters() if p.requires_grad]
    context_ids = {id(p) for p in encoder + summary}
    policy = [p for p in model.parameters() if p.requires_grad and id(p) not in context_ids]
    groups = [dict(params=policy, lr=lr, name='policy')]
    if encoder:
        default_lr = lr if branch.initialization == 'scratch' else lr * .1
        groups.append(dict(params=encoder, lr=task_context_lr if task_context_lr is not None else default_lr,
                           name='task_context_encoder'))
    if summary:
        groups.append(dict(params=summary, lr=task_context_summary_lr if task_context_summary_lr is not None else lr * .1,
                           name='task_context_summary'))
    return groups


def check_policy_temporal_input_match(model, cfg):
    """A warm start must not pair a Mamba trained on one per-frame input with the
    other: name/shape matching would copy the Mamba but leave a plain frame
    projection random (or drop a trained one)."""
    if getattr(model, 'policy_temporal_encoder', None) is None or not cfg.get('policy_temporal_mamba', False):
        return
    source = cfg.get('policy_temporal_input', 'observer_summary')
    target = getattr(model, 'policy_temporal_input', 'observer_summary')
    if source != target:
        raise ValueError(f'Warm-start checkpoint policy temporal input is {source!r}, the target uses {target!r}')
    # Mamba and per-frame blocks share in_proj/out_proj names and shapes; never mix them.
    source = cfg.get('policy_temporal_recurrence', 'mamba')
    target = getattr(model, 'policy_temporal_recurrence', 'mamba')
    if source != target:
        raise ValueError(f'Warm-start checkpoint policy temporal recurrence is {source!r}, the target uses {target!r}')


def warm_start_policy(model, path):
    """Explicit common-module warm start; never replace the selected context space."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    cfg = checkpoint.get('config', {})
    for key in ('action_dim','chunk_size','num_cameras','compressed_dim','head_type'):
        if key in cfg and cfg[key] != getattr(model,key):
            raise ValueError(f'Policy warm-start {key} differs from the target architecture')
    check_policy_temporal_input_match(model, cfg)
    own = model.state_dict()
    source = checkpoint['model_state_dict']
    copied = {k:v for k,v in source.items() if k in own and own[k].shape == v.shape and
        not k.startswith(('vision_encoder.','task_context.','intention_encoder.','intention_head.context_'))
        and not k.endswith(('alpha_bar','sigma'))}
    if not any(k.startswith('intention_head.') for k in copied):
        raise ValueError('Warm-start checkpoint has no compatible action-policy parameters')
    model.load_state_dict(copied,strict=False)
    return dict(path=str(Path(path).resolve()), sha256=file_hash(path), tensors_copied=len(copied))


def validate_policy_temporal_arguments(args):
    if getattr(args, 'memory_consolidation_key', 'perceptual') == 'temporal':
        if not args.policy_temporal_mamba or not args.memory_temporal_cognitive or args.memory_mode != 'episodic':
            raise ValueError('Temporal consolidation requires episodic memory and --policy-temporal-mamba')
    import math
    for key in ('task_context_lr', 'task_context_summary_lr'):
        value = getattr(args, key, None)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f'{key} must be finite and positive')
    if (args.task_context_trainable or getattr(args, 'task_context_summary_trainable', False)) and not args.task_context_checkpoint:
        raise ValueError('Unfreezing context modules requires --task-context-checkpoint')
    if getattr(args, 'policy_temporal_input', 'observer_summary') == 'plain' and not args.policy_temporal_mamba:
        raise ValueError('--policy-temporal-input plain requires --policy-temporal-mamba')
    if getattr(args, 'policy_temporal_recurrence', 'mamba') != 'mamba' and not args.policy_temporal_mamba:
        raise ValueError('--policy-temporal-recurrence none requires --policy-temporal-mamba')
    if getattr(args, 'policy_temporal_time', 'on') != 'on' and not args.policy_temporal_mamba:
        raise ValueError('--policy-temporal-time off requires --policy-temporal-mamba')
    if args.policy_temporal_width < 1 or args.policy_temporal_layers < 1:
        raise ValueError('Policy temporal width/layers must be positive')
    if args.policy_temporal_mamba:
        if not args.task_context_checkpoint or args.task_context_fusion != 'aci':
            raise ValueError('--policy-temporal-mamba requires ACI and a pretrained context observer')
        variants = getattr(args, 'variants', ['context_no_memory'])
        if any(not v.startswith(('context_', 'baseline_', 'bc_')) or 'scratch' in v for v in variants):
            raise ValueError('Policy temporal Mamba requires pretrained context (or baseline/bc) variants only')
