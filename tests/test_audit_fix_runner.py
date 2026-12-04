"""Regression tests for the ablation runner audit fixes."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.run_intention_ablation as script
from scripts.run_intention_ablation import (CachedEpisodes, LengthBucketBatchSampler,
    length_sorted_batches, uses_sparse_history, parse_args, summarize)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='runner requires CUDA')
ALL_VARIANTS = ['no_intent_no_memory', 'intent_no_memory', 'no_intent_memory', 'intent_memory',
    'plain_history', 'context_history', 'context_no_memory', 'context_memory', 'context_scratch_no_memory',
    'context_scratch_memory', 'baseline_no_memory', 'baseline_memory', 'bc_no_memory', 'bc_memory']


def pristine_sampler_iter(sampler):
    """The sampler's iteration before sort_micro_batches existed."""
    generator = torch.Generator().manual_seed(sampler.seed + sampler.epoch)
    randomized = torch.randperm(len(sampler.lengths), generator=generator).tolist()
    random_rank = {index: rank for rank, index in enumerate(randomized)}
    if sampler.drop_last:
        randomized = randomized[:len(randomized) - len(randomized) % sampler.batch_size]
    order = sorted(randomized, key=lambda index: (sampler.lengths[index], random_rank[index]))
    batches = []
    for start in range(0, len(order), sampler.bucket_size):
        pool = order[start:start + sampler.bucket_size]
        pool_order = torch.randperm(len(pool), generator=generator).tolist()
        shuffled_pool = [pool[index] for index in pool_order]
        batches.extend(shuffled_pool[i:i + sampler.batch_size]
                       for i in range(0, len(shuffled_pool), sampler.batch_size)
                       if not sampler.drop_last or len(pool[i:i + sampler.batch_size]) == sampler.batch_size)
    if batches:
        for index in torch.randperm(len(batches), generator=generator).tolist():
            group = batches[index]
            for start in range(0, len(group), sampler.micro_batch_size):
                yield group[start:start + sampler.micro_batch_size]


@pytest.mark.parametrize('n,batch,micro,multiplier,drop', [
    (37, 8, 2, 2, True), (37, 8, 8, 20, True), (30, 10, 5, 1, False), (5, 4, 1, 3, True)])
def test_unsorted_micro_batches_reproduce_previous_order(n, batch, micro, multiplier, drop):
    lengths = np.random.default_rng(n).integers(10, 400, n).tolist()
    for epoch in (0, 1, 7):
        sampler = LengthBucketBatchSampler(lengths, batch, 13, multiplier, drop_last=drop, micro_batch_size=micro)
        sampler.set_epoch(epoch)
        assert list(sampler) == list(pristine_sampler_iter(sampler))


def test_sorted_micro_batches_keep_accumulation_groups():
    lengths = np.random.default_rng(3).integers(10, 400, 64).tolist()
    plain = LengthBucketBatchSampler(lengths, 8, 13, 2, micro_batch_size=2)
    ordered = LengthBucketBatchSampler(lengths, 8, 13, 2, micro_batch_size=2, sort_micro_batches=True)
    for sampler in (plain, ordered):
        sampler.set_epoch(5)
    groups = [sum(list(plain)[i:i + 4], []) for i in range(0, len(plain), 4)]
    pieces = list(ordered)
    assert len(pieces) == len(ordered) == len(groups) * 4
    sorted_groups = [sum(pieces[i:i + 4], []) for i in range(0, len(pieces), 4)]
    assert [sorted(g) for g in sorted_groups] == [sorted(g) for g in groups]
    for group in sorted_groups:
        assert [lengths[i] for i in group] == sorted(lengths[i] for i in group)
    padded = lambda batches: sum(len(b) * max(lengths[i] for i in b) for b in batches)
    assert padded(pieces) <= padded(list(plain))
    assert pieces == list(ordered)


@pytest.mark.parametrize('drop', [True, False])
def test_sorting_is_a_no_op_when_micro_batch_is_whole_batch(drop):
    lengths = [50, 10, 40, 20, 30, 60, 70, 15, 33]
    for epoch in (0, 1, 7):
        sampler = LengthBucketBatchSampler(lengths, 4, 1, 1, drop_last=drop, micro_batch_size=4,
                                           sort_micro_batches=True)
        sampler.set_epoch(epoch)
        assert list(sampler) == list(pristine_sampler_iter(sampler))


def test_validation_batches_are_length_ordered_and_complete():
    lengths = [5, 3, 9, 3, 7]
    assert length_sorted_batches(lengths, 2) == [[1, 3], [0, 4], [2]]
    assert length_sorted_batches(lengths, 8) == [[1, 3, 0, 4, 2]]


def test_sparse_episodes_index_one_to_one_with_cached_episodes():
    from training.plain_history_training import SparseHistoryEpisodes
    data = CachedEpisodes(FakeDataset(), [3, 1, 4], 20, 0, False, 'episode', 4, 4)
    sparse = SparseHistoryEpisodes(data, 1)
    assert len(sparse) == len(data)
    for index, ep in enumerate(data.episodes):
        assert sparse[index]['frames'].shape[0] == data.dataset.lengths[ep]


@pytest.mark.parametrize('loader', ['sparse', 'dense'])
@pytest.mark.parametrize('sampling', ['episode', 'crop'])
@pytest.mark.parametrize('history,plain_history', [(1, 4), (2, 4), (1, 1)])
def test_sparse_decision_matches_previous_main_logic(loader, sampling, history, plain_history):
    for name in ALL_VARIANTS:
        intent = name.startswith("intent_")
        memory = name.endswith("_memory") and not name.endswith("no_memory")
        full_history = name in ("plain_history", "context_history")
        stripped = name.startswith('baseline_') or name.startswith('bc_')
        context = name.startswith('context_') or stripped
        size = plain_history if full_history else history
        old = ((full_history and not context) or (not intent and not context and not memory and size == 1
               and sampling == 'episode')) and loader == "sparse"
        assert uses_sparse_history(name, size, sampling, loader) == old, name


class FakeDataset:
    cameras = ['image']

    def __init__(self, n=8, width=8):
        self._episode_keys = [f'ep_{i}' for i in range(n)]
        self.lengths = [12 + 3 * ((i * 5) % n) for i in range(n)]
        self.width = width
        self._dinov2_index = {'__meta__': {}}
        self._dinov2_memmaps = {}

    def _get_episode_length(self, ep): return self.lengths[ep]
    def _read_frames_dinov2(self, ep, start, length): return np.zeros((length, 257, self.width), np.float32)
    def _read_poses(self, ep, start, length): return np.zeros((length, 6), np.float32)
    def _read_poses_gripper(self, ep, start, length): return np.zeros(length, np.float32)
    def _read_actions(self, ep, start, length): return np.zeros((length, 7), np.float32)
    def _read_text(self, ep): return 'task'
    def close(self): pass


def test_cached_episodes_release_through_dataset_hook():
    dataset = FakeDataset()
    released = []
    dataset.release_episode = released.append
    dataset._dinov2_memmaps = {2: 'handle'}
    CachedEpisodes(dataset, [2], 20, 0, False)[0]
    assert released == [2] and dataset._dinov2_memmaps == {2: 'handle'}
    plain = FakeDataset()
    plain._dinov2_memmaps = {2: 'handle', 3: 'other'}
    CachedEpisodes(plain, [2], 20, 0, False)[0]
    assert plain._dinov2_memmaps == {3: 'other'}


@pytest.mark.parametrize('unit,label', [('optimizer_steps', 'optimizer steps/epoch: 3'),
                                        (None, 'micro-batches/epoch (legacy): 3')])
def test_summary_names_the_max_steps_unit(tmp_path, unit, label):
    manifest = dict(data='d.h5', epochs=2, max_steps=3)
    if unit:
        manifest['max_steps_unit'] = unit
    summarize(tmp_path, {}, manifest)
    assert label in (tmp_path / 'comparison.md').read_text()


def test_length_sorting_is_default_but_legacy_runs_resume_without_it(tmp_path):
    args = parse_args(['--output', str(tmp_path)])
    assert args.length_sorted_micro_batches
    assert not parse_args(['--output', 'x', '--no-length-sorted-micro-batches']).length_sorted_micro_batches
    manifest = dict(vars(args), commit='old')
    manifest.pop('length_sorted_micro_batches')
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest, default=str))
    assert not parse_args(['--output', str(tmp_path), '--resume']).length_sorted_micro_batches
    defaults = script.legacy_resume_defaults({})
    assert defaults['length_sorted_micro_batches'] is False and defaults['max_steps_unit'] == 'micro_batches'


# ---- main() harness: real argument handling, manifests, sampler and checkpoints;
# fake dataset/model/epoch functions so no training happens.

class FakeModel(torch.nn.Module):
    def __init__(self, captured, **options):
        super().__init__()
        captured.append(options)
        self.vision_encoder = torch.nn.Linear(1, 1)
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.intention_head = torch.nn.Identity()
        self.text_condition = self.memory_module = self.intention_encoder = self.task_context = None
        self.use_memory_bank = options.get('use_memory_bank', False)
        self.memory_patch_retrieval = options.get('memory_patch_retrieval', False)

    def _build_head_and_bank(self, pool_out_dim):
        pass


@pytest.fixture
def harness(monkeypatch):
    width = parse_args(['--output', 'x']).raw_dim
    state = SimpleNamespace(dataset=FakeDataset(width=width), models=[], calls=[], metrics={},
                            split=([0, 1, 2, 3, 4, 5], [6, 7]))
    monkeypatch.setattr(script, 'open_datasets', lambda *a, **kw: state.dataset)
    monkeypatch.setattr(script, 'episode_split', lambda *a: tuple(list(x) for x in state.split))
    monkeypatch.setattr(script, 'source_provenance', lambda: {'commit': 'test'})
    monkeypatch.setattr(script, 'ALIGNIntentionModel', lambda **kw: FakeModel(state.models, **kw))
    monkeypatch.setattr(script, 'policy_parameter_groups',
                        lambda model, *a: [p for p in model.parameters() if p.requires_grad])
    monkeypatch.setattr(script, 'context_policy_options', lambda model: {})
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    import models.vision_config
    monkeypatch.setattr(models.vision_config, 'validate_cache', lambda *a: None)

    def metrics():
        return {**dict(pos_mse=.5, rot_mse=.5, grip_mse=.5, grip_acc=1.), **state.metrics}

    def train(kind):
        def run(model, loader, *a, max_steps=0, optimizer=None, **kw):
            if kind == 'sparse' and optimizer is None:  # plain_history_epoch validation call.
                state.calls.append(('val', loader))
                return 1., 0., metrics()
            state.calls.append((kind, loader, max_steps))
            return 1., 0.
        return run
    monkeypatch.setattr(script, 'train_v4_epoch', train('dense'))
    monkeypatch.setattr(script, 'plain_history_epoch', train('sparse'))

    def validate(model, loader, device, args):
        state.calls.append(('val', loader))
        return 1., 0., metrics()
    monkeypatch.setattr(script, 'validate', validate)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    yield state
    torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def run_main(tmp_path, *options):
    script.main(['--output', str(tmp_path), '--num-workers', '0', '--gpu-memory-fraction', '1.0',
                 '--cameras', 'image', *options])


def common(variant='intent_memory'):
    return ['--variants', variant, '--batch-size', '4', '--micro-batch-size', '2', '--max-steps', '3']


@cuda
@pytest.mark.parametrize('variant,kind', [('intent_memory', 'dense'), ('no_intent_no_memory', 'sparse')])
def test_max_steps_counts_optimizer_steps_for_new_runs(harness, tmp_path, variant, kind):
    run_main(tmp_path, *common(variant), '--epochs', '1')
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert manifest['max_steps_unit'] == 'optimizer_steps'
    assert [c[2] for c in harness.calls if c[0] == kind] == [6]
    assert 'optimizer steps/epoch: 3' in (tmp_path / 'comparison.md').read_text()
    # Resuming the same run keeps the recorded unit.
    run_main(tmp_path, '--resume', '--epochs', '2')
    assert [c[2] for c in harness.calls if c[0] == kind] == [6, 6]


@cuda
def test_legacy_resume_keeps_micro_batch_steps_and_unsorted_batches(harness, tmp_path):
    run_main(tmp_path, *common(), '--epochs', '1')
    path = tmp_path / 'manifest.json'
    manifest = json.loads(path.read_text())
    for key in ('max_steps_unit', 'length_sorted_micro_batches'):
        manifest.pop(key)
    path.write_text(json.dumps(manifest))
    harness.calls.clear()
    run_main(tmp_path, '--resume', '--epochs', '2')
    train = [c for c in harness.calls if c[0] == 'dense']
    assert [c[2] for c in train] == [3]
    assert not train[0][1].batch_sampler.sort_micro_batches
    val = [c[1] for c in harness.calls if c[0] == 'val'][0].loader
    assert val.batch_size == 2 and not isinstance(val.batch_sampler.sampler, list)
    resumed = json.loads(path.read_text())
    assert resumed['max_steps_unit'] == 'micro_batches' and resumed['length_sorted_micro_batches'] is False
    assert 'micro-batches/epoch (legacy): 3' in (tmp_path / 'comparison.md').read_text()
    with pytest.raises(ValueError, match='length_sorted_micro_batches'):
        run_main(tmp_path, '--resume', '--epochs', '3', '--length-sorted-micro-batches')


@cuda
def test_new_runs_sort_training_micro_batches_and_validation(harness, tmp_path):
    run_main(tmp_path, *common(), '--epochs', '1')
    train = [c for c in harness.calls if c[0] == 'dense'][0][1]
    assert train.batch_sampler.sort_micro_batches
    val = [c[1] for c in harness.calls if c[0] == 'val'][0].loader
    lengths = [harness.dataset.lengths[ep] for ep in harness.split[1]]
    assert list(val.batch_sampler) == length_sorted_batches(lengths, 2)


@cuda
def test_resume_rejects_changed_split_or_feature_width(harness, tmp_path):
    run_main(tmp_path, *common(), '--epochs', '1')
    harness.split = ([0, 1, 2, 3, 4, 6], [5, 7])
    with pytest.raises(ValueError, match='Resume configuration mismatch: train_episodes'):
        run_main(tmp_path, '--resume', '--epochs', '2')
    harness.split = ([0, 1, 2, 3, 4, 5], [6, 7])
    path = tmp_path / 'manifest.json'
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(dict(manifest, pool_out_dim=manifest['pool_out_dim'] + 1)))
    with pytest.raises(ValueError, match='Resume configuration mismatch: pool_out_dim'):
        run_main(tmp_path, '--resume', '--epochs', '2')


@cuda
@pytest.mark.parametrize('metric', ['pos_mse', 'grip_acc'])
def test_nonfinite_metrics_fail_before_any_checkpoint(harness, tmp_path, metric):
    harness.metrics[metric] = float('nan')
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        run_main(tmp_path, *common(), '--epochs', '1')
    run = tmp_path / 'intent_memory'
    assert not (run / 'training_last.pt').exists() and not (run / 'intention_best.pt').exists()


@cuda
def test_parent_resume_after_completed_workers_reports_them(harness, tmp_path, monkeypatch):
    run_main(tmp_path, *common(), '--epochs', '1', '--worker-variant', 'intent_memory')
    assert not (tmp_path / 'summary.json').exists()
    entered = []

    class Writer(script.CheckpointWriter):
        def __enter__(self):
            entered.append(self.output.name)
            return super().__enter__()
    monkeypatch.setattr(script, 'CheckpointWriter', Writer)
    staging = tmp_path.parent / (tmp_path.name + '_staging')
    run_main(tmp_path, '--resume', '--checkpoint-staging-dir', str(staging))
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['intent_memory']['completed_epochs'] == 1
    assert (tmp_path / 'COMPLETE').exists() and '| intent_memory | 1 |' in (tmp_path / 'comparison.md').read_text()
    assert entered == ['intent_memory'] and not [c for c in harness.calls if c[0] == 'dense'][1:]


@cuda
def test_completed_resume_keeps_reevaluated_summary_but_replaces_stale_one(harness, tmp_path):
    run_main(tmp_path, *common(), '--epochs', '1')
    path = tmp_path / 'summary.json'
    summary = json.loads(path.read_text())
    summary['intent_memory']['best']['grip_acc'] = 0.123  # As evaluate_existing rewrites it.
    summary['intent_memory']['gripper_threshold'] = 0.3
    path.write_text(json.dumps(summary))
    run_main(tmp_path, '--resume')
    after = json.loads(path.read_text())['intent_memory']
    assert after['gripper_threshold'] == 0.3 and after['best']['grip_acc'] == 0.123
    stale = dict(best=dict(after['best'], epoch=0, grip_acc=0.5), completed_epochs=0)
    path.write_text(json.dumps({'intent_memory': stale}))  # A partial record a worker later finished.
    run_main(tmp_path, '--resume')
    after = json.loads(path.read_text())['intent_memory']
    assert after['completed_epochs'] == 1 and after['best']['epoch'] == 1
    assert after['best']['grip_acc'] == 1. and 'gripper_threshold' not in after


@cuda
def test_bag_text_only_reaches_context_variants(harness, tmp_path, monkeypatch):
    parse = script.parse_args

    def with_bag_text(argv):
        args = parse(argv)
        args.task_context_bag_text = True  # A mixed run would set it for every requested variant.
        return args
    monkeypatch.setattr(script, 'parse_args', with_bag_text)
    run_main(tmp_path, *common(), '--epochs', '1')
    assert harness.models and all(m['task_context_bag_text'] is False for m in harness.models)


# ---- evaluate_existing

def saved_evaluation(tmp_path, variant, checkpoint_epoch=1, **manifest_options):
    config = dict(state_dim=8, mamba_output_dim=8, chunk_size=4, history_size=1, compressed_dim=4,
                  head_type='diffusion', head_d_model=8, use_intent_tokens=False, intent_dim=8,
                  use_memory_bank=False, memory_bank_len=4, task_context_bag_text=True)
    model = FakeModel([])
    run = tmp_path / variant
    run.mkdir()
    torch.save(dict(config=config, epoch=checkpoint_epoch,
                    model_state_dict={k: v for k, v in model.state_dict().items()
                                      if not k.startswith('vision_encoder.')}), run / 'intention_best.pt')
    manifest = dict(data='fake.h5', cache='fake.cache', cameras=['image'], segment_length=20, seed=42,
                    temporal_sampling='episode', chunk_size=4, batch_size=4, micro_batch_size=2,
                    history_size=1, head_type='diffusion', train_episodes=[f'ep_{i}' for i in range(5)],
                    val_episodes=['ep_5', 'ep_6', 'ep_7'], epochs=1, max_steps=0,
                    task_context_teacher_provenance=None, gpu_memory_fraction=1.0, **manifest_options)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    (tmp_path / 'summary.json').write_text(json.dumps({variant: {'best': {'epoch': 1}}}))


@cuda
@pytest.mark.parametrize('loader,copy_mode,sparse', [
    (None, None, True), ('sparse', 'materialized', True), ('dense', None, False), ('dense', 'materialized', False)])
def test_reevaluation_uses_training_loader_choice(harness, tmp_path, loader, copy_mode, sparse):
    options = {k: v for k, v in dict(plain_history_loader=loader, plain_history_copy_mode=copy_mode).items() if v}
    saved_evaluation(tmp_path, 'no_intent_no_memory', **options)
    script.evaluate_existing(tmp_path)
    val = [c[1] for c in harness.calls if c[0] == 'val']
    assert len(val) == 1 and (tmp_path / 'EVALUATION_COMPLETE').exists()
    data = val[0].loader.dataset
    assert isinstance(data, script.SparseHistoryEpisodes) == sparse
    if sparse:
        assert data.copy_mode == (copy_mode or 'direct')
    else:
        expected = script.collate_segments if copy_mode == 'materialized' else script.collate_cached_segments
        assert val[0].loader.collate_fn is expected


@cuda
def test_reevaluation_restores_tf32_policy_order_and_bag_gating(harness, tmp_path):
    saved_evaluation(tmp_path, 'intent_memory', task_context_matmul_tf32=False, length_sorted_micro_batches=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    script.evaluate_existing(tmp_path)
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert harness.models[-1]['task_context_bag_text'] is False
    loader = [c[1] for c in harness.calls if c[0] == 'val'][0].loader
    lengths = [harness.dataset.lengths[ep] for ep in (5, 6, 7)]
    assert list(loader.batch_sampler) == length_sorted_batches(lengths, 2)


@cuda
def test_reevaluation_rejects_stale_best_checkpoint(harness, tmp_path):
    saved_evaluation(tmp_path, 'intent_memory', checkpoint_epoch=3)
    with pytest.raises(ValueError, match='does not match'):
        script.evaluate_existing(tmp_path)
    assert not (tmp_path / 'EVALUATION_COMPLETE').exists()
