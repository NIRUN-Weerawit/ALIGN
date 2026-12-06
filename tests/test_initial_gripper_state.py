"""initial_gripper_state: the policy's previous-gripper-command input at t = 0.

LIBERO demonstrations start open (first action 1) but record no initial_gripper attr, so the causal
fallback used 0.0 (closed) at t = 0. New policy runs default to 'open'; configs without the key
(every existing checkpoint/manifest) resolve to 'closed'. Frozen observers keep 0.0 at t = 0.
"""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from data.align_dataset import ALIGNDataset
from data.gripper_state import initial_gripper_value
from scripts.run_intention_ablation import CachedEpisodes, collate_segments, legacy_resume_defaults
from training.cached_loading import collate_cached_segments
from tests.test_task_context_policy import bundle, FakeVision  # noqa: F401
from tests.test_policy_temporal_input import make_model, with_text, episode
from tests.test_task_context_dropout import run_main_until_data, BAG_CLI

N = 12


def libero_actions():
    actions = np.zeros((N, 7), np.float32)
    actions[:5, 6] = 1  # open, then close at t = 5
    return actions


def open_dataset(f, group):
    dataset = object.__new__(ALIGNDataset)
    dataset._h5, dataset._single_episode, dataset._has_actions = f, False, True
    dataset._episode_keys, dataset._ep_pose_offsets = [group.name.strip('/')], [0]
    dataset._get_episode_length = lambda ep: N
    dataset._read_frames_dinov2 = lambda ep, start, count, **kwargs: np.zeros((count, 2, 3), np.float32)
    dataset._read_poses = lambda ep, start, count: np.tile(np.arange(6, dtype=np.float32), (count, 1))
    dataset._read_text = lambda ep: 'open the drawer'
    return dataset


@pytest.fixture
def libero(tmp_path):
    with h5py.File(tmp_path / 'libero.h5', 'w') as f:
        group = f.create_group('ep_000000')
        group['actions'] = libero_actions()  # no 'gripper' dataset, no initial_gripper attr
        yield open_dataset(f, group), group


def items(dataset, state, **kwargs):
    data = CachedEpisodes(dataset, [0], 20, 42, False, 'episode', 4, 4, **kwargs)
    data.initial_gripper_state = state
    return data[0]


def test_resolution_of_the_setting():
    assert initial_gripper_value({}) == initial_gripper_value(None) == 0.0  # legacy configs
    assert initial_gripper_value(dict(initial_gripper_state='closed')) == 0.0
    assert initial_gripper_value(dict(initial_gripper_state='open')) == 1.0
    with pytest.raises(ValueError, match='initial_gripper_state'):
        initial_gripper_value(dict(initial_gripper_state='half'))


def test_training_states_legacy_closed_and_new_open(libero):
    dataset, _ = libero
    previous = libero_actions()[:-1, 6]
    legacy = CachedEpisodes(dataset, [0], 20, 42, False, 'episode', 4, 4)[0]  # constructor default
    assert legacy['states_segment'][0, 6] == 0.0 and 'observer_states_segment' not in legacy
    np.testing.assert_array_equal(legacy['states_segment'][1:, 6], previous)
    np.testing.assert_array_equal(items(dataset, 'closed')['states_segment'], legacy['states_segment'])
    new = items(dataset, 'open')
    assert new['states_segment'][0, 6] == 1.0
    np.testing.assert_array_equal(new['states_segment'][1:, 6], previous)  # t >= 1: last executed command
    np.testing.assert_array_equal(new['states_segment'][:, :6], legacy['states_segment'][:, :6])
    # The frozen observer keeps exactly the legacy input.
    np.testing.assert_array_equal(new['observer_states_segment'], legacy['states_segment'])
    np.testing.assert_array_equal(dataset._read_poses_gripper(0, 0, 3), [0, 1, 1])
    np.testing.assert_array_equal(dataset._read_poses_gripper(0, 0, 3, initial_gripper=1.), [1, 1, 1])
    np.testing.assert_array_equal(dataset._read_poses_gripper(0, 4, 3, initial_gripper=1.), [1, 1, 0])


def test_legacy_zero_recorded_attr_and_measured_gripper_keep_their_meaning(libero):
    dataset, group = libero
    zero = items(dataset, 'open', gripper_state_source='legacy_zero')
    assert not zero['states_segment'][:, 6].any() and 'observer_states_segment' not in zero
    group.attrs['initial_gripper'] = 0.  # an explicit episode attr wins over the configured default
    assert items(dataset, 'open')['states_segment'][0, 6] == 0.
    del group.attrs['initial_gripper']
    group['gripper'] = np.full(N, .3, np.float32)  # measured gripper: the setting does not apply
    measured = items(dataset, 'open')
    np.testing.assert_allclose(measured['states_segment'][:, 6], .3)
    np.testing.assert_array_equal(measured['observer_states_segment'], measured['states_segment'])


def test_multi_dataset_forwards_the_initial_value(libero):
    from data.multi_dataset import MultiEpisodeDataset
    dataset, _ = libero
    multi = object.__new__(MultiEpisodeDataset)
    multi.locations = [(dataset, 0)]
    assert multi._read_poses_gripper(0, 0, 2)[0] == 0. and multi._read_poses_gripper(0, 0, 2, initial_gripper=1.)[0] == 1.


@pytest.mark.parametrize('collate', [collate_segments, collate_cached_segments])
def test_collators_keep_the_observer_copy(libero, collate):
    dataset, _ = libero
    batch = collate([items(dataset, 'open'), items(dataset, 'open')])
    assert batch['states_segment'][:, 0, 6].tolist() == [1., 1.]
    assert batch['observer_states_segment'][:, 0, 6].tolist() == [0., 0.]
    assert 'observer_states_segment' not in collate([items(dataset, 'closed')])


# ---------------------------------------------------------------- model split
def open_and_closed(state):
    closed, opened = state.clone(), state.clone()
    closed[:, 0, 6], opened[:, 0, 6] = 0., 1.
    return opened, closed


@pytest.mark.parametrize('kind', ['bag', 'baseline', 'student'])
@pytest.mark.parametrize('temporal_input', ['plain', 'observer_summary'])
def test_observer_reads_the_legacy_state_and_plain_projection_the_policy_state(monkeypatch, bundle, kind, temporal_input):
    model = with_text(make_model(monkeypatch, bundle, kind, temporal_input)).eval()
    patches, cls, state, lengths, ticks = episode()
    opened, closed = open_and_closed(state)
    with torch.no_grad():
        legacy = model.context_sequence(patches, cls, closed, lengths, ticks)
        assert torch.equal(model.context_sequence(patches, cls, closed, lengths, ticks, observer_states=closed), legacy)
        split = model.context_sequence(patches, cls, opened, lengths, ticks, observer_states=closed)
        everything_open = model.context_sequence(patches, cls, opened, lengths, ticks)
    assert torch.equal(split[..., :-1, :], legacy[..., :-1, :])  # observer task/execution tokens unchanged
    if temporal_input == 'plain':
        assert torch.equal(split[..., -1, :], everything_open[..., -1, :])  # policy-owned projection reads 1.0
        assert not torch.equal(split[..., -1, :], legacy[..., -1, :])
    else:
        assert torch.equal(split, legacy)  # observer summaries feed the policy temporal encoder


def test_observer_only_context_without_policy_temporal_ignores_the_policy_state(monkeypatch, bundle):
    model = make_model(monkeypatch, bundle, 'student', 'observer_summary', policy_temporal_mamba=False).eval()
    patches, cls, state, lengths, ticks = episode()
    opened, closed = open_and_closed(state)
    with torch.no_grad():
        assert torch.equal(model.context_sequence(patches, cls, opened, lengths, ticks, observer_states=closed),
                           model.context_sequence(patches, cls, closed, lengths, ticks))


@pytest.mark.parametrize('kind', ['bag', 'student'])
@pytest.mark.parametrize('temporal_input', ['plain', 'observer_summary'])
def test_stream_matches_the_split_sequence(monkeypatch, bundle, kind, temporal_input):
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', False)
    model = with_text(make_model(monkeypatch, bundle, kind, temporal_input)).eval()
    patches, cls, state, lengths, ticks = episode()
    opened, closed = open_and_closed(state)
    with torch.no_grad():
        context = model.context_sequence(patches, cls, opened, lengths, ticks, observer_states=closed)
        raw, cache = torch.cat([patches, cls], -2), None
        for t in range(7):
            extra = dict(observer_state=closed[:, 0]) if t == 0 else {}
            z_v, z_s, _, cache, online = model.encode_step(raw[:, t], opened[:, t], cache, produce_intent=True, **extra)
            torch.testing.assert_close(online, context[:, t], atol=3e-5, rtol=3e-5)
            if t == 0:
                assert torch.equal(z_s, model.state_encoder(opened[:, 0]))  # policy state encoder reads 1.0
                assert torch.equal(cache.last_frame[1][..., -1:],
                                   model.task_context.frame_inputs(patches[:, :1], cls[:, :1], closed[:, :1], ticks[:, :1] / 20.)[1][..., -1:])
            else:
                assert cache.last_policy_frame is None


def test_trainer_routes_the_observer_copy(monkeypatch, bundle):
    import data.teacher_policy_context as teacher
    from training.train_intention import train_v4_epoch, validate
    torch.set_num_threads(2)
    model = make_model(monkeypatch, bundle, 'bag', 'plain')
    calls, original = [], teacher.policy_context_sequence

    def record(model, patches, cls, states, lengths, ticks, batch, observer_states=None):
        calls.append((states[:, 0, 6].clone(), None if observer_states is None else observer_states[:, 0, 6].clone()))
        return original(model, patches, cls, states, lengths, ticks, batch, observer_states)

    monkeypatch.setattr(teacher, 'policy_context_sequence', record)
    states = torch.randn(2, 9, 7)
    states[:, 0, 6] = 1.
    observer = states.clone()
    observer[:, 0, 6] = 0.
    batch = dict(frames_segment=torch.randn(2, 9, 257, 768), states_segment=states, observer_states_segment=observer,
                 actions_segment=torch.rand(2, 9, 7), segment_len=torch.tensor([9, 7]),
                 observation_timesteps=torch.arange(9.).expand(2, -1), texts=['bowl', 'stove'])
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type='diffusion', skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    train_v4_epoch(model, [batch], optimizer, torch.device('cpu'), args)
    validate(model, [batch], torch.device('cpu'), args)
    assert len(calls) == 2
    for policy, observed in calls:
        assert policy.tolist() == [1., 1.] and observed.tolist() == [0., 0.]


# ---------------------------------------------------------------- evaluator
class RecordingStream:
    history_size = 1
    intention_encoder = None
    use_memory_bank = False
    text_condition = None
    head_type = 'diffusion'

    def __init__(self):
        self.calls = []
        self.task_context = SimpleNamespace(freeze_task=lambda cache: None)

    def encode_step(self, frames, state, cache, produce_intent=False, observer_state=None):
        self.calls.append((state[0, 6].item(), None if observer_state is None else observer_state[0, 6].item(),
                           None if observer_state is None else torch.equal(observer_state[:, :6], state[:, :6])))
        cache = cache or SimpleNamespace(last_task=state.new_zeros(1, 4, 2))
        return state[:, :2], state, state[:, :1], cache, state.new_zeros(1, 5, 2)

    def condition_actions(self, visual, state, intent, **kwargs):
        return visual, state, intent

    def sample_actions(self, *args, **kwargs):
        out = torch.zeros(1, 4, 7)
        out[:, :, 6] = 1
        return out


@pytest.fixture
def evaluator(monkeypatch):
    import eval.eval_libero_v4_trajectory as module
    monkeypatch.setattr(module, 'get_sim_frame', lambda *a, **k: np.zeros((4, 4, 3), dtype='u1'))
    return module


@pytest.mark.parametrize('policy,observer,first', [(0., 0., (0., None, None)), (1., 0., (1., 0., True)),
                                                   (0., None, (0., None, None))])
def test_evaluator_initial_state(evaluator, policy, observer, first):
    from tests.test_libero_evaluation_protocol import Env
    model = RecordingStream()
    evaluator.run_model_in_sim(Env(success_at=None), model, torch.device('cpu'), np.zeros((6, 7), 'f4'),
        chunk_size=4, max_steps=4, switch_at=0, task_context_mode='dynamic', use_camera=['image'],
        record_frames=False, initial_gripper=policy, observer_initial_gripper=observer)
    assert model.calls[0] == first
    assert all(observed is None for _, observed, _ in model.calls[1:])  # t >= 1: one shared state
    assert [g for g, _, _ in model.calls[1:]] == [1., 1., 1.]  # executed open command


def test_evaluator_resolves_the_checkpoint_setting_per_episode(evaluator, tmp_path):
    with h5py.File(tmp_path / 'expert.h5', 'w') as f:
        for key in ('plain', 'measured'):
            group = f.create_group(key)
            group['frames/image'] = np.zeros((N, 4, 4, 3), 'u1')
            group['poses'] = np.zeros((N, 6), 'f4')
            group['actions'] = libero_actions()
        f['measured/gripper'] = np.full(N, .3, 'f4')
    plain = evaluator.load_trajectory(str(tmp_path / 'expert.h5'), 'plain', ['image'])
    measured = evaluator.load_trajectory(str(tmp_path / 'expert.h5'), 'measured', ['image'])
    assert plain['states'][0, 6] == 0. and not plain['initial_gripper_recorded']  # observer value stays legacy
    for cfg, expected in (({}, 0.), (dict(initial_gripper_state='closed'), 0.), (dict(initial_gripper_state='open'), 1.)):
        assert evaluator.episode_policy_initial_gripper(plain, initial_gripper_value(cfg)) == expected
        assert evaluator.episode_policy_initial_gripper(measured, initial_gripper_value(cfg)) == pytest.approx(.3)


# ---------------------------------------------------------------- runner config / resume
COMMON = ['--task-context-split-manifest', 'split.json', '--task-context-fusion', 'aci', '--temporal-sampling',
          'episode', '--head-type', 'diffusion', '--gripper-state-source', 'causal', '--cameras', 'image',
          '--vision-backbone', 'dinov2_vitb14', '--batch-size', '1', '--variants', 'context_no_memory',
          '--policy-temporal-mamba', *BAG_CLI]


def test_new_runs_record_open_and_legacy_manifests_resume_closed(monkeypatch, bundle, tmp_path):
    from scripts.run_intention_ablation import parse_args
    assert parse_args(['--output', 'example']).initial_gripper_state == 'open'
    assert legacy_resume_defaults({})['initial_gripper_state'] == 'closed'
    out = tmp_path / 'run'
    common = ['--task-context-checkpoint', str(bundle), *COMMON]
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), *common])
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['initial_gripper_state'] == 'open'  # recorded; variant/checkpoint configs copy the manifest
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), '--resume'])
    assert json.loads((out / 'manifest.json').read_text())['initial_gripper_state'] == 'open'
    del manifest['initial_gripper_state']  # a manifest written before the setting existed
    (out / 'manifest.json').write_text(json.dumps(manifest))
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), '--resume'])
    assert json.loads((out / 'manifest.json').read_text())['initial_gripper_state'] == 'closed'
    (out / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='mismatch: initial_gripper_state'):
        run_main_until_data(monkeypatch, bundle, ['--output', str(out), '--resume', '--initial-gripper-state', 'open'])


def test_legacy_zero_records_closed_and_rejects_open():
    from scripts.run_intention_ablation import parse_args
    common = ['--output', 'example', '--variants', 'no_intent_no_memory']
    assert parse_args(common + ['--gripper-state-source', 'legacy_zero']).initial_gripper_state == 'closed'
    assert parse_args(common + ['--initial-gripper-state', 'closed']).initial_gripper_state == 'closed'
    with pytest.raises(SystemExit):
        parse_args(common + ['--gripper-state-source', 'legacy_zero', '--initial-gripper-state', 'open'])


class _OnlySetupMonkeypatch:
    """Forward to monkeypatch, but keep the recording CachedEpisodes installed by the caller."""

    def __init__(self, monkeypatch):
        self._monkeypatch = monkeypatch

    def __getattr__(self, name):
        return getattr(self._monkeypatch, name)

    def setattr(self, target, name, *args, **kwargs):
        if name == 'CachedEpisodes':
            return None
        return self._monkeypatch.setattr(target, name, *args, **kwargs)


def run_main_until_loaders(monkeypatch, bundle, argv):
    """Drive main() past the lines that configure the training/validation data, then stop."""
    import scripts.run_intention_ablation as runner
    from tests.test_task_context_dropout import StopAfterResumeChecks
    created = []

    def record(*args, **kwargs):
        created.append(SimpleNamespace(args=args, kwargs=kwargs))
        return created[-1]

    def stop(*args, **kwargs):
        raise StopAfterResumeChecks
    monkeypatch.setattr(runner, 'CachedEpisodes', record)
    monkeypatch.setattr(runner, 'episode_lengths', stop)  # first call after the data attributes are set
    run_main_until_data(_OnlySetupMonkeypatch(monkeypatch), bundle, argv)
    assert len(created) == 2  # train, validation
    return created


def test_main_applies_the_setting_to_the_training_data(monkeypatch, bundle, tmp_path):
    out = tmp_path / 'run'
    common = ['--task-context-checkpoint', str(bundle), *COMMON]
    created = run_main_until_loaders(monkeypatch, bundle, ['--output', str(out), *common])
    assert [data.initial_gripper_state for data in created] == ['open', 'open']
    manifest = json.loads((out / 'manifest.json').read_text())
    del manifest['initial_gripper_state']  # a manifest written before the setting existed
    (out / 'manifest.json').write_text(json.dumps(manifest))
    created = run_main_until_loaders(monkeypatch, bundle, ['--output', str(out), '--resume'])
    assert [data.initial_gripper_state for data in created] == ['closed', 'closed']


class _StopAtLoader(Exception):
    pass


@pytest.mark.parametrize('saved,expected', [({}, 'closed'), (dict(initial_gripper_state='open'), 'open')])
def test_evaluate_existing_restores_the_setting(monkeypatch, tmp_path, saved, expected):
    import scripts.run_intention_ablation as runner
    import data.teacher_policy_context as teacher
    dataset = SimpleNamespace(_episode_keys=['ep_0', 'ep_1'], _get_episode_length=lambda ep: 20)
    manifest = dict(data='fake.h5', cache='fake.cache', cameras=['image'], segment_length=20, seed=42,
                    temporal_sampling='episode', chunk_size=4, batch_size=1, history_size=1, head_type='diffusion',
                    train_episodes=['ep_0'], val_episodes=['ep_1'], task_context_teacher_provenance=None,
                    gripper_state_source='causal', **saved)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    (tmp_path / 'summary.json').write_text(json.dumps({}))
    seen = []

    def loader(data, **kwargs):
        seen.append(data)
        raise _StopAtLoader
    monkeypatch.setattr(runner, 'open_datasets', lambda *a, **k: dataset)
    monkeypatch.setattr(teacher, 'load_policy_teacher_targets', lambda *a, **k: None)
    monkeypatch.setattr(runner, 'DataLoader', loader)
    with pytest.raises(_StopAtLoader):
        runner.evaluate_existing(tmp_path)
    assert seen[0].initial_gripper_state == expected


@pytest.mark.parametrize('saved,expected', [({}, 'closed'), (dict(initial_gripper_state='open'), 'open')])
def test_fixed_split_evaluation_reads_the_checkpoint_setting(monkeypatch, tmp_path, saved, expected):
    import data.align_dataset as align_dataset
    import training.train_intention as train_intention
    from training.task_context_policy_evaluation import evaluate_fixed_split
    keys = ['ep_0', 'ep_1', 'ep_2']
    monkeypatch.setattr(align_dataset, 'ALIGNDataset',
                        lambda *a, **k: SimpleNamespace(_episode_keys=keys, close=lambda: None))
    seen = []

    def validate(model, loader, device, args):
        seen.append(loader)
        return 0., 0., {}
    monkeypatch.setattr(train_intention, 'validate', validate)
    cfg = dict(cache=str(tmp_path), chunk_size=4, seed=42, history_size=1, head_type='diffusion',
               task_context_split=dict(cameras=['image'], train_episodes=['ep_0'], development_episodes=['ep_1'],
                                       confirmation_episodes=['ep_2'], manifest_sha256='s'), **saved)
    evaluate_fixed_split(None, cfg, ['fake.h5'], 1, 1, torch.device('cpu'))
    dataset = seen[0].loader.dataset if hasattr(seen[0], 'loader') else seen[0].dataset
    assert dataset.initial_gripper_state == expected


@pytest.mark.parametrize('saved,policy,observer', [({}, 0., None), (dict(initial_gripper_state='closed'), 0., None),
                                                   (dict(initial_gripper_state='open'), 1., 0.)])
def test_evaluator_main_uses_the_checkpoint_setting(evaluator, monkeypatch, tmp_path, saved, policy, observer):
    from tests.test_libero_evaluation_protocol import Env, config
    cfg = dict(config(), **saved)
    path = tmp_path / 'checkpoint.pt'
    torch.save(dict(config=cfg), path)
    data = tmp_path / 'libero_goal.h5'
    with h5py.File(data, 'w') as f:
        for name in ['ep_0', 'ep_1', 'ep_2']:
            g = f.create_group(name)
            g.create_dataset('actions', data=libero_actions()[:6])
            g.create_dataset('poses', data=np.zeros((6, 6), 'f4'))
            g.create_dataset('texts', data=json.dumps(['task']))
            g.create_group('frames').create_dataset('image', data=np.zeros((6, 4, 4, 3), 'u1'))
    model = RecordingStream()
    monkeypatch.setattr(evaluator, 'LIBERO_AVAILABLE', True)
    monkeypatch.setattr(evaluator, 'OffScreenRenderEnv', lambda **k: Env(success_at=None))
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: (model, cfg))
    monkeypatch.setattr(evaluator, '_try_load_libero_task_list', lambda *a: ['task'])
    bddl = tmp_path / 'task.bddl'
    bddl.touch()
    monkeypatch.setattr(evaluator, 'get_bddl_path', lambda *a: str(bddl))
    out = tmp_path / 'evaluation'
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--out-dir', str(out), '--max-steps', '4',
                    '--switch-at', '0', '--task-context-mode', 'dynamic', '--no-video', '--no-plot', '--device', 'cpu'])
    first = model.calls[0]
    assert first[0] == policy and first[1] == observer
    assert all(observed is None for _, observed, _ in model.calls[1:])
    report = json.loads((out / 'result.json').read_text())
    recorded = report['evaluation_protocol']['policy_initial_gripper']
    assert recorded['state'] == saved.get('initial_gripper_state', 'closed') and recorded['value'] == policy


def test_alternative_evaluators_refuse_open_checkpoints(monkeypatch):
    import sys
    import eval.eval_libero_v4_async as async_eval
    monkeypatch.setattr(async_eval, 'load_intention_model', lambda *a: (None, dict(initial_gripper_state='open')))
    monkeypatch.setattr(async_eval, 'LIBERO_AVAILABLE', True)
    monkeypatch.setattr(sys, 'argv', ['async', '--data', 'x.h5', '--checkpoint', 'c.pt', '--device', 'cpu'])
    with pytest.raises(SystemExit, match='initial_gripper_state'):
        async_eval.main()
