"""Audit regressions: context optimizer groups, multi-source split records, mmap release."""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from data.align_dataset import ALIGNDataset
from data.multi_dataset import MultiEpisodeDataset, dataset_sources, episode_key
from data.task_context_dataset import SCHEMA, json_hash, file_hash
import data.task_context_policy_dataset as policy_split


class Policy(torch.nn.Module):
    def __init__(self, trainable, summary_trainable, has_encoder=True):
        super().__init__()
        self.head = torch.nn.Linear(3, 3)
        observer = torch.nn.Module()
        if has_encoder:
            observer.encoder = torch.nn.Linear(3, 3).requires_grad_(trainable)
        observer.summary = torch.nn.Linear(3, 3).requires_grad_(summary_trainable)
        self.task_context = torch.nn.Module()
        self.task_context.observer = observer
        self.task_context.trainable, self.task_context.summary_trainable = trainable, summary_trainable
        self.task_context.initialization = 'pretrained'


@pytest.mark.parametrize('trainable,summary,names', [(True, False, ['policy', 'task_context_encoder']),
    (False, True, ['policy', 'task_context_summary']), (True, True, ['policy', 'task_context_encoder', 'task_context_summary'])])
def test_trainable_context_parameter_groups_build(trainable, summary, names):
    model = Policy(trainable, summary)
    groups = policy_split.policy_parameter_groups(model, 1e-3)
    assert [g['name'] for g in groups] == names
    assert {id(p) for g in groups for p in g['params']} == {id(p) for p in model.parameters() if p.requires_grad}
    assert [g['lr'] for g in groups[1:]] == pytest.approx([1e-4] * (len(names) - 1))
    torch.optim.AdamW(groups)


def test_summary_only_branch_without_encoder_uses_identity_fallback():
    groups = policy_split.policy_parameter_groups(Policy(False, True, has_encoder=False), 1e-3, task_context_summary_lr=5e-4)
    assert [(g['name'], g['lr']) for g in groups] == [('policy', 1e-3), ('task_context_summary', 5e-4)]


def write_source(root, name, episodes=2, length=10):
    data, cache = root / f'{name}.h5', root / f'{name}_cache'
    cache.mkdir()
    index = {'__meta__': dict(format='align-dinov2-per-camera-v2', source=str(data.resolve()), cameras=['image'])}
    rng = np.random.default_rng(len(name))
    with h5py.File(data, 'w') as h5:
        for i in range(episodes):
            key = f'ep_{i:06d}'
            g = h5.create_group(key)
            g.create_dataset('frames/image', data=np.zeros((length, 4, 4, 3), np.uint8))
            g['poses'] = np.zeros((length, 6), 'f4')
            g['actions'] = np.zeros((length, 7), 'f4')
            g['texts'] = json.dumps(['task'])
            g.attrs['initial_gripper'] = 0.
            np.save(cache / f'{key}.npy', rng.normal(size=(length, 257, 768)).astype('f4'))
            index[key] = dict(length=length, tokens=257, dim=768)
    (cache / 'index.json').write_text(json.dumps(index))
    return data, cache


@pytest.fixture
def multi(tmp_path):
    pairs = [write_source(tmp_path, name) for name in ('alpha', 'beta')]
    dataset = MultiEpisodeDataset(dataset_sources([p for p, _ in pairs], [c for _, c in pairs]),
                                  mode='head', cameras=['image'], traj_window=4)
    yield dataset, pairs
    dataset.close()


def write_manifest(path, dataset, pairs):
    keys = list(dataset._episode_keys)
    sources = []
    for data, cache in pairs:
        stat = data.resolve().stat()
        sources.append(dict(source=str(data.resolve()), source_stat=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                            cache_index_sha256=file_hash(cache / 'index.json')))
    m = dict(schema=SCHEMA, split=dict(train=keys[:2], development=keys[2:3], confirmation=keys[3:]),
             cameras=['image'], fps=20., episodes={k: dict(length=10) for k in keys}, sources=sources)
    m['manifest_sha256'] = json_hash(m)
    path.write_text(json.dumps(m))
    return m


def test_multi_source_split_record_describes_manifest_not_last_hdf5(multi, tmp_path, monkeypatch):
    dataset, pairs = multi
    path = tmp_path / 'manifest.json'
    m = write_manifest(path, dataset, pairs)
    hashed = []
    original = policy_split.file_hash
    monkeypatch.setattr(policy_split, 'file_hash', lambda p: hashed.append(str(p)) or original(p))
    train, val, record = policy_split.policy_episode_split(dataset, path, dict(target_manifest_sha256=m['manifest_sha256']))
    assert record['path'] == str(path.resolve()) and record['sha256'] == file_hash(path)
    assert not any(h.endswith('.h5') for h in hashed)
    assert record['sources'] == [str(p.resolve()) for p, _ in pairs]
    assert train == [0, 1] and val == [2] and record['manifest_sha256'] == m['manifest_sha256']
    # A record stored before the fix still resumes; real configuration changes do not.
    last = pairs[-1][0].resolve()
    legacy = {k: v for k, v in record.items() if k != 'sources'}
    legacy.update(path=str(last), sha256=file_hash(last))
    assert policy_split.policy_split_matches(legacy, record)
    assert policy_split.policy_split_matches(record, record)
    assert not policy_split.policy_split_matches(dict(legacy, path=str(pairs[0][0].resolve())), record)
    assert not policy_split.policy_split_matches(dict(legacy, train_episodes=record['train_episodes'][:1]), record)
    assert not policy_split.policy_split_matches(dict(legacy, manifest_sha256='0'), record)
    assert not policy_split.policy_split_matches(None, record)
    assert not policy_split.policy_split_matches(legacy, None)
    other = dict(record, path=str(tmp_path / 'other.json'))
    assert not policy_split.policy_split_matches(other, record)


def test_single_source_split_record_is_unchanged(tmp_path):
    keys = ['ep_000000', 'ep_000001', 'ep_000002']
    m = dict(schema=SCHEMA, split=dict(train=keys[:1], development=keys[1:2], confirmation=keys[2:]),
             cameras=['image'], fps=20., episodes={k: dict(length=5) for k in keys})
    m['manifest_sha256'] = json_hash(m)
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(m))
    dataset = SimpleNamespace(_episode_keys=keys, cameras=['image'], _get_episode_length=lambda i: 5)
    *_, record = policy_split.policy_episode_split(dataset, path)
    assert set(record) == {'path', 'sha256', 'manifest_sha256', 'train_episodes', 'development_episodes',
                           'confirmation_episodes', 'fps', 'cameras', 'evaluation_partition'}
    assert record['path'] == str(path.resolve()) and policy_split.policy_split_matches(dict(record), record)
    assert not policy_split.policy_split_matches(dict(record, sha256='0'), record)


def test_single_dataset_release_drops_only_that_mapping(tmp_path):
    data, cache = write_source(tmp_path, 'solo')
    with ALIGNDataset(str(data), mode='head', cameras=['image'], traj_window=4, dinov2_path=str(cache)) as ds:
        ds.release_episode(0)  # before any read: no cache yet
        ds._read_frames_dinov2(0, 0, 2), ds._read_frames_dinov2(1, 0, 2)
        assert list(ds._dinov2_memmaps) == [0, 1]
        ds.release_episode(0)
        ds.release_episode(0)
        assert list(ds._dinov2_memmaps) == [1]


def test_multi_dataset_release_maps_global_episode_to_source(multi):
    dataset, _ = multi
    for ep in range(4):
        dataset._read_frames_dinov2_view(ep, 0, 2)
    assert [list(d._dinov2_memmaps) for d in dataset.datasets] == [[0, 1], [0, 1]]
    dataset.release_episode(2)
    assert [list(d._dinov2_memmaps) for d in dataset.datasets] == [[0, 1], [1]]
    dataset.release_episode(1)
    assert [list(d._dinov2_memmaps) for d in dataset.datasets] == [[0], [1]]


class NonReleasingEpisodes:
    """Dense sampler stub that opens the source mmap but never evicts it itself."""
    chunk_size = 2

    def __init__(self, dataset, episodes):
        self.dataset, self.episodes = dataset, episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        frames = self.dataset._read_frames_dinov2_view(self.episodes[index], 0, 4)
        return dict(loss_anchor_mask=np.array([True, True, False, False]), frames_segment=frames,
                    states_segment=np.zeros((4, 3), np.float32), actions_segment=np.zeros((4, 3), np.float32),
                    text='t')


def test_sparse_history_item_releases_multi_dataset_mapping(multi):
    from training.plain_history_training import SparseHistoryEpisodes
    dataset, _ = multi
    sparse = SparseHistoryEpisodes(NonReleasingEpisodes(dataset, [1, 3]), 3)
    item = sparse[1]
    assert item['frames'].shape[1:] == (257, 768)
    assert dataset.datasets[1]._dinov2_memmaps is not None and 1 not in dataset.datasets[1]._dinov2_memmaps
    sparse[0]
    assert 1 not in dataset.datasets[0]._dinov2_memmaps


def test_sparse_history_falls_back_to_raw_handles():
    from training.plain_history_training import SparseHistoryEpisodes
    from tests.test_sparse_plain_history import Features
    from scripts.run_intention_ablation import CachedEpisodes
    features = Features()
    features._dinov2_memmaps = {0: 'handle', 1: 'handle'}
    SparseHistoryEpisodes(CachedEpisodes(features, [0, 1], 17, 42, False, 'episode', 4, 4), 3)[0]
    assert features._dinov2_memmaps == {1: 'handle'}
