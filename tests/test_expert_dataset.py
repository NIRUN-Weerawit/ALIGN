"""Absolute-OSC expert datasets: control mode, padding and evaluator wiring."""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from eval.expert_dataset import (ABSOLUTE_OSC, DELTA_OSC, dataset_action_space,
    dataset_gripper_from_simulator, osc_delta_mode, pad_expert_actions, set_osc_absolute)
from tests.test_libero_evaluation_protocol import Env, StreamModel, evaluator, saved_run  # noqa: F401


class ControlledEnv(Env):
    """robosuite rebuilds controllers (use_delta=True) on every reset."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.modes = []
        self._new_controller()
    def _new_controller(self):
        self.robots = [SimpleNamespace(controller=SimpleNamespace(use_delta=True, control_dim=6))]
    def reset(self):
        self._new_controller()
        return super().reset()
    def step(self, action):
        self.modes.append(self.robots[0].controller.use_delta)
        return super().step(action)


def absolute_actions(n):
    actions = np.zeros((n, 7), 'f4')
    actions[:, 0] = np.arange(1, n + 1) * .1
    actions[:, 3] = np.pi
    actions[:, 6] = 1.
    return actions


def test_padding_holds_the_final_absolute_goal_but_zero_delta_motion():
    actions = absolute_actions(3)
    padded = pad_expert_actions(actions, 5, ABSOLUTE_OSC)
    np.testing.assert_array_equal(padded[3:], np.repeat(actions[-1:], 2, 0))
    delta = pad_expert_actions(actions, 5, DELTA_OSC)
    np.testing.assert_array_equal(delta[3:, :6], 0.)
    np.testing.assert_array_equal(delta[3:, 6], 1.)
    np.testing.assert_array_equal(pad_expert_actions(actions, 2, ABSOLUTE_OSC), actions[:2])
    with pytest.raises(ValueError):
        pad_expert_actions(actions, 5, 'joint')


def test_action_space_marker_defaults_to_delta(tmp_path):
    with h5py.File(tmp_path / 'a.h5', 'w') as h5:
        assert dataset_action_space(h5) == DELTA_OSC
        h5.create_group('meta').create_dataset('action_space', data=ABSOLUTE_OSC)
        assert dataset_action_space(h5) == ABSOLUTE_OSC
        del h5['meta/action_space']
        h5['meta'].create_dataset('action_space', data='joint')
        with pytest.raises(ValueError, match='Unknown'):
            dataset_action_space(h5)


def test_controller_mode_helpers_and_gripper_convention():
    env = ControlledEnv()
    set_osc_absolute(env, True)
    with osc_delta_mode(env):
        assert env.robots[0].controller.use_delta
    assert not env.robots[0].controller.use_delta
    assert dataset_gripper_from_simulator(-1.) == 1. and dataset_gripper_from_simulator(1.) == 0.
    with pytest.raises(ValueError):
        dataset_gripper_from_simulator(.3)
    with pytest.raises(ValueError, match='OSC'):
        set_osc_absolute(SimpleNamespace(robots=[SimpleNamespace(controller=SimpleNamespace())]), True)


def test_absolute_replay_runs_in_absolute_mode_and_restores_delta(evaluator):
    env = ControlledEnv(success_at=None)
    actions = absolute_actions(3)
    result = evaluator.run_replay_in_sim(env, actions, max_steps=5, record_frames=False,
                                         initial_sim_state=np.zeros(3, 'f4'),
                                         expert_action_space=ABSOLUTE_OSC)
    assert env.modes == [False] * 5
    executed = np.asarray(env.steps)
    np.testing.assert_array_equal(executed[3:, :6], np.repeat(actions[-1:, :6], 2, 0))
    np.testing.assert_array_equal(executed[:, 6], -1.)  # dataset 1=open -> simulator -1
    assert env.robots[0].controller.use_delta
    assert not result['success']


@pytest.mark.parametrize('switch,absolute_steps', [(.5, 4), (0, 0)])
def test_policy_rollout_switches_to_delta_exactly_at_handover(evaluator, switch, absolute_steps):
    env = ControlledEnv(success_at=None)
    actions = absolute_actions(8)
    result = evaluator.run_model_in_sim(env, StreamModel(), torch.device('cpu'), actions,
        chunk_size=4, max_steps=8, switch_at=switch, use_camera=['image'],
        task_context_mode='dynamic', record_frames=False, expert_action_space=ABSOLUTE_OSC)
    assert result['switch_step'] == absolute_steps
    assert env.modes == [False] * absolute_steps + [True] * (8 - absolute_steps)
    np.testing.assert_array_equal(np.asarray(env.steps)[:absolute_steps, :6], actions[:absolute_steps, :6])


def test_native_policy_conversion_sees_delta_controller_during_absolute_prefix(evaluator):
    class Converting(StreamModel):
        def __init__(self):
            super().__init__();self.modes = []
        def to_libero_action(self, action, obs, env):
            self.modes.append(env.robots[0].controller.use_delta)
            return action
    env, model = ControlledEnv(success_at=None), Converting()
    evaluator.run_model_in_sim(env, model, torch.device('cpu'), absolute_actions(8),
        chunk_size=4, max_steps=8, switch_at=.5, use_camera=['image'],
        task_context_mode='dynamic', record_frames=False, expert_action_space=ABSOLUTE_OSC)
    assert model.modes == [True] * 8
    assert env.modes == [False] * 4 + [True] * 4


def write_expert(path, episodes=('ep_1',), text='task', initial_state=True):
    with h5py.File(path, 'w') as h5:
        for key in episodes:
            group = h5.create_group(key)
            group.create_dataset('actions', data=absolute_actions(5))
            group.create_dataset('poses', data=np.zeros((5, 6), 'f4'))
            group.create_dataset('texts', data=json.dumps([text]))
            if initial_state:
                group.create_dataset('initial_sim_state', data=np.zeros(3))
            group.create_group('frames').create_dataset('image', data=np.zeros((5, 4, 4, 3), 'u1'))
        meta = h5.create_group('meta')
        meta.create_dataset('action_space', data=ABSOLUTE_OSC)
        meta.create_dataset('source', data=json.dumps(dict(description='recorded')))


def patch_simulator(evaluator, monkeypatch, tmp_path, env, model, cfg):
    monkeypatch.setattr(evaluator, 'LIBERO_AVAILABLE', True)
    monkeypatch.setattr(evaluator, 'OffScreenRenderEnv', lambda **k: env)
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: (model, cfg))
    monkeypatch.setattr(evaluator, '_try_load_libero_task_list', lambda *a: ['task'])
    bddl = tmp_path / 'task.bddl';bddl.touch()
    monkeypatch.setattr(evaluator, 'get_bddl_path', lambda *a: str(bddl))


def test_main_uses_expert_data_for_prefix_while_base_data_selects_episodes(evaluator, monkeypatch, tmp_path, saved_run):
    path, data, cfg = saved_run
    expert = tmp_path / 'expert.h5';write_expert(expert)
    env = ControlledEnv(success_at=None)
    patch_simulator(evaluator, monkeypatch, tmp_path, env, StreamModel(), cfg)
    out = tmp_path / 'evaluation'
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
        '--out-dir', str(out), '--max-steps', '6', '--switch-at', '.4', '--task-context-mode', 'handover',
        '--no-video', '--no-plot', '--device', 'cpu'])
    report = json.loads((out / 'result.json').read_text())
    protocol = report['evaluation_protocol']
    assert protocol['expert_action_space'] == ABSOLUTE_OSC
    assert protocol['expert_data']['path'] == str(expert) and protocol['expert_data']['sha256']
    assert protocol['expert_data']['source'] == dict(description='recorded')
    assert protocol['episodes'][0]['demonstration_steps'] == 5
    assert protocol['episodes'][0]['initial_state_source'] == 'demonstration'
    # Replay: 6 absolute steps. Policy: int(5 * .4) = 2 absolute, then delta.
    assert env.modes == [False] * 6 + [False] * 2 + [True] * 4
    assert report['episodes'][0]['reference_steps'] == 5


@pytest.mark.parametrize('case', ['missing', 'text', 'sidecar', 'warp', 'noise', 'no_state'])
def test_invalid_expert_data_fails_in_preflight(evaluator, monkeypatch, tmp_path, saved_run, case):
    path, data, _ = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert, episodes=() if case == 'missing' else ('ep_1',),
                 text='other task' if case == 'text' else 'task', initial_state=case != 'no_state')
    flags = dict(missing=[], text=[], no_state=[], warp=['--physics-backend', 'warp'], noise=['--noise-std', '.05'],
                 sidecar=['--initial-states', str(tmp_path / 'states.npz')])[case]
    np.savez(tmp_path / 'states.npz', ep_1=np.zeros(3))
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: pytest.fail('must fail in preflight'))
    with pytest.raises(SystemExit):
        evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
                        '--out-dir', str(tmp_path / 'out'), '--preflight-only'] + flags)


def test_delta_expert_with_plain_source_name_is_accepted(evaluator, monkeypatch, tmp_path, saved_run):
    path, data, _ = saved_run
    expert = tmp_path / 'delta.h5'
    with h5py.File(data, 'r') as source, h5py.File(expert, 'w') as h5:
        source.copy(source['ep_1'], h5, 'ep_1')
        h5.create_group('meta').create_dataset('source', data='nvidia/LIBERO_LeRobot_v3')
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: pytest.fail('preflight must not load model'))
    out = tmp_path / 'out'
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
                    '--out-dir', str(out), '--preflight-only'])
    protocol = json.loads((out / 'preflight.json').read_text())['protocol']
    assert protocol['expert_action_space'] == DELTA_OSC
    assert protocol['expert_data']['source'] == 'nvidia/LIBERO_LeRobot_v3'
