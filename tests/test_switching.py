"""Switching protocol: live X-VLA and ALIGN alternate control (eval/switching.py)."""
import json
from collections import deque

import numpy as np
import pytest
import torch

from eval.switching import ALIGN, XVLA, SwitchingConfig, SwitchingController
from tests.test_expert_dataset import ControlledEnv, write_expert, patch_simulator
from tests.test_libero_evaluation_protocol import StreamModel, evaluator, saved_run  # noqa: F401


def xvla_chunk(start, close_at=None, size=30):
    """Absolute actions whose x encodes the global step; gripper +1 from close_at on."""
    chunk = np.zeros((size, 7), 'f4')
    chunk[:, 0] = np.arange(start, start + size) * .01
    chunk[:, 3] = np.pi
    chunk[:, 6] = -1.
    if close_at is not None:
        chunk[close_at:, 6] = 1.
    return chunk


class FakeXVLA:
    """NativeChunkPolicy contract: reset(), step() -> simulator action, .queue of the rest."""

    def __init__(self, chunks):
        self.chunks, self.queue, self.resets, self.calls = list(chunks), deque(), 0, 0
        self.texts = []

    def reset(self):
        self.resets += 1
        self.queue = deque()

    def step(self, obs, task_text, env):
        self.texts.append(task_text)
        if not self.queue:
            self.calls += 1
            self.queue.extend(self.chunks.pop(0) if self.chunks else xvla_chunk(1000))
        return self.queue.popleft()


def controller(chunks, length=100, **kwargs):
    return SwitchingController(SwitchingConfig(estimated_length=length, **kwargs), FakeXVLA(chunks), 'task')


def drive(ctrl, steps, align_gripper=1.):
    """Run the controller alone; ALIGN executes a constant simulator gripper."""
    log = []
    for step in range(steps):
        transition = ctrl.begin_step(step, None, None)
        if ctrl.actor == XVLA:
            gripper = ctrl.xvla_action()[6]
        else:
            gripper = align_gripper
        ctrl.end_step(step, gripper)
        log.append((step, ctrl.turn_index, ctrl.actor, transition))
    return log


def test_first_turn_ends_close_margin_steps_before_xvla_closes():
    ctrl = controller([xvla_chunk(0, close_at=25)])
    log = drive(ctrl, 16)
    assert [a for _, _, a, _ in log[:15]] == [XVLA] * 15
    assert log[15][1:] == (2, ALIGN, 'to_align')
    info = ctrl.summary(16)['turns'][0]
    assert info['reason'] == 'xvla_close_ahead' and info['close_in_steps'] == 10
    assert info['planned_close_step'] == 25 and not info['lookahead_limited']


def test_close_seen_late_in_a_new_chunk_switches_at_once_and_is_marked_limited():
    ctrl = controller([xvla_chunk(0), xvla_chunk(30, close_at=3)])
    log = drive(ctrl, 31)
    assert log[29][2] == XVLA and log[30][1:] == (2, ALIGN, 'to_align')
    info = ctrl.summary(31)['turns'][0]
    assert info['close_in_steps'] == 3 and info['lookahead_limited']


def test_first_turn_is_capped_at_the_fraction_of_the_estimated_length():
    ctrl = controller([xvla_chunk(0), xvla_chunk(30)], length=50, first_fraction=.4)
    log = drive(ctrl, 21)
    assert log[19][2] == XVLA and log[20][1:] == (2, ALIGN, 'to_align')
    assert ctrl.summary(21)['turns'][0]['reason'] == 'first_fraction_cap'


def test_full_turn_sequence_and_xvla_restarts_with_a_fresh_chunk():
    ctrl = controller([xvla_chunk(0, close_at=25), xvla_chunk(100, close_at=0)])
    log = drive(ctrl, 45)
    actors = [a for _, _, a, _ in log]
    assert actors == [XVLA] * 15 + [ALIGN] * 10 + [XVLA] * 10 + [ALIGN] * 10
    assert [t for *_, t in log if t] == ['start_xvla', 'to_align', 'to_xvla', 'to_align']
    assert ctrl.policy.resets == 2 and ctrl.policy.calls == 2
    turns = ctrl.summary(45)['turns']
    assert [(t['actor'], t['start'], t['end'], t['reason']) for t in turns] == [
        (XVLA, 0, 15, 'xvla_close_ahead'), (ALIGN, 15, 25, 'align_held_close'),
        (XVLA, 25, 35, 'return_steps_done'), (ALIGN, 35, 45, 'max_steps')]
    assert turns[2]['closed_steps'] == 10


def test_grasp_count_needs_consecutive_closed_commands_and_align_keeps_control_without_it():
    ctrl = controller([xvla_chunk(0, close_at=11)])
    for step in range(60):
        ctrl.begin_step(step, None, None)
        gripper = ctrl.xvla_action()[6] if ctrl.actor == XVLA else (1. if step % 5 else -1.)
        ctrl.end_step(step, gripper)
    summary = ctrl.summary(60)
    assert len(summary['turns']) == 2 and summary['turns'][1]['actor'] == ALIGN
    assert not summary['align_grasp_completed'] and not summary['reached_final_align_turn']


def test_success_is_attributed_to_the_turn_that_was_acting():
    ctrl = controller([xvla_chunk(0, close_at=25), xvla_chunk(100, close_at=0)])
    drive(ctrl, 40)
    assert ctrl.summary(40, first_success_step=39)['success_actor'] == ALIGN
    assert ctrl.summary(40, first_success_step=30)['success_turn'] == 3


@pytest.mark.parametrize('bad', [dict(estimated_length=0), dict(first_fraction=0), dict(grasp_steps=0),
                                 dict(return_steps=0), dict(close_margin=-1), dict(context='other')])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        SwitchingConfig(**dict(dict(estimated_length=10), **bad))


class ClosingModel(StreamModel):
    """ALIGN fake whose actions always close the gripper (dataset 0 = closed)."""
    def sample_actions(self, *args, **kwargs):
        out = torch.zeros(1, 4, 7)
        return out


def run_switching(evaluator, monkeypatch, context):
    import models.intention_stream as stream
    resumes = []
    def resume(self):
        resumes.append(self.cache.t)
        self.cache.snapshot = None
    monkeypatch.setattr(stream.IntentionStream, 'resume_human', resume)
    env, model = ControlledEnv(success_at=None), ClosingModel()
    xvla = FakeXVLA([xvla_chunk(0, close_at=25), xvla_chunk(100, close_at=0)])
    ctrl = SwitchingController(SwitchingConfig(estimated_length=100, context=context), xvla, 'task')
    result = evaluator.run_model_in_sim(env, model, torch.device('cpu'), np.zeros((100, 7), 'f4'),
        chunk_size=4, max_steps=45, use_camera=['image'], task_context_mode='handover', record_frames=False,
        expert_action_space='absolute_osc', switching=ctrl)
    return env, model, result, resumes


@pytest.mark.parametrize('context,freezes', [('refresh', 2), ('fixed', 1)])
def test_rollout_alternates_controllers_and_context_snapshots(evaluator, monkeypatch, context, freezes):
    env, model, result, resumes = run_switching(evaluator, monkeypatch, context)
    # Absolute OSC for X-VLA turns, delta OSC for ALIGN turns.
    assert env.modes == [False] * 15 + [True] * 10 + [False] * 10 + [True] * 10
    executed = np.asarray(env.steps)
    np.testing.assert_allclose(executed[:15, 0], np.arange(15) * .01)            # X-VLA chunk 1, live
    np.testing.assert_allclose(executed[25:35, 0], np.arange(100, 110) * .01)    # fresh X-VLA chunk
    np.testing.assert_array_equal(executed[:15, 6], -1.)    # X-VLA open stays open
    np.testing.assert_array_equal(executed[15:25, 6], 1.)   # ALIGN closes (+1 simulator)
    np.testing.assert_array_equal(executed[25:35, 6], 1.)   # X-VLA keeps it closed
    assert model.freeze_calls == freezes
    assert len(resumes) == (1 if context == 'refresh' else 0)
    assert result['switch_step'] == 15 and result['policy_eligible']
    turns = result['switching']['turns']
    assert [(t['actor'], t['start'], t['end']) for t in turns] == [
        (XVLA, 0, 15), (ALIGN, 15, 25), (XVLA, 25, 35), (ALIGN, 35, 45)]
    assert result['switching']['config']['context'] == context
    assert not result['success']


def test_refresh_snapshot_sees_the_return_move_but_fixed_keeps_the_first(evaluator, monkeypatch):
    payload_task = {}
    for context in ('refresh', 'fixed'):
        _, model, _, _ = run_switching(evaluator, monkeypatch, context)
        # Task tokens used by the final ALIGN turn (StreamModel encodes the observation index).
        payload_task[context] = float(model.payloads[-1][0, 0, 0])
    assert payload_task['fixed'] == 16.      # snapshot from the turn-2 handover observation
    assert payload_task['refresh'] == 36.    # re-snapshot at the turn-4 handover


def test_xvla_success_is_not_policy_success(evaluator, monkeypatch):
    env = ControlledEnv(success_at=30)
    ctrl = SwitchingController(SwitchingConfig(estimated_length=100), FakeXVLA(
        [xvla_chunk(0, close_at=25), xvla_chunk(100, close_at=0)]), 'task')
    result = evaluator.run_model_in_sim(env, ClosingModel(), torch.device('cpu'), np.zeros((100, 7), 'f4'),
        chunk_size=4, max_steps=45, use_camera=['image'], task_context_mode='handover', record_frames=False,
        switching=ctrl)
    assert result['episode_success'] and not result['success']
    assert result['switching']['success_actor'] == XVLA and result['switching']['xvla_completed_task']


def test_switching_requires_handover_context(evaluator):
    ctrl = controller([xvla_chunk(0)])
    with pytest.raises(ValueError, match='handover'):
        evaluator.run_model_in_sim(ControlledEnv(success_at=None), StreamModel(), torch.device('cpu'),
            np.zeros((100, 7), 'f4'), chunk_size=4, max_steps=10, use_camera=['image'],
            task_context_mode='dynamic', record_frames=False, switching=ctrl)


def patch_xvla(monkeypatch, chunks):
    import eval.eval_xvla_libero_native as native
    import eval.xvla_libero_adapter as adapter
    class Adapter:
        def __init__(self, *args, **kwargs):
            self.metadata = dict(checkpoint='fake-xvla')
    made = []
    def policy(adapter_instance, mode):
        made.append(mode)
        return FakeXVLA([c.copy() for c in chunks])
    monkeypatch.setattr(adapter, 'XVLALiberoAdapter', Adapter)
    monkeypatch.setattr(native, 'NativeChunkPolicy', policy)
    return made


def test_main_switching_records_protocol_turns_and_summary(evaluator, monkeypatch, tmp_path, saved_run):
    path, data, cfg = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)  # 5 steps
    env = ControlledEnv(success_at=None)
    patch_simulator(evaluator, monkeypatch, tmp_path, env, ClosingModel(), cfg)
    made = patch_xvla(monkeypatch, [xvla_chunk(0, close_at=12), xvla_chunk(100, close_at=0)])
    out = tmp_path / 'evaluation'
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
        '--out-dir', str(out), '--max-steps', '30', '--protocol', 'switching',
        '--switching-xvla-checkpoint', 'fake', '--switching-context', 'fixed', '--switching-first-fraction', '1',
        '--switching-close-margin', '10', '--switching-grasp-steps', '3', '--switching-return-steps', '4',
        '--task-context-mode', 'handover', '--no-video', '--no-plot', '--device', 'cpu'])
    report = json.loads((out / 'result.json').read_text())
    protocol = report['evaluation_protocol']
    assert protocol['protocol'] == 'switching' and protocol['switching']['context'] == 'fixed'
    assert protocol['switching']['xvla_metadata'] == dict(checkpoint='fake-xvla')
    assert made == ['author']
    episode = report['episodes'][0]
    turns = episode['switching']['turns']
    # X-VLA's close at step 12 is within the 10-step margin from step 2; grasp 3 steps; return 4 steps.
    assert [(t['actor'], t['start'], t['end']) for t in turns] == [
        (XVLA, 0, 2), (ALIGN, 2, 5), (XVLA, 5, 9), (ALIGN, 9, 30)]
    assert episode['switch_step'] == 2
    assert report['switching_summary']['reached_final_align_turn'] == 1
    assert report['switching_summary']['first_turn_end_reasons'] == {'xvla_close_ahead': 1}


@pytest.mark.parametrize('flags,delta,message', [
    ([], False, 'requires --switching-xvla-checkpoint'),
    (['--switching-xvla-checkpoint', 'x'], True, 'absolute_osc'),
    (['--switching-xvla-checkpoint', 'x', '--task-context-mode', 'freeze'], False, 'handover or dynamic'),
    (['--switching-xvla-checkpoint', 'x', '--task-context-mode', 'dynamic', '--switching-context', 'fixed'], False,
     'goes with'),
    (['--switching-xvla-checkpoint', 'x', '--switching-context', 'other'], False, 'invalid choice'),
    (['--switching-xvla-checkpoint', 'x', '--switching-grasp-steps', '0'], False, 'step counts'),
    (['--switching-xvla-checkpoint', 'x', '--physics-backend', 'warp'], False, 'mujoco only')])
def test_switching_preflight_rejects_invalid_contracts(evaluator, monkeypatch, tmp_path, saved_run, flags, delta,
                                                       message, capsys):
    path, data, _ = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)
    expert_args = [] if delta else ['--expert-data', str(expert)]
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: pytest.fail('must fail in preflight'))
    mode = [] if '--task-context-mode' in flags else ['--task-context-mode', 'handover']
    with pytest.raises(SystemExit):
        evaluator.main(['--checkpoint', str(path), '--data', str(data), '--out-dir', str(tmp_path / 'out'),
                        '--protocol', 'switching', '--preflight-only'] + expert_args + mode + flags)
    assert message in capsys.readouterr().err


def test_xvla_completion_in_turn_one_is_counted_as_xvla_and_not_policy(evaluator):
    ctrl = SwitchingController(SwitchingConfig(estimated_length=100), FakeXVLA([xvla_chunk(0, close_at=25)]), 'task')
    result = evaluator.run_model_in_sim(ControlledEnv(success_at=5), ClosingModel(), torch.device('cpu'),
        np.zeros((100, 7), 'f4'), chunk_size=4, max_steps=45, use_camera=['image'], task_context_mode='handover',
        record_frames=False, switching=ctrl)
    assert result['switching']['xvla_completed_task'] and result['switching']['success_turn'] == 1
    assert result['success_before_handover'] and not result['success'] and not result['policy_eligible']
    rows = [dict(success=False, switching=result['switching'])]
    summary = evaluator.summarize_switching(rows)
    assert summary['xvla_turn_success'] == 1 == summary['success_by_turn']['1']


def test_rollout_labels_each_executed_row_with_actor_and_control_mode(evaluator, monkeypatch):
    _, _, result, _ = run_switching(evaluator, monkeypatch, 'refresh')
    assert result['step_actor'].tolist() == ['xvla'] * 15 + ['align'] * 10 + ['xvla'] * 10 + ['align'] * 10
    assert result['absolute_rows'].tolist() == [True] * 15 + [False] * 10 + [True] * 10 + [False] * 10


def test_policy_error_after_handover_excludes_xvla_turns(evaluator):
    errors = np.arange(45, dtype=float)
    turns = [dict(actor='xvla', start=0, end=15), dict(actor='align', start=15, end=25),
             dict(actor='xvla', start=25, end=35), dict(actor='align', start=35, end=45)]
    expected = np.mean(np.r_[np.arange(15, 25), np.arange(35, 45)])
    assert evaluator._error_after_handover(errors, 15, dict(turns=turns)) == expected
    assert evaluator._error_after_handover(errors, 15, None) == np.mean(np.arange(15, 45))


def test_main_switching_saves_turn_labels_default_dir_and_summary_text(evaluator, monkeypatch, tmp_path, saved_run):
    path, data, cfg = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)
    patch_simulator(evaluator, monkeypatch, tmp_path, ControlledEnv(success_at=None), ClosingModel(), cfg)
    patch_xvla(monkeypatch, [xvla_chunk(0, close_at=12), xvla_chunk(100, close_at=0)])
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
        '--max-steps', '30', '--protocol', 'switching', '--switching-xvla-checkpoint', 'fake',
        '--switching-grasp-steps', '3', '--switching-return-steps', '4', '--switching-first-fraction', '1',
        '--task-context-mode', 'handover', '--no-video', '--no-plot', '--device', 'cpu'])
    out = path.parent / 'eval_switching_full_refresh_f1_m10_g3_r4'
    rollout = np.load(out / 'ep_1_rollout.npz')
    assert rollout['turn_starts'].tolist() == [0, 2, 5, 9]
    assert rollout['turn_actors'].tolist() == ['xvla', 'align', 'xvla', 'align']
    assert rollout['step_actor'][5:9].tolist() == ['xvla'] * 4 and rollout['absolute_rows'][5:9].all()
    summary = (out / 'summary.md').read_text()
    assert 'switching protocol' in summary and 'context=refresh' in summary and 'expert prefix' not in summary


def test_switching_requires_native_xvla_camera_size(evaluator, monkeypatch, tmp_path, saved_run, capsys):
    path, data, _ = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)
    with pytest.raises(SystemExit):
        evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
            '--protocol', 'switching', '--switching-xvla-checkpoint', 'x', '--task-context-mode', 'handover',
            '--render-size', '128', '--preflight-only', '--out-dir', str(tmp_path / 'o')])
    assert '256x256' in capsys.readouterr().err


def test_no_return_baseline_keeps_align_in_control_and_records_the_grasp():
    ctrl = controller([xvla_chunk(0, close_at=25)], schedule='no_return')
    log = drive(ctrl, 45)
    assert [a for _, _, a, _ in log] == [XVLA] * 15 + [ALIGN] * 30
    summary = ctrl.summary(45)
    assert len(summary['turns']) == 2 and summary['turns'][1]['grasp_completed_step'] == 25
    assert summary['align_grasp_completed'] and summary['reached_final_align_turn']
    assert summary['config']['schedule'] == 'no_return'


def test_xvla_grasp_baseline_hands_over_after_xvla_holds_the_close():
    ctrl = controller([xvla_chunk(0, close_at=25), xvla_chunk(30, close_at=0)], schedule='xvla_grasp')
    log = drive(ctrl, 45)
    # X-VLA executes closes at steps 25..34; after 10 closed steps ALIGN takes over at 35.
    assert [a for _, _, a, _ in log] == [XVLA] * 35 + [ALIGN] * 10
    turns = ctrl.summary(45)['turns']
    assert turns[0]['reason'] == 'xvla_held_close' and turns[0]['closed_steps'] == 10
    assert ctrl.summary(45)['align_grasp_completed'] is None


def test_xvla_grasp_baseline_falls_back_to_the_cap_without_a_close():
    ctrl = controller([xvla_chunk(0), xvla_chunk(30)], length=50, schedule='xvla_grasp')
    log = drive(ctrl, 25)
    assert log[19][2] == XVLA and log[20][1:] == (2, ALIGN, 'to_align')
    assert ctrl.summary(25)['turns'][0]['reason'] == 'first_fraction_cap'


def test_xvla_grasp_cap_waits_for_a_close_already_in_the_lookahead():
    ctrl = controller([xvla_chunk(0, close_at=28), xvla_chunk(30, close_at=0)], length=50, schedule='xvla_grasp')
    log = drive(ctrl, 45)
    assert [a for _, _, a, _ in log].index(ALIGN) == 38   # closes 28..37, not the step-20 cap


@pytest.mark.parametrize('schedule,turns', [('no_return', [(XVLA, 0, 2), (ALIGN, 2, 30)]),
                                            ('xvla_grasp', [(XVLA, 0, 22), (ALIGN, 22, 30)])])
def test_main_runs_baseline_schedules(evaluator, monkeypatch, tmp_path, saved_run, schedule, turns):
    path, data, cfg = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)
    model = ClosingModel()
    patch_simulator(evaluator, monkeypatch, tmp_path, ControlledEnv(success_at=None), model, cfg)
    patch_xvla(monkeypatch, [xvla_chunk(0, close_at=12), xvla_chunk(30, close_at=0)])
    out = tmp_path / schedule
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
        '--max-steps', '30', '--protocol', 'switching', '--switching-xvla-checkpoint', 'fake',
        '--switching-schedule', schedule, '--switching-first-fraction', '1', '--out-dir', str(out),
        '--task-context-mode', 'handover', '--no-video', '--no-plot', '--device', 'cpu'])
    report = json.loads((out / 'result.json').read_text())
    assert report['evaluation_protocol']['switching']['schedule'] == schedule
    episode = report['episodes'][0]['switching']
    assert [(t['actor'], t['start'], t['end']) for t in episode['turns']] == turns
    assert model.freeze_calls == 1
    assert f'schedule={schedule}' in (out / 'summary.md').read_text()


def test_dynamic_context_never_snapshots_and_keeps_inferring(evaluator, monkeypatch):
    import models.intention_stream as stream
    resumes = []
    monkeypatch.setattr(stream.IntentionStream, 'resume_human', lambda self: resumes.append(1))
    env, model = ControlledEnv(success_at=None), ClosingModel()
    ctrl = SwitchingController(SwitchingConfig(estimated_length=100, context='dynamic'),
                               FakeXVLA([xvla_chunk(0, close_at=25), xvla_chunk(100, close_at=0)]), 'task')
    result = evaluator.run_model_in_sim(env, model, torch.device('cpu'), np.zeros((100, 7), 'f4'),
        chunk_size=4, max_steps=45, use_camera=['image'], task_context_mode='dynamic', record_frames=False,
        switching=ctrl)
    assert model.freeze_calls == 0 and not resumes
    assert float(model.payloads[-1][0, 0, 0]) == 45.   # task tokens from the latest observation
    assert result['task_context_mode'] == 'dynamic'
    assert [(t['actor'], t['start']) for t in result['switching']['turns']] == [
        (XVLA, 0), (ALIGN, 15), (XVLA, 25), (ALIGN, 35)]
    with pytest.raises(ValueError, match='dynamic'):
        evaluator.run_model_in_sim(ControlledEnv(success_at=None), StreamModel(), torch.device('cpu'),
            np.zeros((100, 7), 'f4'), chunk_size=4, max_steps=10, use_camera=['image'],
            task_context_mode='handover', record_frames=False,
            switching=SwitchingController(SwitchingConfig(estimated_length=100, context='dynamic'),
                                          FakeXVLA([xvla_chunk(0)]), 'task'))


def test_main_dynamic_switching_defaults_context_and_marks_handovers_in_video(evaluator, monkeypatch, tmp_path,
                                                                              saved_run):
    path, data, cfg = saved_run
    expert = tmp_path / 'expert.h5'
    write_expert(expert)
    patch_simulator(evaluator, monkeypatch, tmp_path, ControlledEnv(success_at=None), ClosingModel(), cfg)
    patch_xvla(monkeypatch, [xvla_chunk(0, close_at=12), xvla_chunk(100, close_at=0)])
    frames = []
    monkeypatch.setattr(evaluator, 'save_video_3panel', lambda *a, **k: frames.append(k.get('turns')))
    out = tmp_path / 'dyn'
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--expert-data', str(expert),
        '--max-steps', '30', '--protocol', 'switching', '--switching-xvla-checkpoint', 'fake',
        '--switching-grasp-steps', '3', '--switching-return-steps', '4', '--switching-first-fraction', '1',
        '--task-context-mode', 'dynamic', '--no-plot', '--device', 'cpu', '--out-dir', str(out)])
    report = json.loads((out / 'result.json').read_text())
    assert report['evaluation_protocol']['switching']['context'] == 'dynamic'
    assert report['episodes'][0]['task_context_mode'] == 'dynamic'
    assert [t['start'] for t in frames[0]] == [0, 2, 5, 9]


def test_video_marks_every_handover(evaluator, tmp_path, monkeypatch):
    written = []
    class Writer:
        def append_data(self, frame): written.append(frame.copy())
        def close(self): pass
    import imageio
    monkeypatch.setattr(imageio, 'get_writer', lambda *a, **k: Writer())
    model = [np.full((32, 32, 3), 128, 'u1') for _ in range(30)]
    turns = [dict(turn=1, actor='xvla', start=0, end=10), dict(turn=2, actor='align', start=10, end=20),
             dict(turn=3, actor='xvla', start=20, end=30)]
    evaluator.save_video_3panel(model, model, model, str(tmp_path / 'v.mp4'), switch_step=10, turns=turns)
    border = lambda f: f[-2, 64 + 16].tolist()   # bottom edge of the model panel
    assert border(written[5]) == [128] * 3
    assert border(written[10]) == [255, 0, 0] and border(written[19]) == [255, 0, 0]
    assert border(written[20]) == [255, 160, 0] and border(written[29]) == [255, 160, 0]


def test_fixed_first_steps_cap_ignores_the_estimated_length():
    ctrl = controller([xvla_chunk(0), xvla_chunk(30)], length=1, first_steps=20)
    log = drive(ctrl, 21)
    assert log[19][2] == XVLA and log[20][1:] == (2, ALIGN, 'to_align')
    assert ctrl.summary(21)['turns'][0]['reason'] == 'first_fraction_cap'


def test_fixed_first_steps_still_switches_early_on_a_close_ahead():
    ctrl = controller([xvla_chunk(0, close_at=25)], length=1, first_steps=40)
    log = drive(ctrl, 16)
    assert log[15][1:] == (2, ALIGN, 'to_align')
    assert ctrl.summary(16)['turns'][0]['reason'] == 'xvla_close_ahead'


def test_live_handover_hands_over_exactly_at_the_cap_and_align_keeps_control():
    ctrl = controller([xvla_chunk(0, close_at=5), xvla_chunk(30, close_at=0)], length=1, first_steps=20,
                      schedule='live_handover')
    log = drive(ctrl, 60)
    assert [a for _, _, a, _ in log] == [XVLA] * 20 + [ALIGN] * 40   # no close-ahead trigger, no return turn
    turns = ctrl.summary(60)['turns']
    assert [(t['actor'], t['start'], t['end']) for t in turns] == [(XVLA, 0, 20), (ALIGN, 20, 60)]
    assert turns[0]['reason'] == 'first_fraction_cap'


@pytest.mark.parametrize('bad', [dict(first_steps=0), dict(schedule='other')])
def test_invalid_fixed_step_config(bad):
    with pytest.raises(ValueError):
        SwitchingConfig(**dict(dict(estimated_length=1), **bad))
