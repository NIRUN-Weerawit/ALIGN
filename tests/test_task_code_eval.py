"""Phase 2 task-code interventions: donor map, argument validation, goal matrix, evaluator wiring."""
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from eval.task_code import (DEFAULT_DONOR_MAP, LIBERO_GOAL_INSTRUCTIONS, GoalMatrix,
    apply_task_code, check_goal_matrix_tasks, check_goal_matrix_true_task, load_donor_map,
    model_uses_task_text, normalize_instruction, policy_task_texts, resolve_donor_map_path,
    task_code_summary, validate_task_code_args)
from tests.test_libero_evaluation_protocol import Env, StreamModel

# The pre-registered Phase 2 map; this test fails if the file is edited.
PREREGISTERED = {
    'put the bowl on the stove': 'put the bowl on the plate',
    'put the bowl on the plate': 'put the bowl on top of the cabinet',
    'put the bowl on top of the cabinet': 'open the top drawer and put the bowl inside',
    'open the top drawer and put the bowl inside': 'put the bowl on the stove',
    'put the wine bottle on top of the cabinet': 'put the wine bottle on the rack',
    'put the wine bottle on the rack': 'put the wine bottle on top of the cabinet',
    'turn on the stove': 'push the plate to the front of the stove',
    'push the plate to the front of the stove': 'turn on the stove',
    'open the middle drawer of the cabinet': 'put the cream cheese in the bowl',
    'put the cream cheese in the bowl': 'open the middle drawer of the cabinet',
}


def write_map(tmp_path, mapping, name='donors.json'):
    path = tmp_path / name
    path.write_text(json.dumps(mapping))
    return path


# ---------------------------------------------------------------- donor map

def test_preregistered_donor_map_is_the_fixed_derangement_over_all_goal_tasks():
    donors = load_donor_map(DEFAULT_DONOR_MAP)
    raw = json.loads(resolve_donor_map_path(DEFAULT_DONOR_MAP).read_text())
    comment = raw['_comment'].lower()
    assert 'pre-registered' in comment and 'must not change after phase 2 evaluation starts' in comment
    assert donors.donors == PREREGISTERED
    assert set(donors.donors) == set(LIBERO_GOAL_INSTRUCTIONS)
    assert sorted(donors.donors.values()) == sorted(LIBERO_GOAL_INSTRUCTIONS)
    assert all(key != value for key, value in donors.donors.items())
    assert len(donors.sha256) == 64
    donors.check_covers(LIBERO_GOAL_INSTRUCTIONS)


def test_donor_lookup_uses_the_evaluator_instruction_and_raw_dataset_forms():
    donors = load_donor_map(DEFAULT_DONOR_MAP)
    raw_texts = json.dumps(['put the bowl on the plate', 'complete the put the bowl on the plate task'])
    for form in ('put the bowl on the plate', '  Put the  bowl on the PLATE ', raw_texts, raw_texts.encode(),
                 'put_the_bowl_on_the_plate'):
        assert donors.donor_for(form) == 'put the bowl on top of the cabinet'
    with pytest.raises(KeyError):
        donors.donor_for('pick up the black bowl')
    with pytest.raises(ValueError, match='does not cover'):
        donors.check_covers(['put the bowl on the plate', 'pick up the black bowl'])


def test_normalize_instruction():
    assert normalize_instruction('["turn on the stove", "complete the turn on the stove task"]') == 'turn on the stove'
    assert normalize_instruction(b'Turn_On_the_stove') == 'turn on the stove'
    assert normalize_instruction('[not json') == '[not json'
    with pytest.raises(TypeError):
        normalize_instruction(3)


@pytest.mark.parametrize('mapping,match', [
    ({'a b': 'a b', 'c d': 'e f', 'e f': 'c d'}, 'map to themselves'),
    ({'a b': 'c d', 'c d': 'c d'}, 'map to themselves'),
    ({'a b': 'c d', 'c d': 'x y'}, 'not tasks of the map'),
    ({'a b': 'c d', 'c d': 'a b', 'e f': 'a b'}, 'more than once'),
    ({'a b': 'c d', 'A  B': 'a b', 'c d': 'a b'}, 'duplicate'),
    ({'a b': 'c d', 'c d': ''}, 'nonempty'),
    ({'a b': 'c d', 'c d': 3}, 'nonempty'),
    ({'_comment': 'x', 'a b': 'c d'}, 'at least two'),
])
def test_donor_map_rejects_non_derangements(tmp_path, mapping, match):
    with pytest.raises(ValueError, match=match):
        load_donor_map(write_map(tmp_path, mapping))


def test_donor_map_ignores_underscore_keys_and_rejects_bad_files(tmp_path):
    donors = load_donor_map(write_map(tmp_path, {'_comment': 'pre-registered', '_note': 1,
                                                 'a b': 'c d', 'c d': 'a b'}))
    assert donors.donors == {'a b': 'c d', 'c d': 'a b'}
    with pytest.raises(ValueError, match='JSON object'):
        load_donor_map(write_map(tmp_path, ['a', 'b'], 'list.json'))
    (tmp_path / 'broken.json').write_text('{')
    with pytest.raises(ValueError, match='not valid JSON'):
        load_donor_map(tmp_path / 'broken.json')
    with pytest.raises(ValueError, match='Cannot read'):
        load_donor_map(tmp_path / 'missing.json')


# ---------------------------------------------------------------- argument validation

def code_args(**overrides):
    values = dict(task_code='correct', cfg_weight=1.0, task_text=None, record_goal_matrix=False,
                  policy_type='align', replay_only=False, physics_backend='mujoco')
    values.update(overrides)
    return SimpleNamespace(**values)


def aci_cfg(**overrides):
    cfg = dict(task_context_config={'encoder_config': {}}, task_context_fusion='aci', head_type='diffusion',
               task_context_bag_text=True, task_context_strip_tokens=False, task_context_dropout=0.2)
    cfg.update(overrides)
    return cfg


def test_default_arguments_need_nothing_from_the_checkpoint():
    validate_task_code_args(code_args(), {})
    validate_task_code_args(code_args(policy_type='xvla'), {})
    validate_task_code_args(code_args(record_goal_matrix=True), {})


@pytest.mark.parametrize('overrides,cfg,match', [
    (dict(task_code='wrong'), aci_cfg(task_context_bag_text=False), 'text-coded'),
    (dict(task_code='wrong'), {}, 'text-coded'),
    (dict(task_code='wrong', task_text='put the bowl on the plate'), aci_cfg(), 'omit --task-text'),
    (dict(task_code='null'), aci_cfg(task_context_strip_tokens=True), 'task slots'),
    (dict(task_code='null'), aci_cfg(task_context_fusion='additive'), 'task slots'),
    (dict(task_code='null'), aci_cfg(task_context_config=None), 'task slots'),
    (dict(cfg_weight=2.), aci_cfg(task_context_dropout=0.), 'task-context-dropout'),
    (dict(cfg_weight=2.), aci_cfg(task_context_dropout=None), 'task-context-dropout'),
    (dict(cfg_weight=2.), {k: v for k, v in aci_cfg().items() if k != 'task_context_dropout'}, 'task-context-dropout'),
    (dict(cfg_weight=2., task_code='wrong'), aci_cfg(), 'correct'),
    (dict(cfg_weight=2., task_code='null'), aci_cfg(), 'correct'),
    (dict(cfg_weight=2.), aci_cfg(task_context_strip_tokens=True), 'task slots'),
    (dict(cfg_weight=float('nan')), aci_cfg(), 'finite'),
    (dict(cfg_weight=-1.), aci_cfg(), 'nonnegative'),
    (dict(task_code='null', policy_type='xvla'), aci_cfg(), 'ALIGN policy rollout'),
    (dict(task_code='null', replay_only=True), aci_cfg(), 'ALIGN policy rollout'),
    (dict(record_goal_matrix=True, replay_only=True), {}, 'replay-only'),
    (dict(record_goal_matrix=True, physics_backend='warp'), {}, 'mujoco'),
])
def test_invalid_task_code_combinations_are_rejected(overrides, cfg, match):
    with pytest.raises(ValueError, match=match):
        validate_task_code_args(code_args(**overrides), cfg)


@pytest.mark.parametrize('overrides', [dict(task_code='wrong'), dict(task_code='null'), dict(cfg_weight=2.),
                                       dict(cfg_weight=0.), dict(task_code='null', task_text='x')])
def test_valid_task_code_combinations_pass(overrides):
    validate_task_code_args(code_args(**overrides), aci_cfg())


def fake_model(bag=True, strip=False, dropout=0.2, vocabulary=None):
    head = SimpleNamespace(null_task_context=False, guidance_weight=1., strip_task_context=strip,
                           task_context_dropout=dropout)
    words = vocabulary if vocabulary is not None else sorted({w for t in LIBERO_GOAL_INSTRUCTIONS for w in t.split()})
    return SimpleNamespace(intention_head=head, task_context_bag_text=bag, text_condition=None,
                           text_encoder=SimpleNamespace(word_to_id={w: i + 2 for i, w in enumerate(words)}))


def test_apply_task_code_sets_head_controls_once():
    donors = load_donor_map(DEFAULT_DONOR_MAP)
    model = fake_model()
    apply_task_code(model, code_args(task_code='null'))
    assert model.intention_head.null_task_context is True and model.intention_head.guidance_weight == 1.
    apply_task_code(model, code_args(cfg_weight=3.))
    assert model.intention_head.null_task_context is False and model.intention_head.guidance_weight == 3.
    apply_task_code(model, code_args(task_code='wrong'), donors)
    assert model.intention_head.null_task_context is False and model.intention_head.guidance_weight == 1.
    # Heads without the ACI controls (e.g. XVLA, non-ACI ALIGN) are untouched by the default code.
    plain = SimpleNamespace(intention_head=SimpleNamespace())
    apply_task_code(plain, code_args())
    assert not hasattr(plain.intention_head, 'null_task_context')


@pytest.mark.parametrize('model,overrides,donors,match', [
    (fake_model(bag=False), dict(task_code='wrong'), True, 'text-coded'),
    (fake_model(), dict(task_code='wrong'), False, 'donor map'),
    (fake_model(vocabulary=['put', 'the']), dict(task_code='wrong'), True, 'vocabulary'),
    (fake_model(strip=True), dict(task_code='null'), False, 'task slots'),
    (SimpleNamespace(intention_head=SimpleNamespace()), dict(task_code='null'), False, 'task slots'),
    (fake_model(dropout=0.), dict(cfg_weight=2.), False, 'dropout'),
    (fake_model(strip=True, dropout=0.), dict(cfg_weight=2.), False, 'task slots'),
])
def test_apply_task_code_rejects_incompatible_models(model, overrides, donors, match):
    with pytest.raises(ValueError, match=match):
        apply_task_code(model, code_args(**overrides), load_donor_map(DEFAULT_DONOR_MAP) if donors else None)


def test_policy_texts_and_summary():
    donors = load_donor_map(DEFAULT_DONOR_MAP)
    true = 'turn on the stove'
    assert policy_task_texts('correct', true) == (true, true)
    assert policy_task_texts('wrong', true, donors) == ('push the plate to the front of the stove',) * 2
    assert policy_task_texts('null', true) == (true, None)
    assert model_uses_task_text(fake_model()) and not model_uses_task_text(fake_model(bag=False))
    args = code_args(task_code='wrong', record_goal_matrix=True)
    validate_task_code_args(args, aci_cfg())
    summary = task_code_summary(args, donors)
    assert summary == dict(mode='wrong', donor_map=DEFAULT_DONOR_MAP, donor_map_sha256=donors.sha256,
                           cfg_weight=1.0, goal_matrix=True, checkpoint_task_context_dropout=0.2)
    # Not validated against a checkpoint (or a non-ALIGN policy): the dropout is unknown.
    assert task_code_summary(code_args(cfg_weight=2.)) == dict(mode='correct', donor_map=None,
        donor_map_sha256=None, cfg_weight=2.0, goal_matrix=False, checkpoint_task_context_dropout=None)
    args = code_args(policy_type='xvla')
    validate_task_code_args(args, {})
    assert task_code_summary(args)['checkpoint_task_context_dropout'] is None


@pytest.mark.parametrize('cfg,dropout', [
    (aci_cfg(task_context_dropout=0.), 0.),
    (aci_cfg(task_context_dropout=None), 0.),
    ({k: v for k, v in aci_cfg().items() if k != 'task_context_dropout'}, 0.),  # predates the flag
])
def test_null_code_without_training_dropout_warns_but_passes(capsys, cfg, dropout):
    args = code_args(task_code='null')
    validate_task_code_args(args, cfg)
    assert args.checkpoint_task_context_dropout == dropout
    err = capsys.readouterr().err
    assert 'WARNING' in err and 'out-of-distribution null code' in err and 'never saw' in err


def test_null_code_with_training_dropout_and_other_codes_do_not_warn(capsys):
    for overrides in (dict(task_code='null'), dict(), dict(task_code='wrong'), dict(cfg_weight=2.)):
        args = code_args(**overrides)
        validate_task_code_args(args, aci_cfg())
        assert args.checkpoint_task_context_dropout == 0.2
    validate_task_code_args(code_args(), aci_cfg(task_context_dropout=0.))  # correct code: no warning
    assert 'WARNING' not in capsys.readouterr().err


# ---------------------------------------------------------------- goal matrix

class GoalDomain:
    """Stand-in for a LIBERO BDDL domain: predicate truth is scripted by the step counter."""
    def __init__(self, holds_from):
        self.t = 0
        self.holds_from = holds_from  # (predicate tuple) -> first env time it holds, None = never
        self.object_states_dict = {'akita_black_bowl_1': 0, 'plate_1': 0, 'flat_stove_1': 0,
                                   'wooden_cabinet_1_top_side': 0}
        self.calls = 0

    def _eval_predicate(self, predicate):
        self.calls += 1
        first = self.holds_from.get(tuple(predicate))
        return first is not None and self.t >= first


GOALS = {
    'put the bowl on the plate': [['on', 'akita_black_bowl_1', 'plate_1']],
    'put the bowl on top of the cabinet': [['on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side']],
    'turn on the stove': [['turnon', 'flat_stove_1']],
}


def test_goal_matrix_records_first_step_and_skips_reached_goals():
    domain = GoalDomain({('on', 'akita_black_bowl_1', 'plate_1'): 3,
                         ('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side'): 0})
    matrix = GoalMatrix(GOALS, known_predicates={'on', 'turnon'})
    matrix.reset(SimpleNamespace(env=domain))  # OffScreenRenderEnv-style wrapper
    for step in range(5):
        domain.t += 1
        matrix.observe(step)
    assert matrix.result() == {'put the bowl on the plate': 2, 'put the bowl on top of the cabinet': -1,
                               'turn on the stove': None}
    # Reset evaluates 3 goals; afterwards a reached goal is never evaluated again.
    # Steps 0-2 evaluate plate and stove, steps 3-4 only the stove.
    assert domain.calls == 3 + 2 * 3 + 1 * 2
    assert matrix.evaluations == 6 and matrix.seconds >= 0
    check_goal_matrix_true_task(matrix.result(), 'Put the bowl on the plate', 2)
    with pytest.raises(RuntimeError, match='disagrees'):
        check_goal_matrix_true_task(matrix.result(), 'put the bowl on the plate', None)
    with pytest.raises(ValueError, match='no row'):
        check_goal_matrix_true_task(matrix.result(), 'put the wine bottle on the rack', None)


def test_goal_matrix_fails_loudly_when_a_task_cannot_be_evaluated_on_the_scene():
    domain = GoalDomain({})
    del domain.object_states_dict['flat_stove_1']
    with pytest.raises(ValueError, match="flat_stove_1"):
        GoalMatrix(GOALS, known_predicates={'on', 'turnon'}).reset(domain)
    with pytest.raises(ValueError, match="unknown predicate 'turnon'"):
        GoalMatrix(GOALS, known_predicates={'on'}).reset(GoalDomain({}))
    with pytest.raises(ValueError, match='BDDL environment'):
        GoalMatrix(GOALS, known_predicates={'on', 'turnon'}).reset(SimpleNamespace(env=None))
    with pytest.raises(ValueError, match='Reset'):
        GoalMatrix(GOALS).observe(0)
    with pytest.raises(ValueError, match='nonempty'):
        GoalMatrix({'x': []})


def test_goal_matrix_task_set_check():
    check_goal_matrix_tasks(['put the bowl on the plate', '["turn on the stove", "x"]'])
    with pytest.raises(ValueError, match='LIBERO-Goal tasks only'):
        check_goal_matrix_tasks(['pick up the black bowl'])


def test_real_libero_goal_bddl_goals_parse():
    pytest.importorskip('libero.libero.envs.bddl_utils')
    from eval.eval_libero_v4_trajectory import get_bddl_path
    matrix = GoalMatrix.from_bddl('libero_goal', LIBERO_GOAL_INSTRUCTIONS, get_bddl_path)
    assert set(matrix.goals) == set(LIBERO_GOAL_INSTRUCTIONS)
    assert matrix.goals['put the bowl on the plate'] == [['on', 'akita_black_bowl_1', 'plate_1']]
    assert matrix.goals['turn on the stove'] == [['turnon', 'flat_stove_1']]
    assert matrix.goals['open the top drawer and put the bowl inside'] == [
        ['in', 'akita_black_bowl_1', 'wooden_cabinet_1_top_region']]
    assert len(set(matrix.sources.values())) == 10
    with pytest.raises(FileNotFoundError):
        GoalMatrix.from_bddl('libero_goal', ['pick up the black bowl'], get_bddl_path)


# ---------------------------------------------------------------- evaluator wiring (fake simulator/model)

TRUE_TASKS = {'ep_1': 'put the bowl on the plate', 'ep_2': 'turn on the stove'}


def eval_config(**overrides):
    cfg = dict(cameras=['image'], num_cameras=1, chunk_size=4,
               task_context_split=dict(train_episodes=['ep_0'], development_episodes=['ep_1', 'ep_2'],
                                       confirmation_episodes=['ep_3'], manifest_sha256='audited'),
               **aci_cfg(task_context_dropout=0.))
    cfg.update(overrides)
    return cfg


@pytest.fixture
def coded_run(tmp_path):
    def make(cameras=('image',), **overrides):
        cfg = eval_config(**overrides)
        cfg['cameras'] = list(cameras); cfg['num_cameras'] = len(cameras)
        path = tmp_path / 'checkpoint.pt'
        torch.save(dict(config=cfg), path)
        data = tmp_path / 'libero_goal.h5'
        with h5py.File(data, 'w') as f:
            for name in ['ep_0', 'ep_1', 'ep_2', 'ep_3']:
                g = f.create_group(name)
                g.create_dataset('actions', data=np.zeros((6, 7), 'f4'))
                g.create_dataset('poses', data=np.zeros((6, 6), 'f4'))
                text = TRUE_TASKS.get(name, 'put the wine bottle on the rack')
                g.create_dataset('texts', data=json.dumps([text, f'complete the {text} task']))
                frames = g.create_group('frames')
                for camera in cameras:
                    frames.create_dataset(camera, data=np.zeros((6, 4, 4, 3), 'u1'))
        return path, data, cfg
    return make


class TextModel(StreamModel):
    task_context_bag_text = True

    def __init__(self):
        super().__init__()
        self.texts = []
        self.null_at_sample = []
        words = sorted({w for t in LIBERO_GOAL_INSTRUCTIONS for w in t.split()})
        self.text_encoder = SimpleNamespace(word_to_id={w: i + 2 for i, w in enumerate(words)})
        self.intention_head = SimpleNamespace(null_task_context=False, guidance_weight=1.,
                                              strip_task_context=False, task_context_dropout=0.)

    def encode_task_text(self, texts):
        self.texts.append(list(texts))
        return torch.zeros(len(texts), 2)

    def sample_actions(self, *args, **kwargs):
        self.null_at_sample.append(self.intention_head.null_task_context)
        return super().sample_actions()


class GoalEnv(Env):
    """Fake simulator whose BDDL goals: bowl-on-plate at t >= 3 (the true-task success), cabinet at t >= 2."""
    def __init__(self, success_at=3, **kwargs):
        super().__init__(success_at=success_at, **kwargs)
        self.object_states_dict = dict.fromkeys(['akita_black_bowl_1', 'plate_1', 'flat_stove_1',
                                                 'wooden_cabinet_1_top_side'], 0)

    def _eval_predicate(self, predicate):
        first = {('on', 'akita_black_bowl_1', 'plate_1'): 3,
                 ('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side'): 2}.get(tuple(predicate))
        return first is not None and self.t >= first


def patch_simulation(evaluator, monkeypatch, tmp_path, model, cfg, env_factory):
    monkeypatch.setattr(evaluator, 'LIBERO_AVAILABLE', True)
    monkeypatch.setattr(evaluator, 'OffScreenRenderEnv', lambda **k: env_factory(k))
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: (model, cfg))
    monkeypatch.setattr(evaluator, '_try_load_libero_task_list', lambda *a: [])
    bddl = tmp_path / 'task.bddl'; bddl.touch()
    monkeypatch.setattr(evaluator, 'get_bddl_path', lambda *a: str(bddl))
    monkeypatch.setattr(evaluator.GoalMatrix, 'from_bddl',
                        classmethod(lambda cls, *a: cls(GOALS, known_predicates={'on', 'turnon'})))


@pytest.fixture
def evaluator(monkeypatch):
    import eval.eval_libero_v4_trajectory as module
    monkeypatch.setattr(module, 'get_sim_frame', lambda *a, **k: np.zeros((4, 4, 3), dtype='u1'))
    return module


def run_main(evaluator, path, data, out, *extra):
    evaluator.main(['--checkpoint', str(path), '--data', str(data), '--out-dir', str(out), '--n-episodes', '2',
                    '--max-steps', '6', '--switch-at', '.4', '--task-context-mode', 'handover',
                    '--no-video', '--no-plot', '--device', 'cpu', *extra])
    return json.loads((out / 'result.json').read_text())


def test_main_wrong_code_tells_policy_the_donor_and_records_goal_matrix(evaluator, monkeypatch, tmp_path, coded_run):
    path, data, cfg = coded_run()
    model = TextModel()
    environments = []
    def make_env(kwargs):
        # ep_1 (bowl on plate) succeeds at t=3; ep_2 (turn on the stove) never does.
        environments.append(GoalEnv(success_at=3 if 'plate' in TRUE_TASKS[f'ep_{len(environments) + 1}'] else None))
        return environments[-1]
    patch_simulation(evaluator, monkeypatch, tmp_path, model, cfg, make_env)
    report = run_main(evaluator, path, data, tmp_path / 'wrong', '--task-code', 'wrong', '--record-goal-matrix')
    donors = load_donor_map(DEFAULT_DONOR_MAP)
    assert report['task_code'] == dict(mode='wrong', donor_map=DEFAULT_DONOR_MAP, donor_map_sha256=donors.sha256,
                                       cfg_weight=1.0, goal_matrix=True, checkpoint_task_context_dropout=0.)
    assert model.texts == [['put the bowl on top of the cabinet'], ['push the plate to the front of the stove']]
    first, second = report['episodes']
    assert first['task_name'] == 'put the bowl on the plate' and second['task_name'] == 'turn on the stove'
    assert first['policy_task_text'] == 'put the bowl on top of the cabinet'
    assert second['policy_task_text'] == 'push the plate to the front of the stove'
    # Success is the TRUE task's; switch at int(6 * .4) = 2, success at t=3 -> step 2.
    assert first['first_success_step'] == 2 and first['success'] and not second['episode_success']
    assert first['goal_first_step'] == {'put the bowl on the plate': 2, 'put the bowl on top of the cabinet': 1,
                                        'turn on the stove': None}
    assert second['goal_first_step']['put the bowl on top of the cabinet'] == 1
    assert second['goal_first_step']['put the bowl on the plate'] == 2  # the fake scene's goal, not the true task
    episodes = json.loads((tmp_path / 'wrong' / 'episode_results.json').read_text())['episodes']
    assert [row['policy_task_text'] for row in episodes] == [first['policy_task_text'], second['policy_task_text']]
    assert 'goal_first_step' in episodes[0]


def test_main_true_task_goal_row_must_match_success(evaluator, monkeypatch, tmp_path, coded_run):
    path, data, cfg = coded_run()
    # Success predicate says t >= 4, the goal matrix row of the true task says t >= 3: must not pass silently.
    patch_simulation(evaluator, monkeypatch, tmp_path, TextModel(), cfg, lambda k: GoalEnv(success_at=4))
    with pytest.raises(RuntimeError, match='disagrees'):
        run_main(evaluator, path, data, tmp_path / 'mismatch', '--record-goal-matrix')


def test_main_correct_and_null_codes(evaluator, monkeypatch, tmp_path, coded_run, capsys):
    path, data, cfg = coded_run()
    model = TextModel()
    patch_simulation(evaluator, monkeypatch, tmp_path, model, cfg, lambda k: GoalEnv())
    report = run_main(evaluator, path, data, tmp_path / 'correct')
    assert report['task_code'] == dict(mode='correct', donor_map=None, donor_map_sha256=None,
                                       cfg_weight=1.0, goal_matrix=False, checkpoint_task_context_dropout=0.)
    assert 'out-of-distribution null code' not in capsys.readouterr().err
    assert [row['policy_task_text'] for row in report['episodes']] == list(TRUE_TASKS.values())
    assert 'goal_first_step' not in report['episodes'][0]
    assert model.texts == [[t] for t in TRUE_TASKS.values()] and not any(model.null_at_sample)

    model = TextModel()
    patch_simulation(evaluator, monkeypatch, tmp_path, model, cfg, lambda k: GoalEnv())
    report = run_main(evaluator, path, data, tmp_path / 'null', '--task-code', 'null')
    # The checkpoint was trained without task-context dropout: allowed (diagnostic), but warned and recorded.
    assert 'out-of-distribution null code' in capsys.readouterr().err
    assert report['task_code']['mode'] == 'null' and report['task_code']['checkpoint_task_context_dropout'] == 0.
    assert not (tmp_path / 'null' / 'result.json.tmp').exists()  # written atomically via a temporary file
    assert [row['policy_task_text'] for row in report['episodes']] == [None, None]
    assert model.texts == [[t] for t in TRUE_TASKS.values()]  # payload still encoded from the true text
    assert model.null_at_sample and all(model.null_at_sample)


def test_main_records_no_policy_text_for_text_free_models(evaluator, monkeypatch, tmp_path, coded_run):
    path, data, cfg = coded_run(task_context_bag_text=False)
    patch_simulation(evaluator, monkeypatch, tmp_path, StreamModel(), cfg, lambda k: GoalEnv())
    report = run_main(evaluator, path, data, tmp_path / 'bc')
    assert [row['policy_task_text'] for row in report['episodes']] == [None, None]


@pytest.mark.parametrize('overrides,extra,match', [
    (dict(), ['--cfg-weight', '2'], 'task-context-dropout'),
    (dict(task_context_bag_text=False), ['--task-code', 'wrong'], 'text-coded'),
    (dict(), ['--task-code', 'wrong', '--task-text', 'put the bowl on the plate'], 'omit --task-text'),
    (dict(task_context_strip_tokens=True), ['--task-code', 'null'], 'task slots'),
    (dict(task_context_dropout=.2), ['--cfg-weight', '2', '--task-code', 'null'], 'correct'),
])
def test_main_rejects_invalid_codes_before_loading_the_model(evaluator, monkeypatch, tmp_path, coded_run,
                                                             capsys, overrides, extra, match):
    path, data, cfg = coded_run(**overrides)
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: pytest.fail('must fail before model loading'))
    monkeypatch.setattr(evaluator, 'OffScreenRenderEnv', lambda **k: pytest.fail('must fail before simulation'))
    with pytest.raises(SystemExit):
        run_main(evaluator, path, data, tmp_path / 'rejected', *extra)
    assert match in capsys.readouterr().err


def test_main_rejects_a_donor_map_that_misses_an_evaluated_task(evaluator, monkeypatch, tmp_path, coded_run, capsys):
    path, data, cfg = coded_run()
    partial = write_map(tmp_path, {'put the bowl on the plate': 'put the bowl on the stove',
                                   'put the bowl on the stove': 'put the bowl on the plate'})
    monkeypatch.setattr(evaluator, 'load_intention_model', lambda *a: pytest.fail('must fail before model loading'))
    with pytest.raises(SystemExit):
        run_main(evaluator, path, data, tmp_path / 'partial', '--task-code', 'wrong', '--task-code-donors', str(partial))
    assert "does not cover evaluated instruction(s) ['turn on the stove']" in capsys.readouterr().err


def test_main_rejects_a_loaded_head_that_cannot_guide(evaluator, monkeypatch, tmp_path, coded_run, capsys):
    # The config claims dropout, the loaded head has none: still rejected before any rollout.
    path, data, cfg = coded_run(task_context_dropout=.2)
    patch_simulation(evaluator, monkeypatch, tmp_path, TextModel(), cfg,
                     lambda k: pytest.fail('must fail before simulation'))
    with pytest.raises(SystemExit):
        run_main(evaluator, path, data, tmp_path / 'head', '--cfg-weight', '2')
    assert 'dropout' in capsys.readouterr().err


def test_switching_partner_keeps_the_true_task_while_the_policy_gets_the_donor(evaluator, monkeypatch, tmp_path,
                                                                               coded_run):
    import eval.xvla_libero_adapter as adapter
    import eval.eval_xvla_libero_native as native
    path, data, cfg = coded_run(cameras=('image', 'wrist_image'))
    model = TextModel()
    patch_simulation(evaluator, monkeypatch, tmp_path, model, cfg, lambda k: GoalEnv())
    monkeypatch.setattr(adapter, 'XVLALiberoAdapter',
                        lambda *a, **k: SimpleNamespace(metadata={'checkpoint': 'fake-xvla'}))
    monkeypatch.setattr(native, 'NativeChunkPolicy', lambda *a: 'partner-policy')
    seen = {}
    class Observed(Exception):
        pass
    def controller(config, policy, text):
        seen['partner_text'] = text
        return 'controller'
    def rollout(**kwargs):
        seen['policy_text'] = kwargs['task_text']
        seen['switching'] = kwargs['switching']
        raise Observed  # stop after the first episode's wiring is observed
    monkeypatch.setattr(evaluator, 'SwitchingController', controller)
    monkeypatch.setattr(evaluator, 'run_model_in_sim', rollout)
    with pytest.raises(Observed):
        evaluator.main(['--checkpoint', str(path), '--data', str(data), '--out-dir', str(tmp_path / 'switch'),
                        '--n-episodes', '2', '--max-steps', '6', '--protocol', 'switching',
                        '--switching-xvla-checkpoint', 'fake', '--switching-first-steps', '2',
                        '--task-context-mode', 'dynamic', '--no-video', '--no-plot', '--device', 'cpu',
                        '--task-code', 'wrong'])
    assert seen == dict(partner_text='put the bowl on the plate', policy_text='put the bowl on top of the cabinet',
                        switching='controller')
