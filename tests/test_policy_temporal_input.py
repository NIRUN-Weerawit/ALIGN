"""--policy-temporal-input {observer_summary, plain} for the policy temporal Mamba (Phase 2 history arms).

The history arms B1 (baseline_no_memory) and O1 (context_no_memory with a bag-of-words code and
condition dropout) run a policy temporal Mamba. With observer_summary (default, historical) its
per-frame input is the observer's frozen, teacher-trained DemonstrationSummary. With plain it is a
fresh DemonstrationSummary owned by the policy temporal encoder (policy_temporal_encoder.frame),
built last so the Mamba initialisation is unchanged, and trained end to end by the action loss at
the policy learning rate. Both read the same normalized frame inputs
(TaskContextPolicyBranch.frame_inputs).
"""
import ast
import inspect
import json
from types import SimpleNamespace

import pytest
import torch

from models.task_context_policy import rotation_columns, visual_slots
from tests.test_task_context_policy import bundle, FakeVision, inputs  # noqa: F401
from tests.test_task_context_dropout import run_main_until_data

BASE = dict(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, action_dim=7,
            chunk_size=4, history_size=1, head_d_model=32, transformer_heads=4, head_type='diffusion',
            diffusion_loss_repeats=1, diffusion_clip_sample=True, task_context_fusion='aci',
            task_context_fusion_dim=16, policy_temporal_mamba=True, policy_temporal_width=16)
BAG = dict(task_context_bag_text=True, use_text=True, text_encoder_type='bag',
           text_vocab=['bowl', 'plate', 'stove'], text_dim=16)
# baseline: B1 (no task/execution tokens); bag: O1 (oracle bag-of-words code); student: the
# pretrained student context (third step() implementation, TaskContextPolicyBranch).
KINDS = dict(baseline=dict(task_context_strip_tokens=True), bag=BAG, student={})
TEXTS = ['bowl stove', 'plate']
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
DEVICES = ['cpu', pytest.param('cuda', marks=CUDA)]
FRAME_PREFIX = 'policy_temporal_encoder.frame.'


def make_model(monkeypatch, bundle, kind='bag', temporal_input='plain', *, seed=0, device='cpu',
               **overrides):
    from models.align_intention import ALIGNIntentionModel
    monkeypatch.setattr('models.align_intention.VisionEncoder', FakeVision)
    cfg = dict(BASE, **KINDS[kind], policy_temporal_input=temporal_input)
    cfg.update(overrides)
    torch.manual_seed(seed)
    model = ALIGNIntentionModel(**cfg, task_context_checkpoint=str(bundle)).to(device)
    model._build_head_and_bank(1024)  # the head is built on the vision encoder's device
    return model


def with_text(model):
    if model.task_context_bag_text:
        model.encode_task_text(TEXTS)
    return model


def episode(device='cpu'):
    _, patches, cls, state, lengths, ticks = inputs()
    return tuple(x.to(device) for x in (patches, cls, state, lengths, ticks))


def old_summaries(branch, patches, cls, state, seconds, lengths=None):
    """TaskContextPolicyBranch.summaries at HEAD, before the frame_inputs/summary_from_inputs split."""
    if lengths is not None:
        valid = torch.arange(state.shape[1], device=state.device)[None] < lengths[:, None]
        patches = torch.where(valid[..., None, None], patches, 0.)
        cls = torch.where(valid[..., None, None], cls, 0.)
        state = torch.where(valid[..., None], state, 0.)
        seconds = torch.where(valid, seconds, 0.)
    with torch.set_grad_enabled(torch.is_grad_enabled() and branch.training and branch.summary_trainable), \
            torch.autocast(device_type=state.device.type, enabled=False):
        slots = visual_slots(patches.float(), cls.float(), branch.config['summary_config']['cameras'])
        geometry = torch.cat([state[..., :3].float(), rotation_columns(state[..., 3:6].float()),
                              state[..., 6:7].float()], -1)
        geometry = (geometry - branch.observer.state_mean) / branch.observer.state_std
        return branch.observer.summary(slots, geometry, seconds.float())


def old_context_sequence(model, patches, cls, state, lengths, ticks):
    """ALIGNIntentionModel.context_sequence at HEAD: the Mamba reads the observer summary."""
    branch = model.task_context
    summaries = old_summaries(branch, patches, cls, state, ticks / branch.fps, lengths)
    native = branch.sequence_from_summaries(summaries, lengths)
    return torch.cat([native, model.policy_temporal_encoder(summaries, lengths)], -2)


def frame_keys(model):
    return sorted(k for k in model.state_dict() if '.frame.' in k or k.startswith('frame.'))


def perturb(parameters, seed=1):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in parameters:
            p.add_(torch.randn(p.shape, generator=generator).to(p))


def wake(head, std=.2):
    """ACI attention/output layers start at zero, which would hide the temporal token from the loss."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        for module in head.unet.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                torch.nn.init.normal_(module.weight, std=std)


def stream_payloads(model, patches, cls, state, steps):
    """The simulator path step by step: branch step, then the policy temporal frame and Mamba step."""
    stream, payloads = None, []
    for t in range(steps):
        tokens, stream = model.task_context.step(patches[:, t], cls[:, t], state[:, t], stream)
        if stream.policy_temporal is None:
            stream.policy_temporal = model.policy_temporal_encoder.new_stream(len(state))
        temporal = model.policy_temporal_encoder.step(model.policy_temporal_frame(stream), stream.policy_temporal)
        payloads.append(torch.cat([tokens, temporal], -2))
    return payloads, stream


# --------------------------------------------------------------------------
# 1. Default observer_summary is the historical computation
# --------------------------------------------------------------------------
@pytest.mark.parametrize('kind', list(KINDS))
@pytest.mark.parametrize('mode', ['eval', 'train'])
def test_default_observer_summary_is_bit_identical_to_the_old_path(monkeypatch, bundle, kind, mode):
    model = with_text(make_model(monkeypatch, bundle, kind, 'observer_summary'))
    model.train(mode == 'train')
    assert model.policy_temporal_input == 'observer_summary'
    assert model.policy_temporal_encoder.frame is None
    assert frame_keys(model) == []
    assert not any(name.startswith(FRAME_PREFIX) for name, _ in model.named_parameters())
    patches, cls, state, lengths, ticks = episode()
    with torch.no_grad():
        context = model.context_sequence(patches, cls, state, lengths, ticks)
        expected = old_context_sequence(model, patches, cls, state, lengths, ticks)
    assert torch.equal(context, expected)
    assert context[..., -1, :].abs().sum() > 0  # non-vacuous: the temporal token is live
    # The streaming summary is the old per-frame summary too.
    model.eval()
    branch = model.task_context
    stream = None
    for t in range(3):
        _, stream = branch.step(patches[:, t], cls[:, t], state[:, t], stream)
        seconds = state.new_full((len(state), 1), t / branch.fps)
        old = old_summaries(branch, patches[:, t, None], cls[:, t, None], state[:, t, None], seconds)[:, 0]
        assert torch.equal(stream.last_summary, old)
        assert model.policy_temporal_frame(stream) is stream.last_summary


@pytest.mark.parametrize('kind', list(KINDS))
@pytest.mark.parametrize('summary_trainable', [False, True])
def test_summaries_is_summary_from_inputs_of_frame_inputs(monkeypatch, bundle, kind, summary_trainable):
    model = make_model(monkeypatch, bundle, kind, 'observer_summary',
                       task_context_summary_trainable=summary_trainable).train()
    branch = model.task_context
    patches, cls, state, lengths, ticks = episode()
    seconds = ticks / branch.fps
    slots, geometry, frame_seconds = branch.frame_inputs(patches, cls, state, seconds, lengths)
    assert slots.shape == (2, 9, 1, 5, 768) and geometry.shape == (2, 9, 10) and frame_seconds.shape == (2, 9)
    assert all(x.dtype == torch.float32 and not x.requires_grad for x in (slots, geometry, frame_seconds))
    # Padding is zeroed before any feature is computed.
    assert frame_seconds[1, 7:].abs().sum() == 0
    summaries = branch.summaries(patches, cls, state, seconds, lengths)
    assert torch.equal(summaries, branch.summary_from_inputs(slots, geometry, frame_seconds))
    assert torch.equal(summaries, old_summaries(branch, patches, cls, state, seconds, lengths))
    frame = (patches[:, :1], cls[:, :1], state[:, :1], seconds[:, :1])  # without lengths, as in step()
    assert torch.equal(branch.summaries(*frame), branch.summary_from_inputs(*branch.frame_inputs(*frame)))
    assert torch.equal(branch.summaries(*frame), old_summaries(branch, *frame))
    # Gradient gating is unchanged by the split: only a trainable summary in train mode builds a graph.
    for training in (True, False):
        branch.train(training)
        summaries = branch.summary_from_inputs(slots, geometry, frame_seconds)
        reference = old_summaries(branch, patches, cls, state, seconds, lengths)
        assert summaries.requires_grad == reference.requires_grad == (summary_trainable and training)


# --------------------------------------------------------------------------
# 2. plain: same Mamba initialisation, a fresh trainable frame projection
# --------------------------------------------------------------------------
def test_policy_temporal_encoder_builds_the_frame_last():
    from models.policy_temporal_encoder import PolicyTemporalEncoder
    from models.task_context_teacher import DemonstrationSummary
    torch.manual_seed(3)
    summary_input = PolicyTemporalEncoder(16, 4, width=16, layers=2)
    torch.manual_seed(3)
    plain = PolicyTemporalEncoder(16, 4, width=16, layers=2, frame_config=dict(cameras=1, raw_dim=768, width=16))
    assert summary_input.frame is None and isinstance(plain.frame, DemonstrationSummary)
    plain_state = plain.state_dict()
    for key, value in summary_input.state_dict().items():
        assert torch.equal(plain_state[key], value), key
    assert {k for k in plain_state if k not in summary_input.state_dict()} == \
        {'frame.' + k for k in plain.frame.state_dict()}
    with pytest.raises(ValueError, match='width must equal'):
        PolicyTemporalEncoder(16, 4, width=16, frame_config=dict(cameras=1, raw_dim=768, width=32))
    with pytest.raises(ValueError, match='no frame projection'):
        summary_input.project(torch.zeros(1, 1, 1, 5, 768), torch.zeros(1, 1, 10), torch.zeros(1, 1))


@pytest.mark.parametrize('kind', ['baseline', 'bag'])
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_plain_keeps_every_other_initial_weight_and_adds_a_fresh_frame(monkeypatch, bundle, kind, backbone):
    reference = make_model(monkeypatch, bundle, kind, 'observer_summary', seed=11, action_backbone=backbone)
    plain = make_model(monkeypatch, bundle, kind, 'plain', seed=11, action_backbone=backbone)
    assert plain.policy_temporal_input == 'plain'
    reference_state, plain_state = reference.state_dict(), plain.state_dict()
    # Mamba, input and output projections and every other module (head included) are bit-identical.
    for key, value in reference_state.items():
        assert torch.equal(plain_state[key], value), key
    assert any(k.startswith('policy_temporal_encoder.blocks.') for k in reference_state)
    extra = sorted(set(plain_state) - set(reference_state))
    assert extra == frame_keys(plain) and extra
    assert all(k.startswith(FRAME_PREFIX) for k in extra)
    # Same architecture as the observer summary, but its own random initialisation.
    summary = plain.task_context.observer.summary
    frame = plain.policy_temporal_encoder.frame
    assert type(frame) is type(summary)
    assert {k: v.shape for k, v in frame.state_dict().items()} == {k: v.shape for k, v in summary.state_dict().items()}
    linear = [name for name, m in frame.named_modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear) == 4
    for name in linear:
        mine, observer = frame.get_submodule(name), summary.get_submodule(name)
        assert not torch.equal(mine.weight, observer.weight) and not torch.equal(mine.bias, observer.bias), name
    assert all(p.requires_grad for p in frame.parameters())
    assert not any(p.requires_grad for p in summary.parameters())
    assert frame_keys(reference) == []


@pytest.mark.parametrize('kind', ['baseline', 'bag'])
def test_temporal_loss_trains_the_frame_and_never_the_observer(monkeypatch, bundle, kind):
    torch.set_num_threads(2)
    model = with_text(make_model(monkeypatch, bundle, kind, 'plain')).train()
    patches, cls, state, lengths, ticks = episode()
    patches[1, 7:] = float('nan')  # padding never reaches the projection or its gradients
    context = model.context_sequence(patches, cls, state, lengths, ticks)
    assert torch.isfinite(context).all() and context[1, 7:, -1].abs().sum() == 0
    context[:, :, -1].square().mean().backward()
    for name, p in model.policy_temporal_encoder.frame.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert model.policy_temporal_encoder.blocks[0].in_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.task_context.observer.parameters())


@pytest.mark.parametrize('kind', ['baseline', 'bag'])
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_action_loss_reaches_the_frame_through_the_head(monkeypatch, bundle, kind, backbone):
    torch.set_num_threads(2)
    model = with_text(make_model(monkeypatch, bundle, kind, 'plain', action_backbone=backbone)).train()
    head = model.intention_head
    wake(head)
    patches, cls, state, lengths, ticks = episode()
    context = model.context_sequence(patches, cls, state, lengths, ticks)[:, 3]
    torch.manual_seed(2)
    visual, encoded = torch.randn(2, 1, 1024), torch.randn(2, 1, 8)
    head.loss(torch.rand(2, 4, 7), model.action_condition(visual, encoded, context)).backward()
    grads = [p.grad for p in model.policy_temporal_encoder.frame.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert all(p.grad is None for p in model.task_context.observer.parameters())


@pytest.mark.parametrize('kind', ['baseline', 'bag'])
def test_frame_parameters_are_in_the_policy_optimizer_group(monkeypatch, bundle, kind):
    from data.task_context_policy_dataset import policy_parameter_groups
    lr = 3e-4
    model = make_model(monkeypatch, bundle, kind, 'plain')
    frame = {id(p) for p in model.policy_temporal_encoder.frame.parameters()}
    observer = {id(p) for p in model.task_context.observer.parameters()}
    # Frozen observer (the Phase 2 recipe): one flat list, optimized at the runner's lr.
    groups = policy_parameter_groups(model, lr)
    assert frame <= {id(p) for p in groups} and not observer & {id(p) for p in groups}
    optimizer = torch.optim.AdamW(groups, lr=lr)
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]['lr'] == lr
    # With a trainable observer summary the frame still stays at the policy lr, not the summary's.
    model = make_model(monkeypatch, bundle, kind, 'plain', task_context_summary_trainable=True)
    frame = {id(p) for p in model.policy_temporal_encoder.frame.parameters()}
    summary = {id(p) for p in model.task_context.observer.summary.parameters()}
    groups = {g['name']: g for g in policy_parameter_groups(model, lr)}
    assert set(groups) == {'policy', 'task_context_summary'}
    assert frame <= {id(p) for p in groups['policy']['params']} and groups['policy']['lr'] == lr
    assert {id(p) for p in groups['task_context_summary']['params']} == summary
    assert groups['task_context_summary']['lr'] == pytest.approx(lr * .1)
    assert not frame & summary


# --------------------------------------------------------------------------
# 3. Streaming equals the sequence
# --------------------------------------------------------------------------
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', list(KINDS))
def test_plain_stream_matches_the_sequence(monkeypatch, bundle, kind, device):
    torch.set_num_threads(2)
    # Context runs train and evaluate without TF32 (task_context_matmul_tf32=False). Importing
    # training.train_intention turns it on globally, which would make this test order-dependent.
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', False)
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', False)
    model = with_text(make_model(monkeypatch, bundle, kind, 'plain', device=device)).eval()
    patches, cls, state, lengths, ticks = episode(device)
    with torch.no_grad():
        context = model.context_sequence(patches, cls, state, lengths, ticks)
    tolerance = dict(atol=3e-5, rtol=3e-5) if device == 'cpu' else dict(atol=2e-4, rtol=2e-4)
    payloads, stream = stream_payloads(model, patches, cls, state, 7)
    for t, payload in enumerate(payloads):
        torch.testing.assert_close(payload, context[:, t], **tolerance)
    assert stream.policy_temporal.steps == 7
    slots, geometry, seconds = stream.last_frame  # each with a time axis of 1
    assert slots.shape == (2, 1, 1, 5, 768) and geometry.shape == (2, 1, 10) and seconds.shape == (2, 1)
    with torch.no_grad():
        frame = model.policy_temporal_frame(stream)
        assert torch.equal(frame, model.policy_temporal_encoder.project(*stream.last_frame)[:, 0])
        assert torch.equal(stream.last_summary, model.task_context.summary_from_inputs(*stream.last_frame)[:, 0])
    assert not torch.allclose(frame, stream.last_summary)  # it is not the observer summary
    # The production simulator entry point.
    raw = torch.cat([patches, cls], -2)
    cache = None
    for t in range(7):
        _, _, _, cache, online = model.encode_step(raw[:, t], state[:, t], cache, produce_intent=True)
        torch.testing.assert_close(online, context[:, t], **tolerance)
    assert cache.policy_temporal.steps == cache.recurrence.steps == 7


def test_plain_stream_requires_an_observed_frame(monkeypatch, bundle):
    from models.task_context_policy import PolicyContextState
    model = make_model(monkeypatch, bundle, 'baseline', 'plain')
    with pytest.raises(ValueError, match='Observe a frame'):
        model.policy_temporal_frame(PolicyContextState(SimpleNamespace(steps=0)))
    summary = make_model(monkeypatch, bundle, 'baseline', 'observer_summary')
    with pytest.raises(ValueError, match='no frame projection'):
        summary.policy_temporal_encoder.project(torch.zeros(1, 1, 1, 5, 768), torch.zeros(1, 1, 10),
                                                torch.zeros(1, 1))


# --------------------------------------------------------------------------
# 4. The plain temporal token no longer depends on the observer's summary weights
# --------------------------------------------------------------------------
@pytest.mark.parametrize('kind', list(KINDS))
def test_plain_token_ignores_observer_summary_weights_and_follows_frame_weights(monkeypatch, bundle, kind):
    torch.set_num_threads(2)
    patches, cls, state, lengths, ticks = episode()

    def temporal(model):
        with torch.no_grad():
            return model.context_sequence(patches, cls, state, lengths, ticks)

    model = with_text(make_model(monkeypatch, bundle, kind, 'plain')).eval()
    before = temporal(model)
    streamed, _ = stream_payloads(model, patches, cls, state, 3)
    perturb(model.task_context.observer.summary.parameters())
    after = temporal(model)
    assert torch.equal(after[..., -1, :], before[..., -1, :])
    if kind != 'student':  # baseline/bag native slots never read the summary either
        assert torch.equal(after, before)
    else:  # non-vacuous: the student's own tokens do read the changed summary
        assert not torch.allclose(after[..., :-1, :], before[..., :-1, :])
    for old, new in zip(streamed, stream_payloads(model, patches, cls, state, 3)[0]):
        assert torch.equal(new[:, -1], old[:, -1])

    perturb(model.policy_temporal_encoder.frame.parameters(), seed=2)
    changed = temporal(model)
    assert not torch.allclose(changed[..., -1, :], after[..., -1, :])
    assert torch.equal(changed[..., :-1, :], after[..., :-1, :])

    # The observer still supplies the state normalisation of the plain frame inputs (by design).
    model.task_context.observer.state_mean.add_(1.)
    assert not torch.allclose(temporal(model)[..., -1, :], changed[..., -1, :])

    # Contrast: with observer_summary the same summary perturbation does move the temporal token.
    summary_model = with_text(make_model(monkeypatch, bundle, kind, 'observer_summary')).eval()
    reference = temporal(summary_model)
    perturb(summary_model.task_context.observer.summary.parameters())
    assert not torch.allclose(temporal(summary_model)[..., -1, :], reference[..., -1, :])


# --------------------------------------------------------------------------
# 5. Checkpoint round trip
# --------------------------------------------------------------------------
def save_policy(model, path, kind, backbone, drop_key=False):
    from data.task_context_policy_dataset import context_policy_options
    cfg = dict(BASE, **KINDS[kind], action_backbone=backbone, diffusion_train_steps=100)
    cfg.update(context_policy_options(model))
    cfg.update(pool_out_dim=1024, frozen_vision_omitted=True)
    if drop_key:
        del cfg['policy_temporal_input']  # written before the option existed
    torch.save(dict(config=cfg, model_state_dict={k: v for k, v in model.state_dict().items()
                                                  if not k.startswith('vision_encoder.')}), path)
    return cfg


@pytest.mark.parametrize('kind', ['baseline', 'bag'])
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_checkpoint_round_trip_restores_plain_and_old_configs_load_as_observer_summary(
        monkeypatch, bundle, tmp_path, kind, backbone):
    from eval.eval_intention import load_intention_model
    torch.set_num_threads(2)
    patches, cls, state, lengths, ticks = episode()
    model = make_model(monkeypatch, bundle, kind, 'plain', action_backbone=backbone)
    wake(model.intention_head)
    perturb(model.policy_temporal_encoder.frame.parameters())  # as if trained
    model = with_text(model).eval()
    cfg = save_policy(model, tmp_path / 'plain.pt', kind, backbone)
    assert cfg['policy_temporal_input'] == 'plain'
    summary_model = with_text(make_model(monkeypatch, bundle, kind, 'observer_summary',
                                         action_backbone=backbone)).eval()
    save_policy(summary_model, tmp_path / 'old.pt', kind, backbone, drop_key=True)
    save_policy(model, tmp_path / 'stripped_key.pt', kind, backbone, drop_key=True)
    bundle.unlink()  # reconstruction needs only the saved config and weights

    loaded, loaded_cfg = load_intention_model(str(tmp_path / 'plain.pt'), torch.device('cpu'))
    loaded = with_text(loaded)
    assert loaded.policy_temporal_input == 'plain' and loaded_cfg['policy_temporal_input'] == 'plain'
    assert loaded.policy_temporal_encoder.frame is not None and not loaded.training
    for key in frame_keys(model):
        assert torch.equal(loaded.state_dict()[key], model.state_dict()[key]), key
    with torch.no_grad():
        context = model.context_sequence(patches, cls, state, lengths, ticks)
        assert torch.equal(loaded.context_sequence(patches, cls, state, lengths, ticks), context)
        cond = model.action_condition(torch.randn(2, 1, 1024), torch.randn(2, 1, 8), context[:, 3])
        torch.manual_seed(5)
        expected = model.intention_head.sample(cond)
        torch.manual_seed(5)
        assert torch.equal(loaded.intention_head.sample(cond), expected)
    payloads, _ = stream_payloads(loaded, patches, cls, state, 3)
    for t, payload in enumerate(payloads):
        torch.testing.assert_close(payload, context[:, t], atol=3e-5, rtol=3e-5)

    old, old_cfg = load_intention_model(str(tmp_path / 'old.pt'), torch.device('cpu'))
    old = with_text(old)
    assert 'policy_temporal_input' not in torch.load(tmp_path / 'old.pt', weights_only=False)['config']
    assert old.policy_temporal_input == 'observer_summary' and old.policy_temporal_encoder.frame is None
    assert frame_keys(old) == []
    with torch.no_grad():
        assert torch.equal(old.context_sequence(patches, cls, state, lengths, ticks),
                           summary_model.context_sequence(patches, cls, state, lengths, ticks))
    # A plain checkpoint whose config lost the key cannot silently load as observer_summary.
    with pytest.raises(ValueError, match='missing trained parameters'):
        load_intention_model(str(tmp_path / 'stripped_key.pt'), torch.device('cpu'))


def test_context_policy_options_records_the_input(monkeypatch, bundle):
    from data.task_context_policy_dataset import context_policy_options
    for kind in ('baseline', 'bag'):
        for value in ('observer_summary', 'plain'):
            options = context_policy_options(make_model(monkeypatch, bundle, kind, value))
            assert options['policy_temporal_input'] == value and options['policy_temporal_mamba']
    # bc_* / O0: no Mamba, always the default.
    bc = make_model(monkeypatch, bundle, 'baseline', 'observer_summary', policy_temporal_mamba=False)
    assert context_policy_options(bc)['policy_temporal_input'] == 'observer_summary'
    assert bc.policy_temporal_encoder is None


# --------------------------------------------------------------------------
# 6. Validation: model, CLI, runner construction and resume
# --------------------------------------------------------------------------
@pytest.mark.parametrize('kind', ['baseline', 'bag'], ids=['bc', 'O0'])
def test_model_rejects_plain_without_the_mamba_and_unknown_inputs(monkeypatch, bundle, kind):
    with pytest.raises(ValueError, match='requires the policy temporal Mamba'):
        make_model(monkeypatch, bundle, kind, 'plain', policy_temporal_mamba=False)
    make_model(monkeypatch, bundle, kind, 'observer_summary', policy_temporal_mamba=False)  # valid
    for temporal in (True, False):
        with pytest.raises(ValueError, match='Unknown policy temporal input'):
            make_model(monkeypatch, bundle, kind, 'summary', policy_temporal_mamba=temporal)


CLI = ['--output', 'unused', '--task-context-checkpoint', 'observer.pt', '--task-context-split-manifest',
       'split.json', '--task-context-fusion', 'aci', '--temporal-sampling', 'episode', '--head-type',
       'diffusion', '--gripper-state-source', 'causal']
BAG_CLI = ['--task-context-bag-text', '--use-task-text', '--text-encoder-type', 'bag']
B_RUN = ['--variants', 'bc_no_memory', 'baseline_no_memory', '--policy-temporal-mamba']
O1_RUN = BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', '0.2', '--policy-temporal-mamba']
O0_RUN = BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', '0.2']
PLAIN = ['--policy-temporal-input', 'plain']


def test_cli_accepts_plain_for_the_history_arms():
    from scripts.run_intention_ablation import parse_args
    for run in (B_RUN, O1_RUN, O0_RUN):
        assert parse_args(CLI + run).policy_temporal_input == 'observer_summary'  # default
    for run in (B_RUN, O1_RUN):
        args = parse_args(CLI + run + PLAIN)
        assert args.policy_temporal_input == 'plain' and args.policy_temporal_mamba
    assert parse_args(CLI + B_RUN + ['--policy-temporal-input', 'observer_summary']).policy_temporal_input == \
        'observer_summary'


@pytest.mark.parametrize('run', [['--variants', 'bc_no_memory'], O0_RUN], ids=['bc', 'O0'])
def test_cli_rejects_plain_without_the_mamba(capsys, run):
    from scripts.run_intention_ablation import parse_args
    parse_args(CLI + run)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parse_args(CLI + run + PLAIN)
    assert '--policy-temporal-input plain requires --policy-temporal-mamba' in capsys.readouterr().err


def test_cli_rejects_an_unknown_input(capsys):
    from scripts.run_intention_ablation import parse_args
    with pytest.raises(SystemExit):
        parse_args(CLI + B_RUN + ['--policy-temporal-input', 'summary'])
    assert 'invalid choice' in capsys.readouterr().err


def test_shared_validator_rejects_plain_without_the_mamba():
    from data.task_context_policy_dataset import validate_policy_temporal_arguments
    args = SimpleNamespace(memory_consolidation_key='perceptual', task_context_trainable=False,
                           task_context_checkpoint='observer.pt', task_context_fusion='aci',
                           policy_temporal_width=16, policy_temporal_layers=1, variants=['baseline_no_memory'],
                           policy_temporal_mamba=False, policy_temporal_input='plain')
    with pytest.raises(ValueError, match='requires --policy-temporal-mamba'):
        validate_policy_temporal_arguments(args)
    args.policy_temporal_mamba = True
    validate_policy_temporal_arguments(args)
    del args.policy_temporal_input  # namespaces from before the option default to observer_summary
    validate_policy_temporal_arguments(args)


def call_keywords(function, call_name):
    """Keyword-argument expressions of the first call named call_name in a function's source."""
    tree = ast.parse(inspect.getsource(function))
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and getattr(node.func, 'id', None) == call_name)
    return {kw.arg: kw.value for kw in call.keywords if kw.arg}, tree


def evaluate(expression, namespace):
    return eval(compile(ast.Expression(expression), '<source>', 'eval'), namespace)


def runner_variant_options(name, args, keys):
    """Evaluate the runner's per-variant ALIGNIntentionModel keywords for one variant name."""
    import scripts.run_intention_ablation as runner
    keywords, tree = call_keywords(runner.main, 'ALIGNIntentionModel')
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == 'name'
                and any(getattr(getattr(c, 'func', None), 'id', None) == 'ALIGNIntentionModel'
                        for c in ast.walk(node)))
    namespace = dict(name=name, args=args)
    flags = {'intent', 'memory', 'full_history', 'bc', 'stripped', 'context', 'scratch'}
    for statement in loop.body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id in flags):
            exec(compile(ast.Module(body=[statement], type_ignores=[]), '<runner>', 'exec'), namespace)
    return {key: evaluate(keywords[key], namespace) for key in keys}


@pytest.mark.parametrize('name,mamba,expected', [
    ('bc_no_memory', False, 'observer_summary'), ('bc_memory', False, 'observer_summary'),
    ('baseline_no_memory', True, 'plain'), ('baseline_memory', True, 'plain'),
    ('context_no_memory', True, 'plain'), ('context_memory', True, 'plain'),
])
def test_runner_builds_bc_arms_with_observer_summary(name, mamba, expected):
    keys = ('policy_temporal_mamba', 'policy_temporal_input')
    options = runner_variant_options(name, SimpleNamespace(policy_temporal_mamba=True,
                                                           policy_temporal_input='plain'), keys)
    assert options == dict(policy_temporal_mamba=mamba, policy_temporal_input=expected)
    # With the default the option is observer_summary everywhere.
    options = runner_variant_options(name, SimpleNamespace(policy_temporal_mamba=True,
                                                           policy_temporal_input='observer_summary'), keys)
    assert options['policy_temporal_input'] == 'observer_summary'


def test_reloaders_and_trainer_pass_the_saved_input_through():
    import scripts.run_intention_ablation as runner
    import training.train_intention as trainer
    keywords, _ = call_keywords(runner.evaluate_existing, 'ALIGNIntentionModel')
    assert evaluate(keywords['policy_temporal_input'], dict(config={})) == 'observer_summary'
    assert evaluate(keywords['policy_temporal_input'], dict(config=dict(policy_temporal_input='plain'))) == 'plain'
    keywords, _ = call_keywords(trainer.build_model, 'ALIGNIntentionModel')
    assert evaluate(keywords['policy_temporal_input'], dict(args=SimpleNamespace())) == 'observer_summary'
    assert evaluate(keywords['policy_temporal_input'],
                    dict(args=SimpleNamespace(policy_temporal_input='plain'))) == 'plain'
    assert 'config.update(context_policy_options(model))' in inspect.getsource(runner.main)


def write_manifest(path, options, drop_key=False):
    from scripts.run_intention_ablation import parse_args
    args = parse_args(['--output', str(path), *options])
    manifest = dict(vars(args), commit='original', train_episodes=['ep_0'])
    if drop_key:
        del manifest['policy_temporal_input']
    (path / 'manifest.json').write_text(json.dumps(manifest, default=str))
    return args


def test_resume_arguments_restore_plain_and_old_manifests_default_to_observer_summary(tmp_path):
    from scripts.run_intention_ablation import parse_args
    write_manifest(tmp_path, CLI[2:] + B_RUN + PLAIN)
    assert parse_args(['--output', str(tmp_path), '--resume']).policy_temporal_input == 'plain'
    write_manifest(tmp_path, CLI[2:] + B_RUN, drop_key=True)
    assert parse_args(['--output', str(tmp_path), '--resume']).policy_temporal_input == 'observer_summary'


def test_main_resume_checks_the_policy_temporal_input(monkeypatch, bundle, tmp_path):
    out = tmp_path / 'B'
    common = ['--task-context-checkpoint', str(bundle), '--task-context-split-manifest', 'split.json',
              '--task-context-fusion', 'aci', '--temporal-sampling', 'episode', '--head-type', 'diffusion',
              '--gripper-state-source', 'causal', '--cameras', 'image', '--vision-backbone', 'dinov2_vitb14',
              '--batch-size', '1', *B_RUN]
    resume = ['--output', str(out), '--resume']
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), *common, *PLAIN])
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['policy_temporal_input'] == 'plain'
    run_main_until_data(monkeypatch, bundle, resume)  # restored from the manifest
    assert json.loads((out / 'manifest.json').read_text())['policy_temporal_input'] == 'plain'
    with pytest.raises(ValueError, match='Resume policy temporal configuration mismatch: policy_temporal_input'):
        run_main_until_data(monkeypatch, bundle, resume + ['--policy-temporal-input', 'observer_summary'])

    del manifest['policy_temporal_input']  # a manifest written before the option existed
    (out / 'manifest.json').write_text(json.dumps(manifest))
    run_main_until_data(monkeypatch, bundle, resume)
    assert json.loads((out / 'manifest.json').read_text())['policy_temporal_input'] == 'observer_summary'
    (out / 'manifest.json').write_text(json.dumps(manifest))  # the old manifest again
    with pytest.raises(ValueError, match='Resume policy temporal configuration mismatch: policy_temporal_input'):
        run_main_until_data(monkeypatch, bundle, resume + PLAIN)


# --------------------------------------------------------------------------
# 7. Training steps through the production trainer
# --------------------------------------------------------------------------
ARMS = [pytest.param('baseline', 0., id='B1'), pytest.param('bag', .2, id='O1')]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
@pytest.mark.parametrize('kind,dropout', ARMS)
def test_plain_history_arm_trains_the_frame_and_keeps_the_observer_frozen(monkeypatch, bundle, kind, dropout,
                                                                         backbone, device):
    from data.task_context_policy_dataset import policy_parameter_groups
    from training.train_intention import train_v4_epoch, validate
    torch.set_num_threads(2)
    device = torch.device(device)
    model = make_model(monkeypatch, bundle, kind, 'plain', device=device, action_backbone=backbone,
                       task_context_dropout=dropout)
    assert model.intention_head.task_context_dropout == dropout
    frozen = {k: v.detach().clone() for k, v in model.task_context.state_dict().items()}
    frame = {k: v.detach().clone() for k, v in model.policy_temporal_encoder.frame.state_dict().items()}
    lr = 1e-3
    # No weight decay: any frame change comes from its action-loss gradient.
    optimizer = torch.optim.AdamW(policy_parameter_groups(model, lr), lr=lr, weight_decay=0.)
    frame_ids = {id(p) for p in model.policy_temporal_encoder.frame.parameters()}
    assert all(g['lr'] == lr for g in optimizer.param_groups
               if frame_ids & {id(p) for p in g['params']})
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type='diffusion', skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    torch.manual_seed(0)
    batch = dict(frames_segment=torch.randn(2, 9, 257, 768), states_segment=torch.randn(2, 9, 7),
                 actions_segment=torch.rand(2, 9, 7), segment_len=torch.tensor([9, 7]),
                 observation_timesteps=torch.arange(9.).expand(2, -1), texts=['bowl', 'stove'])
    for _ in range(3):  # ACI attention outputs start at zero; context gradients appear after a step
        loss, _ = train_v4_epoch(model, [batch], optimizer, device, args)
        assert 0 < loss < float('inf')
    grads = [p.grad for p in model.policy_temporal_encoder.frame.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    after = model.policy_temporal_encoder.frame.state_dict()
    changed = [k for k, v in frame.items() if v.is_floating_point() and not torch.equal(after[k], v)]
    assert changed and 'time.frequencies' not in changed
    for key, value in frozen.items():
        torch.testing.assert_close(model.task_context.state_dict()[key], value, rtol=0, atol=0)
    assert all(p.grad is None for p in model.task_context.parameters())
    val_loss, _, _ = validate(model, [batch], device, args)
    assert 0 < val_loss < float('inf')


@pytest.mark.parametrize('source_input,target_input', [('observer_summary', 'plain'), ('plain', 'observer_summary')])
def test_policy_warm_start_refuses_a_different_policy_temporal_input(monkeypatch, bundle, tmp_path,
                                                                    source_input, target_input):
    """Name/shape matching would copy the Mamba but leave (or drop) the frame projection."""
    from data.task_context_policy_dataset import warm_start_policy
    source = make_model(monkeypatch, bundle, 'baseline', source_input)
    path = tmp_path / 'source.pt'
    save_policy(source, path, 'baseline', 'unet')
    with pytest.raises(ValueError, match='policy temporal input'):
        warm_start_policy(make_model(monkeypatch, bundle, 'baseline', target_input), path)
    assert warm_start_policy(make_model(monkeypatch, bundle, 'baseline', source_input), path)['tensors_copied'] > 0
