"""Task-context condition dropout, the null code and classifier-free guidance (Phase 2 oracle arms).

O0/O1 = context_no_memory with a bag-of-words instruction code, trained with
--task-context-dropout p: each training window hides its task + execution ACI
slots with probability p (exactly as baseline_*/bc_* heads always do), so one
network also holds the no-code policy. At evaluation head.null_task_context
hides the code and head.guidance_weight w mixes eps_null + w (eps_code - eps_null).
"""
import ast
import inspect
import json
import math
from types import MethodType, SimpleNamespace

import pytest
import torch

from tests.test_task_context_policy import bundle, FakeVision, inputs  # noqa: F401

BASE = dict(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, action_dim=7,
            chunk_size=4, history_size=1, head_d_model=32, transformer_heads=4,
            diffusion_loss_repeats=1, task_context_fusion='aci', task_context_fusion_dim=16,
            policy_temporal_width=16)
BAG = dict(task_context_bag_text=True, use_text=True, text_encoder_type='bag',
           text_vocab=['bowl', 'plate', 'stove'], text_dim=16)
ARCH = [pytest.param(head, backbone, temporal, id=f'{head}-{backbone}-{"O1" if temporal else "O0"}')
        for head in ('diffusion', 'flow_matching') for backbone in ('unet', 'transformer')
        for temporal in (True, False)]


def make_model(monkeypatch, bundle, *, head_type='diffusion', backbone='unet', temporal=True,
               dropout=.2, bag=True, **overrides):
    from models.align_intention import ALIGNIntentionModel
    monkeypatch.setattr('models.align_intention.VisionEncoder', FakeVision)
    cfg = dict(BASE, head_type=head_type, action_backbone=backbone, policy_temporal_mamba=temporal,
               task_context_dropout=dropout)
    if bag:
        cfg.update(BAG)
    cfg.update(overrides)
    model = ALIGNIntentionModel(**cfg, task_context_checkpoint=str(bundle))
    model._build_head_and_bank(1024)
    return model


def head_inputs(head, n, seed=0):
    """Visual, encoded state and a full payload; a private generator leaves the global RNG alone."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 1, head.visual_dim, generator=g), torch.randn(n, 1, head.state_dim, generator=g),
            torch.randn(n, head.context_count, head.context_dim, generator=g))


def presence(head, cond):
    return cond[:, 0, -head.context_count:]


def wake(head, std=.2):
    """Zero-initialized attention/output layers would hide leaks: make every read non-trivial."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        for module in head.unet.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                torch.nn.init.normal_(module.weight, std=std)


def base_denoiser(head):
    from models.intention_head import DiffusionPolicyHead, FlowMatchingPolicyHead
    if isinstance(head, DiffusionPolicyHead):
        return DiffusionPolicyHead, 'predict_noise'
    return FlowMatchingPolicyHead, 'predict_velocity'


def denoiser_time(head, n):
    from models.intention_head import DiffusionPolicyHead
    if isinstance(head, DiffusionPolicyHead):
        return torch.full((n,), 37, dtype=torch.long)
    return torch.full((n,), .4)


def null_condition(model, visual, states, payload):
    head = model.intention_head
    head.null_task_context = True
    try:
        return model.action_condition(visual, states, payload)
    finally:
        head.null_task_context = False


# --------------------------------------------------------------------------
# 1. Training-mode dropout of the task + execution slots
# --------------------------------------------------------------------------
@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_training_dropout_hides_task_and_execution_together_at_rate_p(monkeypatch, bundle, head_type,
                                                                        backbone, temporal):
    p, n = .3, 4000
    model = make_model(monkeypatch, bundle, head_type=head_type, backbone=backbone, temporal=temporal, dropout=p)
    head = model.intention_head
    assert model.task_context_dropout == p and head.task_context_dropout == p
    assert head.context_count == 5 + int(temporal) and head.temporal_tokens == int(temporal)
    assert not head.null_task_context and head.guidance_weight == 1. and head._guidance is None
    visual, states, payload = head_inputs(head, n)
    code = slice(0, head.context_tokens + 1)

    model.train()
    torch.manual_seed(0)
    cond = model.action_condition(visual, states, payload)
    flags = presence(head, cond)
    assert set(flags.unique().tolist()) <= {0., 1.}
    # Task and execution slots are hidden together, per window.
    assert torch.equal(flags[:, code], flags[:, :1].expand(-1, head.context_tokens + 1))
    if temporal:
        assert (flags[:, -1] == 1).all()  # the policy temporal token is never dropped
    rate = (flags[:, 0] == 0).float().mean().item()
    assert abs(rate - p) < 4 * math.sqrt(p * (1 - p) / n), rate

    # Only the presence flags change: state, payload and visual values are untouched.
    model.eval()
    reference = model.action_condition(visual, states, payload)
    assert torch.equal(cond[..., :-head.context_count], reference[..., :-head.context_count])
    assert (presence(head, reference) == 1).all()

    # A fixed seed reproduces the mask; another seed draws a different one.
    model.train()
    torch.manual_seed(0)
    assert torch.equal(model.action_condition(visual, states, payload), cond)
    torch.manual_seed(1)
    assert not torch.equal(presence(head, model.action_condition(visual, states, payload)), flags)


@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_eval_mode_and_zero_dropout_never_hide_or_consume_rng(monkeypatch, bundle, head_type, backbone, temporal):
    for dropout, mode in ((.5, 'eval'), (0., 'train')):
        model = make_model(monkeypatch, bundle, head_type=head_type, backbone=backbone, temporal=temporal,
                           dropout=dropout)
        model.train(mode == 'train')
        head = model.intention_head
        visual, states, payload = head_inputs(head, 500)
        before = torch.get_rng_state()
        for _ in range(3):
            assert (presence(head, model.action_condition(visual, states, payload)) == 1).all()
        # p = 0 keeps pre-dropout training runs bit-identical: no extra random draws.
        assert torch.equal(torch.get_rng_state(), before)


def test_null_code_hides_task_and_execution_in_every_mode(monkeypatch, bundle):
    model = make_model(monkeypatch, bundle, dropout=.2)
    head = model.intention_head
    visual, states, payload = head_inputs(head, 64)
    for mode in (True, False):
        model.train(mode)
        flags = presence(head, null_condition(model, visual, states, payload))
        assert (flags[:, :5] == 0).all() and (flags[:, 5] == 1).all()


@pytest.mark.parametrize('kind', ['diffusion', 'flow_matching'])
def test_one_draw_per_window_is_shared_by_every_noise_repeat(monkeypatch, bundle, kind):
    model = make_model(monkeypatch, bundle, head_type=kind, dropout=.5, diffusion_loss_repeats=3,
                       flow_loss_repeats=3)
    head = model.intention_head
    assert head.loss_repeats == 3
    model.train()
    visual, states, payload = head_inputs(head, 16)
    torch.manual_seed(2)
    cond = model.action_condition(visual, states, payload)
    flags = presence(head, cond)
    assert 0 < (flags[:, 0] == 0).sum() < len(flags)
    seen = []
    handle = head.unet.register_forward_pre_hook(lambda module, args, kwargs: seen.append(args[1]),
                                                 with_kwargs=True)
    try:
        head.loss(torch.rand(16, 4, 7), cond)
    finally:
        handle.remove()
    assert len(seen) == 1
    assert torch.equal(presence(head, seen[0]), flags.repeat(3, 1))


# --------------------------------------------------------------------------
# 2. Hidden windows cannot read the code
# --------------------------------------------------------------------------
@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_hidden_window_loss_ignores_the_hidden_payload(monkeypatch, bundle, head_type, backbone, temporal):
    model = make_model(monkeypatch, bundle, head_type=head_type, backbone=backbone, temporal=temporal, dropout=.5)
    head = model.intention_head
    wake(head)
    model.train()
    n = 16
    visual, states, payload = head_inputs(head, n)
    perturbed = payload.clone()
    perturbed[:, :head.context_tokens + 1] = 100 * torch.randn_like(perturbed[:, :head.context_tokens + 1])
    torch.manual_seed(5)
    cond = model.action_condition(visual, states, payload)
    torch.manual_seed(5)
    cond_perturbed = model.action_condition(visual, states, perturbed)
    flags = presence(head, cond)
    assert torch.equal(flags, presence(head, cond_perturbed))  # same RNG, same mask
    hidden = (flags[:, 0] == 0).nonzero().squeeze(1)
    kept = (flags[:, 0] == 1).nonzero().squeeze(1)
    assert len(hidden) and len(kept)
    target = torch.rand(n, head.chunk_size, head.action_dim)

    def loss(c, rows):
        torch.manual_seed(11)  # identical diffusion/flow times and noise
        return head.loss(target[rows], c[rows])

    hidden_loss = loss(cond, hidden)
    assert torch.isfinite(hidden_loss)
    assert torch.equal(hidden_loss, loss(cond_perturbed, hidden))
    # Non-vacuous: the same perturbation changes the loss of windows that keep their code.
    assert not torch.allclose(loss(cond, kept), loss(cond_perturbed, kept))


@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
@pytest.mark.parametrize('temporal', [True, False])
def test_all_hidden_windows_send_no_gradient_to_the_text_code(monkeypatch, bundle, backbone, temporal):
    torch.set_num_threads(2)
    model = make_model(monkeypatch, bundle, backbone=backbone, temporal=temporal, dropout=.5)
    head = model.intention_head
    wake(head)
    _, patches, cls, state, lengths, ticks = inputs()

    def run(draw):
        model.zero_grad(set_to_none=True)
        model.train()
        model.encode_task_text(['bowl stove', 'plate'])
        context = model.context_sequence(patches, cls, state, lengths, ticks)[:, 3]
        visual, encoded = torch.randn(2, 1, 1024), torch.randn(2, 1, 8)
        with monkeypatch.context() as m:
            # Force the per-window draw: 0 < p hides every window, .99 >= p keeps every window.
            m.setattr(torch, 'rand', lambda *size, device=None, **kw: torch.full(size, draw, device=device))
            cond = model.action_condition(visual, encoded, context)
        torch.manual_seed(3)
        head.loss(torch.rand(2, 4, 7), cond).backward()
        slot = head.unet.context_slot.weight if backbone == 'unet' else head.unet.slot.weight
        return presence(head, cond), model.text_context_projection.weight.grad, slot.grad

    flags, grad, slot = run(0.)
    assert (flags[:, :5] == 0).all()
    assert grad is None or grad.abs().sum() == 0
    assert slot is None or slot[:5].abs().sum() == 0
    if temporal:
        assert slot[5].abs().sum() > 0
    flags, grad, slot = run(.99)
    assert (flags == 1).all()
    assert grad is not None and grad.abs().sum() > 0 and slot[:5].abs().sum() > 0


# --------------------------------------------------------------------------
# 3. Null code and classifier-free guidance at sampling time
# --------------------------------------------------------------------------
def guided_model(monkeypatch, bundle, head_type, backbone, temporal, dropout=.2, **overrides):
    model = make_model(monkeypatch, bundle, head_type=head_type, backbone=backbone, temporal=temporal,
                       dropout=dropout, **overrides)
    wake(model.intention_head)
    model.eval()
    visual, states, payload = head_inputs(model.intention_head, 3, seed=4)
    return model, model.action_condition(visual, states, payload), (visual, states, payload)


def count_passes(head):
    calls = []
    return calls, head.unet.register_forward_hook(lambda *a: calls.append(1))


@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_weight_one_is_the_original_single_pass_sampler(monkeypatch, bundle, head_type, backbone, temporal):
    model, cond, _ = guided_model(monkeypatch, bundle, head_type, backbone, temporal)
    head = model.intention_head
    calls, handle = count_passes(head)
    torch.manual_seed(4)
    sample = head.sample(cond)
    handle.remove()
    steps = head.num_inference_steps
    assert len(calls) == steps * (2 if getattr(head, 'solver', 'euler') == 'heun' else 1)
    # The pre-guidance sampler: the base class sample with the base class denoiser.
    base, name = base_denoiser(head)
    with monkeypatch.context() as m:
        m.setattr(head, name, MethodType(getattr(base, name), head))
        torch.manual_seed(4)
        original = base.sample(head, cond, visual_context=cond)
    assert torch.equal(sample, original)
    head.guidance_weight = 1  # an int weight is the same normal sampler
    torch.manual_seed(4)
    assert torch.equal(head.sample(cond), original)


@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_weight_zero_is_the_null_code_sample(monkeypatch, bundle, head_type, backbone, temporal):
    model, cond, inputs_ = guided_model(monkeypatch, bundle, head_type, backbone, temporal)
    head = model.intention_head
    null_cond = null_condition(model, *inputs_)
    # The unconditional estimate uses exactly the null-code (and training-dropped) condition.
    assert torch.equal(head.remove_context(cond, task=True, execution=True), null_cond)
    head.guidance_weight = 0.
    calls, handle = count_passes(head)
    torch.manual_seed(4)
    zero = head.sample(cond)
    handle.remove()
    assert len(calls) == 2 * head.num_inference_steps
    head.guidance_weight = 1.
    head.null_task_context = True
    torch.manual_seed(4)
    null = head.sample(null_cond)
    assert torch.equal(zero, null)
    # Non-vacuous: the code changes the denoiser output.
    base, name = base_denoiser(head)
    x, t = torch.randn(3, head.chunk_size, head.action_dim), denoiser_time(head, 3)
    code_eps = getattr(base, name)(head, x, t, cond, visual_kv=head.unet.prepare_visual_context(cond))
    null_eps = getattr(base, name)(head, x, t, null_cond, visual_kv=head.unet.prepare_visual_context(null_cond))
    assert not torch.allclose(code_eps, null_eps)


@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_weight_two_mixes_one_conditional_and_one_null_estimate(monkeypatch, bundle, head_type, backbone, temporal):
    model, cond, inputs_ = guided_model(monkeypatch, bundle, head_type, backbone, temporal)
    head = model.intention_head
    base, name = base_denoiser(head)
    head.guidance_weight = 2.
    recorded = []
    hook = head.unet.register_forward_pre_hook(lambda *a: recorded.append(head._guidance))
    torch.manual_seed(4)
    head.sample(cond)
    hook.remove()
    assert head._guidance is None
    assert len(recorded) == 2 * head.num_inference_steps
    weight, null_cond, null_kv = recorded[0]
    assert weight == 2. and torch.equal(null_cond, null_condition(model, *inputs_))

    x, t = torch.randn(3, head.chunk_size, head.action_dim), denoiser_time(head, 3)
    code_kv = head.unet.prepare_visual_context(cond)
    eps_code = getattr(base, name)(head, x, t, cond, visual_kv=code_kv)
    eps_null = getattr(base, name)(head, x, t, null_cond, visual_kv=head.unet.prepare_visual_context(null_cond))
    head._guidance = recorded[0]  # exactly as sample() sets it
    try:
        guided = getattr(head, name)(x, t, cond, visual_kv=code_kv)
    finally:
        head._guidance = None
    torch.testing.assert_close(guided, eps_null + 2. * (eps_code - eps_null))
    assert not torch.allclose(guided, eps_code)
    # Without the guidance state the override is the plain conditional denoiser.
    assert torch.equal(getattr(head, name)(x, t, cond, visual_kv=code_kv), eps_code)


@pytest.mark.parametrize('head_type', ['diffusion', 'flow_matching'])
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_single_step_guided_sample_matches_a_manual_sampler(monkeypatch, bundle, head_type, backbone):
    model, cond, inputs_ = guided_model(monkeypatch, bundle, head_type, backbone, True)
    head = model.intention_head
    head.clip_denoised = False
    base, name = base_denoiser(head)
    null_cond = null_condition(model, *inputs_)
    head.guidance_weight = 3.
    torch.manual_seed(6)
    guided = head.sample(cond, num_steps=1)
    torch.manual_seed(6)
    x = torch.randn(3, head.chunk_size, head.action_dim)
    if head_type == 'diffusion':
        index = int(head.sampling_timesteps(1)[0])
        t = torch.full((3,), index, dtype=torch.long)
    else:
        t = torch.ones(3)
    eps_code = getattr(base, name)(head, x, t, cond, visual_kv=head.unet.prepare_visual_context(cond))
    eps_null = getattr(base, name)(head, x, t, null_cond, visual_kv=head.unet.prepare_visual_context(null_cond))
    eps = eps_null + 3. * (eps_code - eps_null)
    if head_type == 'diffusion':
        expected = (x - head.sigma[index] * eps) / head.alpha_bar[index].sqrt()
    else:
        expected = x - eps  # one Euler step from t=1 to t=0
    torch.testing.assert_close(guided, expected)


def test_guidance_state_is_cleared_when_the_denoiser_raises(monkeypatch, bundle):
    model, cond, _ = guided_model(monkeypatch, bundle, 'diffusion', 'transformer', True)
    head = model.intention_head
    head.guidance_weight = 2.
    seen = []

    def fail(*args, **kwargs):
        seen.append(head._guidance)
        raise RuntimeError('denoiser failed')

    with monkeypatch.context() as m:
        m.setattr(head.unet, 'forward', fail)
        with pytest.raises(RuntimeError, match='denoiser failed'):
            head.sample(cond)
    assert seen and seen[0] is not None and seen[0][0] == 2.
    assert head._guidance is None
    head.guidance_weight = 1.
    calls, handle = count_passes(head)
    head.sample(cond)
    handle.remove()
    assert len(calls) == head.num_inference_steps


@pytest.mark.parametrize('weight', [-.5, -1e-9, float('inf'), float('-inf'), float('nan')])
def test_invalid_guidance_weights_are_rejected(monkeypatch, bundle, weight):
    model, cond, _ = guided_model(monkeypatch, bundle, 'flow_matching', 'unet', True)
    head = model.intention_head
    head.guidance_weight = weight
    with pytest.raises(ValueError, match='finite and nonnegative'):
        head.sample(cond)
    assert head._guidance is None


@pytest.mark.parametrize('temporal', [True, False], ids=['baseline', 'bc'])
def test_guidance_is_rejected_on_stripped_heads(monkeypatch, bundle, temporal):
    model = make_model(monkeypatch, bundle, temporal=temporal, dropout=0., bag=False,
                       task_context_strip_tokens=True).eval()
    head = model.intention_head
    assert head.strip_task_context and head.task_context_dropout == 0.
    cond = model.action_condition(*head_inputs(head, 2))
    head.guidance_weight = 1.
    head.sample(cond)  # the ordinary sampler still works
    head.guidance_weight = 2.
    with pytest.raises(ValueError, match='hides it'):
        head.sample(cond)
    assert head._guidance is None


def test_guidance_is_rejected_with_the_null_code_or_without_dropout_training(monkeypatch, bundle):
    model, cond, _ = guided_model(monkeypatch, bundle, 'diffusion', 'unet', True)
    head = model.intention_head
    head.null_task_context = True
    head.guidance_weight = 2.
    with pytest.raises(ValueError, match='hides it'):
        head.sample(cond)
    head.guidance_weight = 1.
    head.sample(cond)  # null code with the normal sampler is the "null" evaluation cell
    model, cond, _ = guided_model(monkeypatch, bundle, 'diffusion', 'unet', True, dropout=0.)
    head = model.intention_head
    head.sample(cond)
    head.guidance_weight = 2.
    with pytest.raises(ValueError, match='task-context dropout'):
        head.sample(cond)
    assert head._guidance is None


# --------------------------------------------------------------------------
# 4. Construction validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize('dropout', [1., 1.5, -.1, float('nan')])
def test_model_rejects_dropout_outside_unit_interval(monkeypatch, bundle, dropout):
    with pytest.raises(ValueError, match='dropout'):
        make_model(monkeypatch, bundle, dropout=dropout)


@pytest.mark.parametrize('overrides', [
    dict(bag=False, task_context_strip_tokens=True),
    dict(bag=False, task_context_strip_tokens=True, temporal=False),
    dict(bag=False, temporal=False, task_context_fusion='cross_attention'),
    dict(bag=False, temporal=False, task_context_fusion='additive'),
], ids=['baseline', 'bc', 'cross_attention', 'additive'])
def test_model_rejects_dropout_without_aci_task_slots(monkeypatch, bundle, overrides):
    with pytest.raises(ValueError, match='dropout'):
        make_model(monkeypatch, bundle, dropout=.2, **overrides)
    make_model(monkeypatch, bundle, dropout=0., **overrides)  # the same arm without dropout is valid


def test_model_rejects_dropout_without_an_observer(monkeypatch):
    from models.align_intention import ALIGNIntentionModel
    monkeypatch.setattr('models.align_intention.VisionEncoder', FakeVision)
    with pytest.raises(ValueError, match='dropout'):
        ALIGNIntentionModel(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, action_dim=7,
                            chunk_size=4, history_size=1, head_d_model=8, head_type='diffusion',
                            task_context_dropout=.2)


def aci_head(kind='diffusion', **options):
    from models.context_aci_head import ACIContextDiffusionPolicyHead, ACIContextFlowMatchingPolicyHead
    head_class = ACIContextDiffusionPolicyHead if kind == 'diffusion' else ACIContextFlowMatchingPolicyHead
    return head_class(cond_dim=8 + 256 * 4, state_dim=8, visual_token_dim=4, num_cameras=1, context_tokens=4,
                      context_dim=4, context_fusion='aci', context_fusion_dim=16, action_dim=7, hidden_dim=8,
                      time_dim=64, chunk_size=4, **options)


@pytest.mark.parametrize('kind', ['diffusion', 'flow_matching'])
def test_aci_head_validates_dropout(kind):
    head = aci_head(kind, task_context_dropout=.25)
    assert head.task_context_dropout == .25 and not head.strip_task_context
    assert aci_head(kind).task_context_dropout == 0.
    for value in (1., -.1, float('nan')):
        with pytest.raises(ValueError, match=r'\[0, 1\)'):
            aci_head(kind, task_context_dropout=value)
    with pytest.raises(ValueError, match='stripped'):
        aci_head(kind, strip_task_context=True, task_context_dropout=.2)
    assert aci_head(kind, strip_task_context=True).strip_task_context
    # Runtime controls are attributes, never state: checkpoints are unchanged by them.
    keys = set(head.state_dict())
    head.null_task_context, head.guidance_weight = True, 3.
    assert set(head.state_dict()) == keys
    assert not any('guidance' in k or 'null' in k or 'dropout' in k for k in keys)


# --------------------------------------------------------------------------
# 5. Checkpoint round trip
# --------------------------------------------------------------------------
def save_policy(model, path, *, head_type='diffusion', drop_key=False):
    from data.task_context_policy_dataset import context_policy_options
    cfg = dict(BASE)
    cfg.update(BAG)
    cfg.update(head_type=head_type, action_backbone='transformer', diffusion_clip_sample=True,
               diffusion_train_steps=100)
    cfg.update(context_policy_options(model))
    cfg.update(pool_out_dim=1024, frozen_vision_omitted=True)
    if drop_key:
        del cfg['task_context_dropout']  # a pre-dropout checkpoint
    torch.save(dict(config=cfg, model_state_dict={k: v for k, v in model.state_dict().items()
                                                  if not k.startswith('vision_encoder.')}), path)
    return cfg


def test_checkpoint_round_trip_restores_dropout_and_old_configs_load_as_zero(monkeypatch, bundle, tmp_path):
    from data.task_context_policy_dataset import context_policy_options
    from eval.eval_intention import load_intention_model
    model = make_model(monkeypatch, bundle, backbone='transformer', dropout=.2).eval()
    assert context_policy_options(model)['task_context_dropout'] == .2
    path = tmp_path / 'o1.pt'
    cfg = save_policy(model, path)
    assert cfg['task_context_dropout'] == .2
    loaded, loaded_cfg = load_intention_model(str(path), torch.device('cpu'))
    head = loaded.intention_head
    assert loaded.task_context_dropout == .2 and head.task_context_dropout == .2
    assert loaded_cfg['task_context_dropout'] == .2
    assert not loaded.training and not head.null_task_context
    assert head.guidance_weight == 1. and head._guidance is None
    cond = loaded.action_condition(*head_inputs(head, 2))
    model.intention_head.guidance_weight = head.guidance_weight = 2.
    torch.manual_seed(1)
    expected = model.intention_head.sample(cond)
    torch.manual_seed(1)
    assert torch.equal(head.sample(cond), expected)

    old = tmp_path / 'old.pt'
    cfg = save_policy(model, old, drop_key=True)
    assert 'task_context_dropout' not in cfg
    loaded, _ = load_intention_model(str(old), torch.device('cpu'))
    assert loaded.task_context_dropout == 0. and loaded.intention_head.task_context_dropout == 0.
    loaded.intention_head.guidance_weight = 2.
    with pytest.raises(ValueError, match='task-context dropout'):
        loaded.intention_head.sample(cond)


def test_stripped_checkpoints_record_zero_dropout(monkeypatch, bundle):
    import scripts.run_intention_ablation as runner
    from data.task_context_policy_dataset import context_policy_options
    # A mixed-ladder manifest carries the run-wide flag; each variant's saved config is then
    # overridden by its own model's options, so B0/B1 checkpoints record (and reload with) 0.
    assert 'config.update(context_policy_options(model))' in inspect.getsource(runner.main)
    for temporal in (True, False):
        model = make_model(monkeypatch, bundle, temporal=temporal, dropout=0., bag=False,
                           task_context_strip_tokens=True)
        config = dict(task_context_dropout=.2)
        config.update(context_policy_options(model))
        assert config['task_context_dropout'] == 0.


# --------------------------------------------------------------------------
# 6. Runner CLI, per-arm construction and resume compatibility
# --------------------------------------------------------------------------
CLI = ['--output', 'unused', '--task-context-checkpoint', 'observer.pt', '--task-context-split-manifest',
       'split.json', '--task-context-fusion', 'aci', '--temporal-sampling', 'episode', '--head-type',
       'diffusion', '--gripper-state-source', 'causal']
BAG_CLI = ['--task-context-bag-text', '--use-task-text', '--text-encoder-type', 'bag']


def test_cli_accepts_the_oracle_code_arms():
    from scripts.run_intention_ablation import parse_args
    assert parse_args(CLI + BAG_CLI + ['--variants', 'context_no_memory']).task_context_dropout == 0.
    o0 = parse_args(CLI + BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', '0.2'])
    assert o0.task_context_dropout == .2 and not o0.policy_temporal_mamba and o0.task_context_bag_text
    o1 = parse_args(CLI + BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', '0.2',
                                     '--policy-temporal-mamba'])
    assert o1.task_context_dropout == .2 and o1.policy_temporal_mamba
    # A mixed ladder is accepted; its baseline_/bc_ arms are built with zero dropout (below).
    mixed = parse_args(CLI + ['--variants', 'context_no_memory', 'baseline_no_memory', 'bc_no_memory',
                              '--policy-temporal-mamba', '--task-context-dropout', '0.2'])
    assert mixed.task_context_dropout == .2


@pytest.mark.parametrize('extra,message', [
    (BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', '1.0'], 'must be in'),
    (BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout=-0.1'], 'must be in'),
    (BAG_CLI + ['--variants', 'context_no_memory', '--task-context-dropout', 'nan'], 'must be in'),
    (['--variants', 'baseline_no_memory', 'bc_no_memory', '--policy-temporal-mamba',
      '--task-context-dropout', '0.2'], 'requires --task-context-fusion aci and a context_'),
    (['--variants', 'bc_no_memory', '--task-context-dropout', '0.2'],
     'requires --task-context-fusion aci and a context_'),
], ids=['one', 'negative', 'nan', 'stripped_only', 'bc_only'])
def test_cli_rejects_invalid_dropout(capsys, extra, message):
    from scripts.run_intention_ablation import parse_args
    without = list(extra)
    if '--task-context-dropout' in without:
        index = without.index('--task-context-dropout')
        del without[index:index + 2]
    without = [a for a in without if not a.startswith('--task-context-dropout=')]
    parse_args(CLI + without)  # valid without the dropout flag
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parse_args(CLI + extra)
    assert message in capsys.readouterr().err


def test_cli_rejects_dropout_without_aci(capsys):
    from scripts.run_intention_ablation import parse_args
    common = [a if a != 'aci' else 'cross_attention' for a in CLI] + ['--variants', 'context_no_memory']
    parse_args(common)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parse_args(common + ['--task-context-dropout', '0.2'])
    assert 'requires --task-context-fusion aci' in capsys.readouterr().err


def runner_call_keywords(function, call_name):
    """Keyword-argument expressions of the first call named call_name in a runner function's source."""
    tree = ast.parse(inspect.getsource(function))
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and getattr(node.func, 'id', None) == call_name)
    return {kw.arg: kw.value for kw in call.keywords if kw.arg}, tree


def runner_variant_options(name, dropout):
    import scripts.run_intention_ablation as runner
    keywords, tree = runner_call_keywords(runner.main, 'ALIGNIntentionModel')
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == 'name'
                and any(getattr(getattr(c, 'func', None), 'id', None) == 'ALIGNIntentionModel'
                        for c in ast.walk(node)))
    namespace = dict(name=name, args=SimpleNamespace(task_context_dropout=dropout, task_context_bag_text=True))
    flags = {'intent', 'memory', 'full_history', 'bc', 'stripped', 'context', 'scratch'}
    for statement in loop.body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id in flags):
            exec(compile(ast.Module(body=[statement], type_ignores=[]), '<runner>', 'exec'), namespace)
    return {key: eval(compile(ast.Expression(keywords[key]), '<runner>', 'eval'), namespace)
            for key in ('task_context_dropout', 'task_context_strip_tokens', 'task_context_bag_text')}


@pytest.mark.parametrize('name,expected,stripped', [
    ('context_no_memory', .2, False), ('context_memory', .2, False),
    ('baseline_no_memory', 0., True), ('baseline_memory', 0., True),
    ('bc_no_memory', 0., True), ('bc_memory', 0., True),
    ('intent_no_memory', 0., False), ('plain_history', 0., False),
])
def test_runner_builds_stripped_and_legacy_arms_with_zero_dropout(name, expected, stripped):
    options = runner_variant_options(name, .2)
    assert options['task_context_dropout'] == expected
    assert bool(options['task_context_strip_tokens']) == stripped


def test_runner_existing_evaluation_restores_saved_dropout():
    import scripts.run_intention_ablation as runner
    keywords, _ = runner_call_keywords(runner.evaluate_existing, 'ALIGNIntentionModel')
    value = compile(ast.Expression(keywords['task_context_dropout']), '<runner>', 'eval')
    assert eval(value, dict(config={})) == 0.
    assert eval(value, dict(config=dict(task_context_dropout=.2))) == .2


def write_manifest(path, options, drop_key=False):
    from scripts.run_intention_ablation import parse_args
    args = parse_args(['--output', str(path), *options])
    manifest = dict(vars(args), commit='original', train_episodes=['ep_0'])
    if drop_key:
        del manifest['task_context_dropout']
    (path / 'manifest.json').write_text(json.dumps(manifest, default=str))
    return args


def test_resume_restores_dropout_and_old_manifests_default_to_zero(tmp_path):
    from scripts.run_intention_ablation import parse_args
    options = CLI[2:] + BAG_CLI + ['--variants', 'context_no_memory', '--policy-temporal-mamba']
    write_manifest(tmp_path, options + ['--task-context-dropout', '0.2'])
    assert parse_args(['--output', str(tmp_path), '--resume']).task_context_dropout == .2
    write_manifest(tmp_path, options, drop_key=True)
    assert parse_args(['--output', str(tmp_path), '--resume']).task_context_dropout == 0.


class StopAfterResumeChecks(Exception):
    pass


def run_main_until_data(monkeypatch, bundle, argv):
    """Drive run_intention_ablation.main through its manifest/resume checks on CPU, then stop."""
    import numpy as np
    import scripts.run_intention_ablation as runner
    import models.vision_config as vision_config
    dataset = SimpleNamespace(_episode_keys=['ep_0', 'ep_1'], cameras=['image'],
                              _read_frames_dinov2=lambda *a: np.zeros((1, 257, 768), dtype='f4'),
                              _dinov2_index={'__meta__': {}}, _read_text=lambda ep: 'put the bowl on the stove',
                              _get_episode_length=lambda ep: 20)
    split = dict(path='split.json', sha256='s', manifest_sha256='test', train_episodes=['ep_0'],
                 development_episodes=['ep_1'], confirmation_episodes=[], fps=20., cameras=['image'],
                 evaluation_partition='development')
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: 'test')
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(vision_config, 'validate_cache', lambda *a, **k: None)
    monkeypatch.setattr(runner, 'open_datasets', lambda *a, **k: dataset)
    monkeypatch.setattr(runner, 'policy_episode_split', lambda *a, **k: ([0], [1], dict(split)))
    monkeypatch.setattr(runner, 'source_provenance', lambda *a: dict(commit='test'))

    def stop(*a, **k):
        raise StopAfterResumeChecks

    monkeypatch.setattr(runner, 'CachedEpisodes', stop)
    with pytest.raises(StopAfterResumeChecks):
        runner.main(argv)


def test_main_resume_treats_a_manifest_without_dropout_as_zero(monkeypatch, bundle, tmp_path):
    out = tmp_path / 'run'
    common = ['--task-context-checkpoint', str(bundle), '--task-context-split-manifest', 'split.json',
              '--task-context-fusion', 'aci', '--temporal-sampling', 'episode', '--head-type', 'diffusion',
              '--gripper-state-source', 'causal', '--cameras', 'image', '--vision-backbone', 'dinov2_vitb14',
              '--batch-size', '1', '--variants', 'context_no_memory', '--policy-temporal-mamba', *BAG_CLI]
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), *common])
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['task_context_dropout'] == 0.
    del manifest['task_context_dropout']  # a manifest written before the flag existed
    (out / 'manifest.json').write_text(json.dumps(manifest))
    run_main_until_data(monkeypatch, bundle, ['--output', str(out), '--resume'])
    # Resuming with the default reached the data stage and kept dropout off.
    assert json.loads((out / 'manifest.json').read_text()).get('task_context_dropout', 0.) == 0.
    (out / 'manifest.json').write_text(json.dumps(manifest))  # the old manifest again
    with pytest.raises(ValueError, match='mismatch: task_context_dropout'):
        run_main_until_data(monkeypatch, bundle, ['--output', str(out), '--resume', '--task-context-dropout', '0.2'])


# --------------------------------------------------------------------------
# 7. One CPU training epoch and validation through the production trainer
# --------------------------------------------------------------------------
@pytest.mark.parametrize('head_type,backbone,temporal', ARCH)
def test_bag_model_trains_and_validates_with_dropout(monkeypatch, bundle, head_type, backbone, temporal):
    from training.train_intention import train_v4_epoch, validate
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = make_model(monkeypatch, bundle, head_type=head_type, backbone=backbone, temporal=temporal, dropout=.5)
    head = model.intention_head
    frozen = {k: v.detach().clone() for k, v in model.task_context.state_dict().items()}
    seen = []
    build = head._build_per_step_cond

    def record(*args, **kwargs):
        cond = build(*args, **kwargs)
        seen.append((head.training, presence(head, cond).detach().clone()))
        return cond

    monkeypatch.setattr(head, '_build_per_step_cond', record)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=head_type, skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    batch = dict(frames_segment=torch.randn(2, 9, 257, 768), states_segment=torch.randn(2, 9, 7),
                 actions_segment=torch.rand(2, 9, 7), segment_len=torch.tensor([9, 7]),
                 observation_timesteps=torch.arange(9.).expand(2, -1), texts=['bowl', 'stove'])
    loss, _ = train_v4_epoch(model, [batch], optimizer, torch.device('cpu'), args)
    assert 0 < loss < float('inf')
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    train_flags = torch.cat([flags for training, flags in seen if training])
    hidden = (train_flags[:, 0] == 0).float().mean().item()
    assert 0 < hidden < 1  # both conditional and no-code windows were trained
    for key, value in frozen.items():
        torch.testing.assert_close(model.task_context.state_dict()[key], value, rtol=0, atol=0)
    seen.clear()
    val_loss, _, _ = validate(model, [batch], torch.device('cpu'), args)
    assert 0 < val_loss < float('inf')
    assert seen and all(not training and (flags == 1).all() for training, flags in seen)
