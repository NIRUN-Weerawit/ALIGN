"""baseline_* / bc_* ablations of context_*.

baseline_*: no task/execution tokens, keeps the policy temporal Mamba.
bc_*: no context at all (no temporal Mamba either), same ACI head.
"""
from types import SimpleNamespace

import pytest
import torch

from tests.test_task_context_policy import bundle, FakeVision, inputs  # noqa: F401

CFG = dict(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, head_type='diffusion',
           diffusion_clip_sample=True, action_dim=7, chunk_size=4, history_size=1, head_d_model=8,
           task_context_fusion='aci', task_context_fusion_dim=16, policy_temporal_mamba=True,
           policy_temporal_width=16)


def stripped_model(monkeypatch, bundle, **overrides):
    from models.align_intention import ALIGNIntentionModel
    monkeypatch.setattr('models.align_intention.VisionEncoder', FakeVision)
    model = ALIGNIntentionModel(**dict(CFG, **overrides), task_context_strip_tokens=True,
                                task_context_checkpoint=str(bundle))
    model._build_head_and_bank(1024)
    return model


def test_payload_has_only_the_temporal_token_and_streams_like_the_sequence(monkeypatch, bundle, tmp_path):
    from data.task_context_policy_dataset import context_policy_options
    from eval.eval_intention import load_intention_model
    torch.set_num_threads(2)
    model = stripped_model(monkeypatch, bundle)
    assert not hasattr(model.task_context.observer, 'encoder')
    _, p, c, s, lengths, t = inputs()
    context = model.context_sequence(p, c, s, lengths, t)
    assert context.shape[-2] == 6  # 4 task + 1 execution slots (zero) + 1 temporal
    assert context[..., :5, :].abs().sum() == 0
    assert context[:, :, 5].abs().sum() > 0
    # Streaming path used in the simulator (encode_step): branch step + temporal step.
    stream = None
    for i in range(3):
        tokens, stream = model.task_context.step(p[:, i], c[:, i], s[:, i], stream)
        if stream.policy_temporal is None:
            stream.policy_temporal = model.policy_temporal_encoder.new_stream(len(s))
        temporal = model.policy_temporal_encoder.step(stream.last_summary, stream.policy_temporal)
        torch.testing.assert_close(torch.cat([tokens, temporal], -2), context[:, i], atol=3e-5, rtol=3e-5)
    model.task_context.freeze_task(stream)  # handover snapshot still works (zeros)
    config = dict(CFG, **context_policy_options(model),
                  pool_out_dim=1024, frozen_vision_omitted=True)
    assert config['task_context_strip_tokens']
    path = tmp_path / 'baseline.pt'
    torch.save(dict(config=config, model_state_dict={k: v for k, v in model.state_dict().items()
                                                     if not k.startswith('vision_encoder.')}), path)
    loaded, _ = load_intention_model(str(path), torch.device('cpu'))
    assert loaded.task_context_strip_tokens and loaded.intention_head.strip_task_context
    torch.testing.assert_close(loaded.context_sequence(p, c, s, lengths, t), context)


def test_aci_masks_stripped_slots_so_their_values_cannot_matter(monkeypatch, bundle):
    torch.manual_seed(0)
    model = stripped_model(monkeypatch, bundle)
    head = model.intention_head
    batch = 2
    visual = torch.randn(batch, 1, head.visual_dim)
    states = torch.randn(batch, 1, head.state_dim)
    payload = torch.randn(batch, head.context_count, head.context_dim)
    cond = head._build_per_step_cond(visual, states, payload)
    assert cond[0, 0, -head.context_count:].tolist() == [0.] * 5 + [1.]
    noisy = payload.clone()
    noisy[:, :5] = 100 * torch.randn_like(noisy[:, :5])
    x = torch.randn(batch, head.chunk_size, head.action_dim)
    t_emb = torch.randn(batch, head.time_dim)
    # Make the attention read non-trivial: zero-initialized outputs would hide leaks.
    for module in head.unet.aci_attention.values():
        torch.nn.init.normal_(module.output.weight)
    torch.nn.init.normal_(head.unet.output_proj.weight)  # zero-initialized too
    assert head.unet(x, cond, t_emb).abs().sum() > 0
    torch.testing.assert_close(head.unet(x, cond, t_emb),
                               head.unet(x, head._build_per_step_cond(visual, states, noisy), t_emb))
    changed = payload.clone()
    changed[:, 5] = torch.randn_like(changed[:, 5])  # LayerNorm ignores constant shifts
    assert not torch.allclose(head.unet(x, cond, t_emb),
                              head.unet(x, head._build_per_step_cond(visual, states, changed), t_emb))


@pytest.mark.parametrize('kind', ['diffusion', 'flow_matching'])
def test_training_updates_temporal_encoder_but_not_observer_or_stripped_slots(monkeypatch, bundle, kind):
    from training.train_intention import train_v4_epoch, validate
    torch.set_num_threads(2)
    model = stripped_model(monkeypatch, bundle, head_type=kind, head_d_model=32)
    frozen = {k: v.detach().clone() for k, v in model.task_context.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=kind, skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    batch = dict(frames_segment=torch.randn(2, 9, 257, 768), states_segment=torch.randn(2, 9, 7),
                 actions_segment=torch.rand(2, 9, 7), segment_len=torch.tensor([9, 7]),
                 observation_timesteps=torch.arange(9.).expand(2, -1), texts=['a', 'b'])
    for _ in range(3):  # ACI attention outputs start at zero; context gradients appear after a step
        loss, _ = train_v4_epoch(model, [batch], optimizer, device=torch.device('cpu'), args=args)
        assert 0 < loss < float('inf')
    assert model.policy_temporal_encoder.blocks[0].in_proj.weight.grad.abs().sum() > 0
    slot_grad = model.intention_head.unet.context_slot.weight.grad
    assert slot_grad[:5].abs().sum() == 0 and slot_grad[5].abs().sum() > 0
    for key, value in frozen.items():
        torch.testing.assert_close(model.task_context.state_dict()[key], value, rtol=0, atol=0)
    val_loss, _, _ = validate(model, [batch], torch.device('cpu'), args)
    assert 0 < val_loss < float('inf')


@pytest.mark.parametrize('overrides', [dict(task_context_fusion='additive', policy_temporal_mamba=False),
                                       dict(task_context_trainable=True),
                                       # bc_memory must not use temporal-keyed memory: there is no temporal stream.
                                       dict(policy_temporal_mamba=False, use_memory_bank=True, memory_mode='episodic',
                                            memory_consolidation_key='temporal', memory_temporal_cognitive=True)])
def test_invalid_stripped_configurations_are_rejected(monkeypatch, bundle, overrides):
    with pytest.raises(ValueError):
        stripped_model(monkeypatch, bundle, **overrides)


def test_cli_accepts_baselines_only_with_the_temporal_mamba():
    from scripts.run_intention_ablation import parse_args
    common = ['--output', 'unused', '--task-context-checkpoint', 'observer.pt',
              '--task-context-split-manifest', 'split.json', '--task-context-fusion', 'aci',
              '--temporal-sampling', 'episode', '--head-type', 'diffusion', '--gripper-state-source', 'causal']
    args = parse_args(common + ['--variants', 'context_no_memory', 'context_memory', 'baseline_no_memory',
                                'baseline_memory', '--policy-temporal-mamba'])
    assert args.variants[-2:] == ['baseline_no_memory', 'baseline_memory']
    with pytest.raises(SystemExit):
        parse_args(common + ['--variants', 'baseline_no_memory'])


def bc_model(monkeypatch, bundle, **overrides):
    return stripped_model(monkeypatch, bundle, **dict(dict(policy_temporal_mamba=False), **overrides))


@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_bc_has_no_context_and_its_output_ignores_the_payload(monkeypatch, bundle, backbone):
    torch.manual_seed(0)
    model = bc_model(monkeypatch, bundle, action_backbone=backbone, head_d_model=32, transformer_heads=4)
    assert model.policy_temporal_encoder is None
    _, p, c, s, lengths, t = inputs()
    context = model.context_sequence(p, c, s, lengths, t)
    assert context.shape[-2] == 5 and context.abs().sum() == 0  # 4 task + 1 execution slot, all zero
    head = model.intention_head
    assert head.context_count == 5 and head.temporal_tokens == 0
    visual = torch.randn(2, 1, head.visual_dim)
    states = torch.randn(2, 1, head.state_dim)
    cond = head._build_per_step_cond(visual, states, torch.randn(2, 5, head.context_dim))
    assert cond[..., -5:].abs().sum() == 0  # nothing present
    for module in head.unet.modules():  # make every zero-initialized output non-trivial
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            torch.nn.init.normal_(module.weight, std=.2)
    x = torch.randn(2, head.chunk_size, head.action_dim)
    t_emb = torch.randn(2, head.time_dim)
    out = head.unet(x, cond, t_emb)
    assert torch.isfinite(out).all() and out.abs().sum() > 0
    other = head._build_per_step_cond(visual, states, 100 * torch.randn(2, 5, head.context_dim))
    torch.testing.assert_close(head.unet(x, other, t_emb), out)


def test_all_masked_context_attention_is_exactly_zero_with_finite_gradients():
    from models.context_aci_head import ActionContextAttention
    torch.manual_seed(0)
    layer = ActionContextAttention(8, 16)
    torch.nn.init.normal_(layer.output.weight)
    torch.nn.init.normal_(layer.output.bias)
    x = torch.randn(2, 8, 6, requires_grad=True)
    key, value = torch.randn(2, 4, 3, 4, requires_grad=True), torch.randn(2, 4, 3, 4, requires_grad=True)
    mask = torch.tensor([[False] * 3, [True, False, False]])[:, None, None]
    y = layer(x, key, value, mask)
    torch.testing.assert_close(y[0], x[0])           # fully masked row: no update at all
    assert not torch.allclose(y[1], x[1])           # partially masked row still reads
    y.square().sum().backward()
    assert all(torch.isfinite(g).all() for g in (x.grad, key.grad, value.grad))
    assert key.grad[0].abs().sum() == 0 and value.grad[0].abs().sum() == 0


@pytest.mark.parametrize('kind', ['diffusion', 'flow_matching'])
@pytest.mark.parametrize('backbone', ['unet', 'transformer'])
def test_bc_trains_with_finite_gradients_and_no_context_gradient(monkeypatch, bundle, kind, backbone):
    from training.train_intention import train_v4_epoch, validate
    torch.set_num_threads(2)
    model = bc_model(monkeypatch, bundle, head_type=kind, head_d_model=32, action_backbone=backbone,
                     transformer_heads=4)
    frozen = {k: v.detach().clone() for k, v in model.task_context.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=kind, skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    batch = dict(frames_segment=torch.randn(2, 9, 257, 768), states_segment=torch.randn(2, 9, 7),
                 actions_segment=torch.rand(2, 9, 7), segment_len=torch.tensor([9, 7]),
                 observation_timesteps=torch.arange(9.).expand(2, -1), texts=['a', 'b'])
    for _ in range(3):
        loss, _ = train_v4_epoch(model, [batch], optimizer, device=torch.device('cpu'), args=args)
        assert 0 < loss < float('inf')
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    unet = model.intention_head.unet
    context_params = ([unet.context_slot.weight, unet.context_projection.weight] if backbone == 'unet'
                      else [unet.slot.weight])
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in context_params)
    for key, value in frozen.items():
        torch.testing.assert_close(model.task_context.state_dict()[key], value, rtol=0, atol=0)
    val_loss, _, _ = validate(model, [batch], torch.device('cpu'), args)
    assert 0 < val_loss < float('inf')


def test_bc_reloads_from_its_saved_config(monkeypatch, bundle, tmp_path):
    from data.task_context_policy_dataset import context_policy_options
    from eval.eval_intention import load_intention_model
    model = bc_model(monkeypatch, bundle, use_memory_bank=True, memory_mode='episodic')
    config = dict(CFG, **context_policy_options(model), use_memory_bank=True, memory_mode='episodic',
                  pool_out_dim=1024, frozen_vision_omitted=True)
    assert config['task_context_strip_tokens'] and not config['policy_temporal_mamba']
    assert config['memory_consolidation_key'] == 'perceptual'
    path = tmp_path / 'bc.pt'
    torch.save(dict(config=config, model_state_dict={k: v for k, v in model.state_dict().items()
                                                     if not k.startswith('vision_encoder.')}), path)
    loaded, _ = load_intention_model(str(path), torch.device('cpu'))
    assert loaded.policy_temporal_encoder is None and loaded.intention_head.context_count == 5
    assert loaded.memory_module is not None


def test_cli_runs_the_full_ladder_in_one_run_and_bc_memory_falls_back_to_perceptual_keys():
    from scripts.run_intention_ablation import parse_args
    common = ['--output', 'unused', '--task-context-checkpoint', 'observer.pt',
              '--task-context-split-manifest', 'split.json', '--task-context-fusion', 'aci',
              '--temporal-sampling', 'episode', '--head-type', 'diffusion', '--gripper-state-source', 'causal']
    ladder = ['context_no_memory', 'context_memory', 'baseline_no_memory', 'baseline_memory',
              'bc_no_memory', 'bc_memory']
    args = parse_args(common + ['--variants', *ladder, '--policy-temporal-mamba', '--memory-mode', 'episodic',
                                '--memory-temporal-cognitive', '--memory-consolidation-key', 'temporal'])
    assert args.variants == ladder
    assert parse_args(common + ['--variants', 'bc_no_memory', 'bc_memory']).variants == ['bc_no_memory', 'bc_memory']
    with pytest.raises(SystemExit):
        parse_args([a if a != 'aci' else 'additive' for a in common] + ['--variants', 'bc_no_memory'])
