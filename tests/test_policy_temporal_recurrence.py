"""--policy-temporal-recurrence {mamba, none}: the recurrence ablation of the policy temporal encoder (2026-12-05).

'none' keeps the residual stack (input projection, per-layer LayerNorm, output projection) and replaces each Mamba block
by models.policy_temporal_encoder.PerFrameBlock, the Mamba block without its causal convolution and selective scan. The
token at frame t must then depend on frame t only, in training (batch forward) and in the simulator (step()).
"""
from types import SimpleNamespace

import pytest
import torch

from models.policy_temporal_encoder import PerFrameBlock, PolicyTemporalEncoder
from tests.test_policy_temporal_input import episode, make_model, stream_payloads, with_text
from tests.test_task_context_policy import bundle, FakeVision, inputs  # noqa: F401  (bundle is a fixture)


def test_per_frame_encoder_has_no_memory_and_mamba_does():
    torch.manual_seed(0)
    x = torch.randn(2, 12, 16)
    lengths = torch.tensor([12, 9])
    for recurrence, memory in (('none', False), ('mamba', True)):
        torch.manual_seed(1)
        enc = PolicyTemporalEncoder(16, 8, width=16, layers=2, recurrence=recurrence).eval()
        with torch.no_grad():
            base = enc(x, lengths)
            y = x.clone()
            y[:, :6] += torch.randn_like(y[:, :6])  # change only the first six frames
            moved = enc(y, lengths)
        assert base.shape == (2, 12, 1, 8)
        assert torch.equal(base[:, 6:], moved[:, 6:]) is (not memory), recurrence
        assert not torch.equal(base[:, :6], moved[:, :6])
    with pytest.raises(ValueError, match='recurrence'):
        PolicyTemporalEncoder(16, 8, recurrence='gru')


def test_per_frame_block_matches_mamba_size():
    from mamba_ssm import Mamba
    width = 128
    mamba = sum(p.numel() for p in Mamba(d_model=width, d_state=16, d_conv=4, expand=2).parameters())
    block = sum(p.numel() for p in PerFrameBlock(width).parameters())
    assert block == 6 * width * width
    assert abs(block - mamba) / mamba < .2


@pytest.mark.parametrize('temporal_input', ['observer_summary', 'plain'])
def test_streaming_equals_batch_for_per_frame_blocks(monkeypatch, bundle, temporal_input):
    model = with_text(make_model(monkeypatch, bundle, 'baseline', temporal_input,
                                 policy_temporal_recurrence='none')).eval()
    assert model.policy_temporal_recurrence == 'none'
    assert all(isinstance(b, PerFrameBlock) for b in model.policy_temporal_encoder.blocks)
    patches, cls, state, lengths, ticks = episode()
    with torch.no_grad():
        batch = model.context_sequence(patches, cls, state, lengths, ticks)
        payloads, stream = stream_payloads(model, patches, cls, state, 5)
    assert stream.policy_temporal.steps == 5
    for t, payload in enumerate(payloads):
        torch.testing.assert_close(payload[:, -1], batch[:, t, -1], rtol=1e-5, atol=1e-5)
    assert batch[..., -1, :].abs().sum() > 0


def test_default_is_mamba_and_other_weights_are_unchanged(monkeypatch, bundle):
    mamba = make_model(monkeypatch, bundle, 'baseline', 'observer_summary', seed=5)
    none = make_model(monkeypatch, bundle, 'baseline', 'observer_summary', seed=5, policy_temporal_recurrence='none')
    assert mamba.policy_temporal_recurrence == 'mamba'
    a, b = mamba.state_dict(), none.state_dict()
    # Everything outside the temporal encoder's blocks/norms/output draws the same values (the encoder is built in a
    # forked RNG), so the arms differ only in the temporal stack.
    for k, v in a.items():
        if not k.startswith('policy_temporal_encoder.'):
            assert torch.equal(b[k], v), k
    assert torch.equal(b['policy_temporal_encoder.input.1.weight'], a['policy_temporal_encoder.input.1.weight'])
    with pytest.raises(ValueError, match='requires the policy temporal encoder'):
        make_model(monkeypatch, bundle, 'baseline', 'observer_summary', policy_temporal_mamba=False,
                   policy_temporal_recurrence='none')


def test_training_step_reaches_per_frame_blocks(monkeypatch, bundle):
    from tests.test_context_aci_head import activate
    from training.train_intention import train_v4_epoch
    from models.align_intention import ALIGNIntentionModel
    monkeypatch.setattr('models.align_intention.VisionEncoder', FakeVision)
    torch.manual_seed(0)
    model = ALIGNIntentionModel(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, action_dim=7,
        chunk_size=4, history_size=1, head_d_model=8, head_type='diffusion', diffusion_loss_repeats=1,
        task_context_checkpoint=str(bundle), task_context_fusion='aci', task_context_fusion_dim=16,
        task_context_strip_tokens=True, policy_temporal_mamba=True, policy_temporal_width=16,
        policy_temporal_recurrence='none', use_memory_bank=False)
    model._build_head_and_bank(1024)
    activate(model.intention_head)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type='diffusion', skip_nan=False,
                           grad_clip=1., no_sample_during_train=True, head_window_batch_size=2)
    T = 9
    b = dict(frames_segment=torch.randn(2, T, 257, 768), states_segment=torch.randn(2, T, 7),
             actions_segment=torch.rand(2, T, 7), segment_len=torch.tensor([T, 7]),
             observation_timesteps=torch.arange(float(T)).expand(2, -1),
             loss_anchor_mask=torch.tensor([[False, True, False, True, False, True, False, False, False]] * 2))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    loss, _ = train_v4_epoch(model, [b], optimizer, torch.device('cpu'), args)
    assert 0 < loss < float('inf')
    assert model.policy_temporal_encoder.blocks[0].in_proj.weight.grad.abs().sum() > 0


def test_checkpoint_round_trip_and_warm_start_guard(monkeypatch, bundle, tmp_path):
    from data.task_context_policy_dataset import check_policy_temporal_input_match, context_policy_options
    from eval.eval_intention import load_intention_model
    model = make_model(monkeypatch, bundle, 'baseline', 'plain', policy_temporal_recurrence='none')
    options = context_policy_options(model)
    assert options['policy_temporal_recurrence'] == 'none' and options['policy_temporal_input'] == 'plain'
    cfg = dict(state_dim=8, mamba_output_dim=16, num_cameras=1, compressed_dim=4, action_dim=7, chunk_size=4,
               history_size=1, head_d_model=32, transformer_heads=4, head_type='diffusion', use_memory_bank=False,
               memory_bank_len=3, pool_out_dim=1024, frozen_vision_omitted=True, **options)
    path = tmp_path / 'none.pt'
    torch.save(dict(config=cfg, model_state_dict={k: v for k, v in model.state_dict().items()
                                                  if not k.startswith('vision_encoder.')}), path)
    restored, _ = load_intention_model(str(path), torch.device('cpu'))
    assert restored.policy_temporal_recurrence == 'none'
    assert isinstance(restored.policy_temporal_encoder.blocks[0], PerFrameBlock)
    torch.testing.assert_close(restored.policy_temporal_encoder.blocks[0].out_proj.weight,
                               model.policy_temporal_encoder.blocks[0].out_proj.weight)
    mamba = make_model(monkeypatch, bundle, 'baseline', 'plain')
    with pytest.raises(ValueError, match='recurrence'):
        check_policy_temporal_input_match(mamba, cfg)
    check_policy_temporal_input_match(model, cfg)


def test_cli_validation():
    from scripts.run_intention_ablation import parse_args
    base = ['--output', 'unused', '--variants', 'baseline_no_memory', '--task-context-checkpoint', 'observer.pt',
            '--task-context-split-manifest', 'manifest.json', '--task-context-fusion', 'aci',
            '--temporal-sampling', 'episode', '--policy-temporal-recurrence', 'none']
    assert parse_args(base + ['--policy-temporal-mamba']).policy_temporal_recurrence == 'none'
    assert parse_args(base[:-2] + ['--policy-temporal-mamba']).policy_temporal_recurrence == 'mamba'
    with pytest.raises(SystemExit):
        parse_args(base)  # no policy temporal encoder


# --------------------------------------------------------------------------
# --policy-temporal-time off: no elapsed-time clock in the temporal input
# --------------------------------------------------------------------------
@pytest.mark.parametrize('temporal_input', ['observer_summary', 'plain'])
@pytest.mark.parametrize('recurrence', ['none', 'mamba'])
def test_without_clock_the_token_ignores_elapsed_time(monkeypatch, bundle, temporal_input, recurrence):
    patches, cls, state, lengths, ticks = episode()
    shifted = ticks + 37.
    for time_on in (True, False):
        model = make_model(monkeypatch, bundle, 'baseline', temporal_input, policy_temporal_recurrence=recurrence,
                           policy_temporal_time=time_on).eval()
        with torch.no_grad():
            a = model.context_sequence(patches, cls, state, lengths, ticks)[..., -1, :]
            b = model.context_sequence(patches, cls, state, lengths, shifted)[..., -1, :]
        assert torch.equal(a, b) is (not time_on), (temporal_input, recurrence, time_on)
        assert a.abs().sum() > 0


@pytest.mark.parametrize('temporal_input', ['observer_summary', 'plain'])
def test_without_clock_streaming_equals_batch(monkeypatch, bundle, temporal_input):
    model = with_text(make_model(monkeypatch, bundle, 'baseline', temporal_input, policy_temporal_recurrence='none',
                                 policy_temporal_time=False)).eval()
    patches, cls, state, lengths, ticks = episode()
    with torch.no_grad():
        batch = model.context_sequence(patches, cls, state, lengths, ticks)
        payloads, _ = stream_payloads(model, patches, cls, state, 5)
    for t, payload in enumerate(payloads):
        torch.testing.assert_close(payload[:, -1], batch[:, t, -1], rtol=1e-5, atol=1e-5)
    # The observer slots and its streamed summary keep real time: only the temporal input loses the clock.
    from models.align_intention import ALIGNIntentionModel  # noqa: F401
    if temporal_input == 'observer_summary':
        _, stream = stream_payloads(model, patches, cls, state, 3)
        assert not torch.equal(stream.last_summary, model.policy_temporal_frame(stream))


def test_clock_option_is_saved_and_validated(monkeypatch, bundle):
    from data.task_context_policy_dataset import context_policy_options
    from scripts.run_intention_ablation import parse_args
    model = make_model(monkeypatch, bundle, 'baseline', 'plain', policy_temporal_time=False)
    assert context_policy_options(model)['policy_temporal_time'] is False
    assert context_policy_options(make_model(monkeypatch, bundle, 'baseline', 'plain'))['policy_temporal_time'] is True
    base = ['--output', 'unused', '--variants', 'baseline_no_memory', '--task-context-checkpoint', 'observer.pt',
            '--task-context-split-manifest', 'manifest.json', '--task-context-fusion', 'aci',
            '--temporal-sampling', 'episode', '--policy-temporal-time', 'off']
    assert parse_args(base + ['--policy-temporal-mamba']).policy_temporal_time == 'off'
    with pytest.raises(SystemExit):
        parse_args(base)
