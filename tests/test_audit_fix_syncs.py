"""Host-device sync removal in the V4 T-loop and diffusion heads keeps results exact."""
import warnings
from types import SimpleNamespace

import pytest
import torch

from models.intention_head import DiffusionPolicyHead, FlowMatchingPolicyHead, _valid_loss_samples
from tests.test_task_context_policy import FakeVision

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
DEVICES = ['cpu', pytest.param('cuda', marks=cuda)]


def head(cls, device, **kwargs):
    torch.manual_seed(0)
    return cls(cond_dim=6, action_dim=7, hidden_dim=16, time_dim=8, chunk_size=4, **kwargs).to(device)


def count_syncs(fn):
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('warn')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = fn()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    return result, sum('synchroniz' in str(w.message) for w in caught)


@pytest.mark.parametrize('device', DEVICES)
def test_valid_loss_samples_match_boolean_indexing_for_host_and_device_masks(device):
    target, cond = torch.randn(5, 4, 7, device=device), torch.randn(5, 1, 6, device=device)
    mask = torch.tensor([True, False, True, True, False])
    for sample_mask in (mask, mask.to(device), mask.int()):
        kept_target, kept_cond, index = _valid_loss_samples(target, cond, sample_mask)
        assert torch.equal(kept_target, target[mask.to(device)]) and torch.equal(kept_cond, cond[mask.to(device)])
        assert index.device == target.device and index.tolist() == [0, 2, 3]
    assert _valid_loss_samples(target, cond, None) == (target, cond, None)
    with pytest.raises(ValueError, match='at least one'):
        _valid_loss_samples(target, cond, torch.zeros(5, dtype=torch.bool))
    with pytest.raises(ValueError, match='shape'):
        _valid_loss_samples(target, cond, torch.ones(4, dtype=torch.bool))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('cls', [DiffusionPolicyHead, FlowMatchingPolicyHead])
@pytest.mark.parametrize('visual', [False, True])
def test_host_mask_loss_and_gradients_equal_device_mask_and_explicit_subset(device, cls, visual):
    model = head(cls, device)
    if visual:
        model.unet.configure_visual_context(4, 1)
        model.to(device)
    target, cond = torch.randn(5, 4, 7, device=device), torch.randn(5, 1, 6, device=device)
    context = torch.randn(5, 4, 4, device=device) if visual else None
    mask = torch.tensor([True, False, True, True, False])
    weights = torch.tensor([1., 1, 1, 1, 1, 1, 1.5], device=device)
    results = []
    for kind in ('host', 'device', 'subset'):
        model.zero_grad()
        torch.manual_seed(3)
        if kind == 'subset':
            keep = mask.to(device)
            loss = model.loss(target[keep], cond[keep], dim_weights=weights,
                              **({'visual_context': context[keep]} if visual else {}))
        else:
            loss = model.loss(target, cond, dim_weights=weights, sample_mask=mask if kind == 'host' else mask.to(device),
                              **({'visual_context': context} if visual else {}))
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
    for loss, grads in results[1:]:
        assert torch.equal(loss, results[0][0])
        assert len(grads) == len(results[0][1]) and all(torch.equal(a, b) for a, b in zip(grads, results[0][1]))


def reference_bounds(alpha):
    return int(torch.where(alpha > 1e-8)[0][-1]), 1 if float(alpha[0]) == 1.0 else 0


@pytest.mark.parametrize('device', DEVICES)
def test_schedule_bounds_cache_follows_buffer_replacement_and_in_place_updates(device):
    model = head(DiffusionPolicyHead, device, num_train_timesteps=20, num_inference_steps=5)
    assert model._schedule_bounds() == reference_bounds(model.alpha_bar) == (20, 1)
    # Legacy checkpoint: zero-signal terminal endpoint, noisy index 0, different length.
    legacy = {k: v.cpu() for k, v in model.state_dict().items()}
    alpha = torch.linspace(.99, 0., 13)
    legacy['alpha_bar'], legacy['sigma'] = alpha, (1 - alpha).sqrt()
    model.load_state_dict(legacy)
    assert model._schedule_bounds() == reference_bounds(model.alpha_bar) == (11, 0)
    with torch.no_grad():
        model.alpha_bar[-2] = 0.
    assert model._schedule_bounds() == reference_bounds(model.alpha_bar) == (10, 0)
    model.to('cpu')
    assert model._schedule_bounds() == (10, 0)
    with torch.inference_mode():
        assert head(DiffusionPolicyHead, 'cpu', num_train_timesteps=20)._schedule_bounds() == (20, 1)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('clip', [False, True])
def test_ddim_sample_with_host_schedule_indices_matches_tensor_indexed_reference(device, clip):
    model = head(DiffusionPolicyHead, device, num_train_timesteps=30, num_inference_steps=6, clip_denoised=clip).eval()
    cond = torch.randn(3, 1, 6, device=device)
    torch.manual_seed(5)
    actual = model.sample(cond)
    torch.manual_seed(5)
    timesteps = model.sampling_timesteps()
    x = torch.randn(3, 4, 7, device=device)
    with torch.no_grad():
        for j, index in enumerate(timesteps):  # The previous tensor-indexed loop.
            eps = model.predict_noise(x, index.expand(3), cond.float()).float()
            alpha = model.alpha_bar[index].float()
            previous = model.alpha_bar[timesteps[j + 1]].float() if j + 1 < len(timesteps) else alpha.new_tensor(1.)
            x0 = (x - model.sigma[index].float() * eps) / alpha.sqrt()
            if clip:
                x0 = x0.clamp(-1., 1.)
                x0[..., 6] = x0[..., 6].clamp(0., 1.)
                eps = (x - alpha.sqrt() * x0) / model.sigma[index].float().clamp_min(1e-12)
            x = previous.sqrt() * x0 + (1. - previous).sqrt() * eps
    assert torch.equal(actual, x)


@cuda
@pytest.mark.parametrize('cls', [DiffusionPolicyHead, FlowMatchingPolicyHead])
def test_host_masked_head_loss_does_not_synchronize(cls):
    model = head(cls, 'cuda')
    target, cond = torch.randn(5, 4, 7, device='cuda'), torch.randn(5, 1, 6, device='cuda')
    mask = torch.tensor([True, False, True, True, False])
    model.loss(target, cond, sample_mask=mask)  # Warm the schedule cache and allocators.
    _, host = count_syncs(lambda: model.loss(target, cond, sample_mask=mask))
    _, device = count_syncs(lambda: model.loss(target, cond, sample_mask=mask.cuda()))
    assert host == 0 and device > 0  # A device mask still costs its nonzero() read.


def test_host_scalars_return_exact_item_values_and_keep_host_entries():
    from training.train_intention import _host_scalars
    values = [torch.tensor(1 / 3), 0.0, torch.tensor(2 / 7, dtype=torch.bfloat16), torch.tensor(float('nan'))]
    expected = [float(values[0].item()), 0.0, float(values[2].item())]
    actual = _host_scalars(values)
    assert actual[:3] == expected and all(type(v) is float for v in actual) and actual[3] != actual[3]
    assert _host_scalars([0.0, 1.5]) == [0.0, 1.5]


def make_model(monkeypatch, device, head_type):
    import models.align_intention as module
    monkeypatch.setattr(module, 'VisionEncoder', FakeVision)
    torch.manual_seed(0)
    model = module.ALIGNIntentionModel(state_dim=8, mamba_output_dim=0, num_cameras=1, compressed_dim=4,
        action_dim=7, chunk_size=4, history_size=1, head_d_model=8, head_type=head_type,
        diffusion_loss_repeats=1, use_memory_bank=True, memory_bank_len=3).to(device)
    model._build_head_and_bank(1024)
    return model.to(device)


def make_batch(steps, seed=1):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(2, steps, generator=g) < .6
    mask[:, 0] = False
    return dict(frames_segment=torch.randn(2, steps, 257, 768, generator=g),
                states_segment=torch.randn(2, steps, 7, generator=g) * .1,
                actions_segment=torch.rand(2, steps, 7, generator=g), segment_len=torch.tensor([steps, steps - 2]),
                observation_timesteps=torch.arange(float(steps)).expand(2, -1).contiguous(),
                loss_anchor_mask=mask, texts=['a', 'b'])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('head_type', ['diffusion', 'flow_matching'])
@pytest.mark.parametrize('batched', [False, True])
def test_sparse_memory_epoch_and_validation_run_with_device_timestamps(monkeypatch, device, head_type, batched):
    from training.train_intention import train_v4_epoch, validate
    model = make_model(monkeypatch, torch.device(device), head_type)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=head_type, grad_clip=1.,
                           skip_nan=not batched, no_sample_during_train=batched, head_window_batch_size=3 if batched else 1,
                           gripper_loss_weight=2.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, action = train_v4_epoch(model, [make_batch(9), make_batch(11, 2)], optimizer, torch.device(device), args)
    assert type(loss) is float and 0 < loss < float('inf') and type(action) is float
    assert (action == 0.) == batched
    val_loss, _, metrics = validate(model, [make_batch(9, 3)], torch.device(device), args)
    assert 0 < val_loss < float('inf') and metrics['gripper_genuine_batches'] > 0


@cuda
@pytest.mark.parametrize('head_type', ['diffusion', 'flow_matching'])
def test_train_and_validation_syncs_do_not_grow_with_supervised_windows(monkeypatch, head_type):
    """Per-window timestamps, masks, scalars and schedule lookups stay on the GPU."""
    from training.train_intention import train_v4_epoch, validate
    device = torch.device('cuda')
    model = make_model(monkeypatch, device, head_type)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=head_type, grad_clip=1.,
                           skip_nan=False, no_sample_during_train=True, head_window_batch_size=1, gripper_loss_weight=2.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_v4_epoch(model, [make_batch(9)], optimizer, device, args)  # Warm caches and pinned host blocks.
    counts = {}
    for steps in (9, 25):
        batch = make_batch(steps)
        assert batch['loss_anchor_mask'].sum() > 4
        _, train = count_syncs(lambda: train_v4_epoch(model, [batch], optimizer, device, args))
        _, val = count_syncs(lambda: validate(model, [batch], device, args))
        counts[steps] = train, val
    assert counts[9] == counts[25], counts


@cuda
@pytest.mark.parametrize('head_type', ['diffusion', 'flow_matching'])
def test_train_syncs_do_not_grow_with_micro_batches(monkeypatch, head_type):
    """Per-step loss/action scalars and gripper dim weights are read back once per epoch, not per micro-batch."""
    from training.train_intention import train_v4_epoch
    device = torch.device('cuda')
    model = make_model(monkeypatch, device, head_type)
    args = SimpleNamespace(history_size=1, chunk_size=4, action_dim=7, head_type=head_type, grad_clip=1.,
                           skip_nan=False, no_sample_during_train=True, head_window_batch_size=1, gripper_loss_weight=2.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_v4_epoch(model, [make_batch(9)], optimizer, device, args)  # Warm caches and pinned host blocks.
    counts = {n: count_syncs(lambda: train_v4_epoch(model, [make_batch(9, s) for s in range(1, n + 1)], optimizer,
                                                    device, args))[1] for n in (1, 4)}
    assert counts[1] == counts[4], counts
