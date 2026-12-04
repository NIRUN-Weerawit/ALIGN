import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eval.partner_noise import (PartnerNoiseConfig, apply_partner_noise, partner_noise_offsets,
                                partner_noise_seed)


def test_disabled_by_default_and_validates():
    assert not PartnerNoiseConfig().enabled
    assert PartnerNoiseConfig(pos_std=.01).enabled and PartnerNoiseConfig(rot_std=.05).enabled
    for bad in (dict(pos_std=-1), dict(rot_std=-.1), dict(rho=1.0), dict(rho=-.1)):
        with pytest.raises(ValueError):
            PartnerNoiseConfig(**bad)


def test_offsets_are_stationary_with_requested_std_and_correlation():
    cfg = PartnerNoiseConfig(pos_std=.02, rot_std=.1, rho=.9)
    x = np.stack([partner_noise_offsets(cfg, 300, s) for s in range(200)])  # (200, 300, 6)
    assert x.shape == (200, 300, 6)
    for t in (0, 150, 299):  # marginal std holds at every step
        np.testing.assert_allclose(x[:, t, :3].std(), .02, rtol=.08)
        np.testing.assert_allclose(x[:, t, 3:].std(), .1, rtol=.08)
    lag1 = np.mean([np.corrcoef(x[:, t, 0], x[:, t + 1, 0])[0, 1] for t in range(0, 299, 10)])
    assert abs(lag1 - .9) < .03


def test_offsets_deterministic_per_episode_seed():
    cfg = PartnerNoiseConfig(pos_std=.01)
    a = partner_noise_offsets(cfg, 50, partner_noise_seed(42, 'ep_000001'))
    b = partner_noise_offsets(cfg, 50, partner_noise_seed(42, 'ep_000001'))
    c = partner_noise_offsets(cfg, 50, partner_noise_seed(42, 'ep_000002'))
    d = partner_noise_offsets(cfg, 50, partner_noise_seed(43, 'ep_000001'))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c) and not np.allclose(a, d)
    np.testing.assert_array_equal(a[:, 3:], 0)  # no rotation noise requested
    # A longer step budget extends, not changes, the same sequence.
    np.testing.assert_array_equal(partner_noise_offsets(cfg, 80, partner_noise_seed(42, 'ep_000001'))[:50], a)


def test_apply_offsets_position_and_rotation_but_not_gripper():
    goal = np.array([.1, -.2, 1.0, *Rotation.from_euler('xyz', [3.0, .1, -.2]).as_rotvec(), 1.0], np.float32)
    offset = np.array([.01, -.02, .03, 0, 0, .2])
    out = apply_partner_noise(goal, offset)
    np.testing.assert_allclose(out[:3], goal[:3] + offset[:3], atol=1e-6)
    assert out[6] == goal[6]
    expected = Rotation.from_rotvec(offset[3:]) * Rotation.from_rotvec(goal[3:6])
    assert (Rotation.from_rotvec(out[3:6]) * expected.inv()).magnitude() < 1e-5
    assert np.isclose((Rotation.from_rotvec(out[3:6]) * Rotation.from_rotvec(goal[3:6]).inv()).magnitude(), .2,
                      atol=1e-5)
    np.testing.assert_array_equal(apply_partner_noise(goal, np.zeros(6)), goal)
    with pytest.raises(ValueError):
        apply_partner_noise(np.zeros(3), offset)
