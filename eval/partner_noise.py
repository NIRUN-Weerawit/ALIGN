"""Controlled imprecision for the partner (X-VLA) in handover and switching evaluations.

Models an inaccurate human partner: every partner command is an absolute world-frame OSC
goal ``[x, y, z, rx, ry, rz, gripper]`` (axis-angle rotation), and the executed goal is offset
by a slowly varying error. Position and rotation offsets each follow a stationary AR(1)
process::

    o_0 ~ N(0, std^2),   o_t = rho * o_{t-1} + sqrt(1 - rho^2) * N(0, std^2)

so ``std`` is the marginal per-axis error at every step and ``rho`` sets how long an error
persists (at 20 Hz, rho = 0.95 gives a ~1 s time constant). The gripper is never perturbed.

The offset sequence is drawn once per (seed, episode) for the whole step budget and indexed
by simulator step, so handover and switching rollouts of the same episode and seed see the
identical perturbation at every step where the partner acts.
"""
import hashlib
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PartnerNoiseConfig:
    pos_std: float = 0.0  # metres, marginal per-axis std of the position-goal offset
    rot_std: float = 0.0  # radians, marginal per-axis std of the rotation-offset vector
    rho: float = 0.95     # per-step AR(1) correlation

    def __post_init__(self):
        if self.pos_std < 0 or self.rot_std < 0:
            raise ValueError('Partner noise std must be nonnegative')
        if not 0 <= self.rho < 1:
            raise ValueError('Partner noise rho must be in [0, 1)')

    @property
    def enabled(self):
        return self.pos_std > 0 or self.rot_std > 0

    def as_dict(self):
        return asdict(self)


def partner_noise_seed(base_seed, episode_key):
    """Stable per-episode seed, independent of episode order and of the policy's RNG streams."""
    digest = hashlib.sha256(f'partner_noise|{int(base_seed)}|{episode_key}'.encode()).digest()
    return int.from_bytes(digest[:8], 'little')


def partner_noise_offsets(config: PartnerNoiseConfig, n_steps: int, seed: int) -> np.ndarray:
    """(n_steps, 6) offsets: columns 0-2 position (m), 3-5 rotation vector (rad)."""
    if n_steps < 1:
        raise ValueError('n_steps must be positive')
    rng = np.random.default_rng(seed)
    std = np.r_[np.full(3, config.pos_std), np.full(3, config.rot_std)]
    innovations = rng.standard_normal((n_steps, 6)) * std
    out = np.empty((n_steps, 6))
    out[0] = innovations[0]
    scale = np.sqrt(1 - config.rho ** 2)
    for t in range(1, n_steps):
        out[t] = config.rho * out[t - 1] + scale * innovations[t]
    return out


def apply_partner_noise(action: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Offset an absolute OSC goal: translate the position, pre-rotate the orientation (world frame)."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape[0] < 6:
        raise ValueError('Expected an absolute OSC goal [x, y, z, rx, ry, rz, ...]')
    out = action.copy()
    out[:3] = action[:3] + offset[:3]
    if np.any(offset[3:6]):
        out[3:6] = (Rotation.from_rotvec(offset[3:6]) * Rotation.from_rotvec(action[3:6])).as_rotvec()
    return out
