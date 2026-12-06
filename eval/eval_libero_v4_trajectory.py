#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate expert-prefix handover in LIBERO with an audited saved episode split.

Saved development episodes are selected automatically. Expert replay runs
independently of video and shares its initial simulator state with the policy.
Only task completion after actual handover is attributed to the policy.
Context updates from the start. Freeze mode retains the highest-score snapshot
seen so far and replaces it only when a strictly higher decoder score arrives.
Policy and expert replay episodes end immediately on task success.

Use --preflight-only for split/input checks, --replay-only for simulator replay
validation without loading DINO, or --task-context-mode dynamic for a paired
comparison against frozen task inference. Results and action traces are written
inside --out-dir; historical checkpoint sidecars are preserved.
"""

import argparse
import hashlib
import random
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Disable cuDNN — same fix as train_intention.py
torch.backends.cudnn.enabled = False
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from data.align_dataset import ALIGNDataset, head_collate
from eval.eval_intention import load_intention_model
from eval.libero_protocol import (select_evaluation_episodes, context_handover_mode,
    reset_simulation, load_initial_sim_state, task_succeeded, assess_expert_replay)
from eval.task_estimation import TaskLabelEstimator, TaskEstimationTrace, PeakTaskSnapshot, StableTaskSnapshot, summarize_task_estimation
from eval.evaluation_summary import write_evaluation_summary, render_evaluation_summary
from eval.task_code import (TASK_CODES, DEFAULT_DONOR_MAP, LIBERO_GOAL_INSTRUCTIONS, GoalMatrix,
    load_donor_map, validate_task_code_args, apply_task_code, policy_task_texts, model_uses_task_text,
    task_code_summary, check_goal_matrix_tasks, check_goal_matrix_true_task)


SPLIT_PARTITIONS = ('train_episodes', 'development_episodes', 'confirmation_episodes')


def resolve_split_prefix(prefix, data_path):
    """'auto' derives '<data stem>__' (multi-dataset split keys); None/'' disables filtering."""
    if not prefix:
        return None
    return Path(data_path).stem + '__' if prefix == 'auto' else prefix


EPISODE_LISTS = ('val_episodes', 'train_episodes')


def _strip_split_keys(keys, prefix):
    return [key.removeprefix(prefix) for key in keys if isinstance(key, str) and key.startswith(prefix)]


def filter_split_prefix(config, prefix):
    """Keep only saved episode keys starting with prefix, with the prefix removed.

    A multi-dataset checkpoint stores keys like 'libero_goal__demo_0'; evaluating on
    one single-dataset HDF5 needs them restricted to that dataset. This applies to the
    protected task_context_split partitions and to the plain val_episodes /
    train_episodes lists (multi-dataset ablations without task context have no
    task_context_split). Returns a shallow copy and leaves config untouched; an
    empty prefix returns config itself.
    """
    if not prefix:
        return config
    updates = {}
    split = config.get('task_context_split')
    if split is not None:
        split = dict(split)
        for name in SPLIT_PARTITIONS:
            if isinstance(split.get(name), list):
                split[name] = _strip_split_keys(split[name], prefix)
        updates['task_context_split'] = split
    for name in EPISODE_LISTS:
        if isinstance(config.get(name), list):
            updates[name] = _strip_split_keys(config[name], prefix)
    return dict(config, **updates) if updates else config


def summarize_task_success(episode_results):
    """Count successful evaluated episodes per task, including zero-win tasks."""
    tasks = {}
    for episode in episode_results:
        task = episode.get("task_name", "?")
        counts = tasks.setdefault(task, {"success_count": 0, "n_episodes": 0})
        counts["n_episodes"] += 1
        counts["success_count"] += int(bool(episode.get("success", False)))
    return {
        task: dict(counts, success_rate=counts["success_count"] / counts["n_episodes"])
        for task, counts in sorted(tasks.items())
    }
from data.gripper_state import previous_gripper_commands, carry_gripper_state, executed_binary_gripper, initial_gripper_value
from eval.switching import XVLA as SWITCH_XVLA, SwitchingConfig, SwitchingController
from eval.partner_noise import PartnerNoiseConfig, apply_partner_noise, partner_noise_offsets, partner_noise_seed
from eval.expert_dataset import (ABSOLUTE_OSC, DELTA_OSC, dataset_action_space, dataset_gripper_from_simulator, osc_delta_mode,
                                 pad_expert_actions, set_osc_absolute)

# MuJoCo / LIBERO imports (optional — only needed for --use-mujoco)
try:
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero import get_libero_path
    LIBERO_AVAILABLE = True
except ImportError:
    LIBERO_AVAILABLE = False
    OffScreenRenderEnv = None
    get_libero_path = None

try:
    from scipy.spatial.transform import Rotation as _Rotation
except ImportError:
    _Rotation = None

# Optional: OpenCV for --live-view real-time display
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


def _live_view_show(frame: np.ndarray, step: int, title: str = "ALIGN Sim",
                    live_view: bool = False) -> None:
    """Display a sim frame in an OpenCV window (real-time monitor).

    Called at every sim step when --live-view is active.
    Press 'q' or ESC in the window to close it (the episode continues
    without display after that).
    """
    if not live_view or not CV2_AVAILABLE:
        return
    # Frame is (H, W, 3) uint8 RGB → convert to BGR for OpenCV
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    # Annotate step number
    cv2.putText(bgr, f"Step {step}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow(title, bgr)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):  # 'q' or ESC
        cv2.destroyWindow(title)


def _live_view_close() -> None:
    """Close any open live-view windows."""
    if CV2_AVAILABLE:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            # Headless OpenCV imports successfully but has no window backend.
            pass


# ================================================================
# Trajectory loading
# ================================================================

def episode_policy_initial_gripper(traj: Dict, configured: float) -> float:
    """Policy t = 0 previous command: the episode's measured/recorded value, else the checkpoint setting."""
    return float(traj["states"][0, 6]) if traj.get("initial_gripper_recorded") else float(configured)


def load_trajectory(h5_path: str, episode_key: str,
                     cameras: List[str]) -> Optional[Dict]:
    """Load a single episode from the HDF5.

    Returns:
        dict with keys: frames, states, actions, poses, text, cam_name
        - frames: (N, V, H, W, 3) uint8 — multi-cam
        - states: (N, 7) float32 — robot states [pos(3), axis_angle(3), gripper(1)]
        - actions: (N, 7) float32 — expert actions (pose deltas + gripper)
        - poses: (N, 6+) float32 — expert EEF poses
        - text: str — task description
    """
    with h5py.File(h5_path, "r") as h5:
        if episode_key not in h5:
            return None
        group = h5[episode_key]
        # Frames: multi-cam (N, V, H, W, 3)
        frames_group = group.get("frames", None)
        if frames_group is None:
            return None
        available = list(frames_group.keys()) if hasattr(frames_group, "keys") else []
        cam_list = [c for c in cameras if c in available]
        if not cam_list:
            cam_list = [available[0]] if available else None
            if cam_list is None:
                return None
        if len(cam_list) == 1:
            frames = frames_group[cam_list[0]][:]
        else:
            per_cam = [frames_group[c][:] for c in cam_list]
            frames = np.stack(per_cam, axis=1)  # (N, V, H, W, 3)
        # Poses (6-D) and Actions (7-D, with gripper as last column)
        poses = None
        if "poses" in group:
            poses = group["poses"][:]
        elif "noisy_poses" in group:
            poses = group["noisy_poses"][:]
        actions = group["actions"][:]  # (N, 7)
        # Build states: concat[poses, gripper] = (N, 7)
        # matches the v4 model's expected state format:
        # [pos_x, pos_y, pos_z, axis_angle_x, axis_angle_y, axis_angle_z, gripper]
        if poses is not None:
            gripper = (group["gripper"][:] if "gripper" in group else
                       previous_gripper_commands(actions, initial_gripper=float(group.attrs.get("initial_gripper", 0.0))))
            gripper = np.asarray(gripper, dtype=np.float32).reshape(-1, 1)
            states = np.concatenate([poses, gripper], axis=1).astype(np.float32)  # (N, 7)
        else:
            return None
        # Text
        text = ""
        if "texts" in group:
            try:
                text = json.loads(group["texts"][()])[0]
            except Exception:
                text = ""
        return {
            "frames": frames,
            "states": states,
            "actions": actions,
            "poses": poses,
            "text": text,
            "cam_name": cam_list[0] if len(cam_list) == 1 else cam_list,
            "initial_sim_state": (np.asarray(group['initial_sim_state'][()])
                                  if 'initial_sim_state' in group else None),
            # states[0, 6] is measured/recorded rather than the 0.0 fallback.
            "initial_gripper_recorded": "gripper" in group or "initial_gripper" in group.attrs,
        }


def list_episodes(h5_path: str) -> List[str]:
    """List all episode keys in the HDF5."""
    with h5py.File(h5_path, "r") as h5:
        return sorted([k for k in h5.keys() if k.startswith("ep_")])


# ================================================================
# Noise injection
# ================================================================

def inject_action_noise(actions: np.ndarray, std: float = 0.05,
                         rng: np.random.Generator = None) -> np.ndarray:
    """Add Gaussian noise to actions (simulating human mistakes).

    Args:
        actions: (N, 6) or (N, 7) array (last column is gripper, not noised)
        std: standard deviation of Gaussian noise
    Returns:
        (N, 6) or (N, 7) noised actions (gripper preserved)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    noised = actions.copy()
    # Only noise the first 6 dimensions (pose deltas); keep gripper
    D = min(6, actions.shape[1])
    noised[:, :D] += rng.normal(0, std, size=actions[:, :D].shape).astype(np.float32)
    return noised


# ================================================================
# Sliding-window prediction
# ================================================================

# ================================================================
# Metrics
# ================================================================
# ================================================================

def compute_metrics(predicted: np.ndarray, expert: np.ndarray,
                     noised: np.ndarray) -> Dict:
    """Compute per-dim and overall metrics.

    Args:
        predicted: (N, 6) or (N, 7) — model predictions (NaN for early steps)
        expert:    (N, 6) or (N, 7) — ground truth actions
        noised:    (N, 6) or (N, 7) — noised human actions
    Returns:
        dict with per-dim and overall metrics
    """
    # Use only first 6 dims (pose deltas); gripper has its own metric
    D = min(6, predicted.shape[1], expert.shape[1], noised.shape[1])
    # Filter to valid (non-NaN) steps
    valid = ~np.isnan(predicted[:, :D]).any(axis=1)
    p = predicted[valid, :D]
    e = expert[valid, :D]
    n = noised[valid, :D]
    if len(p) == 0:
        return {}

    # Per-dim
    diff_pred = p - e
    diff_noised = n - e
    per_dim_mse = (diff_pred ** 2).mean(axis=0).tolist()
    per_dim_mae = np.abs(diff_pred).mean(axis=0).tolist()
    per_dim_rmse = np.sqrt(per_dim_mse).tolist()
    noised_per_dim_mse = (diff_noised ** 2).mean(axis=0).tolist()

    # Overall
    overall_mse = float(np.mean(per_dim_mse))
    overall_mae = float(np.mean(per_dim_mae))
    noised_overall_mse = float(np.mean(noised_per_dim_mse))

    # Step-1 alignment
    cos = np.sum(p * e, axis=1) / (
        np.linalg.norm(p, axis=1) * np.linalg.norm(e, axis=1) + 1e-8
    )
    step1_cos = float(np.mean(cos))

    # Error reduction: how much does the model improve over noised?
    error_reduction = 1.0 - (overall_mse / max(noised_overall_mse, 1e-8))

    metrics = {
        "n_valid_steps": int(len(p)),
        "overall_mse": overall_mse,
        "overall_mae": overall_mae,
        "noised_overall_mse": noised_overall_mse,
        "error_reduction": error_reduction,
        "per_dim_mse": per_dim_mse,
        "per_dim_mae": per_dim_mae,
        "per_dim_rmse": per_dim_rmse,
        "noised_per_dim_mse": noised_per_dim_mse,
        "step1_cos": step1_cos,
    }

    # Gripper accuracy (if actions have 7 dims)
    if expert.shape[1] >= 7 and predicted.shape[1] >= 7:
        g_expert = expert[valid, 6] > 0
        g_pred = predicted[valid, 6] > 0
        g_noised = noised[valid, 6] > 0
        gripper_acc = float((g_pred == g_expert).mean())
        noised_gripper_acc = float((g_noised == g_expert).mean())
        metrics["gripper_acc"] = gripper_acc
        metrics["noised_gripper_acc"] = noised_gripper_acc

    return metrics


# ================================================================
# Plotting
# ================================================================

def plot_trajectory(episode_key: str, expert: np.ndarray,
                     noised: np.ndarray, predicted: np.ndarray,
                     out_dir: str):
    """Plot predicted vs. expert vs. noised actions over time."""
    os.makedirs(out_dir, exist_ok=True)
    valid = ~np.isnan(predicted).any(axis=1)
    t = np.arange(len(expert))
    t_valid = t[valid]

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    dim_names = ["x", "y", "z", "roll", "pitch", "yaw"]
    for i, ax in enumerate(axes.flat):
        ax.plot(t, expert[:, i], label="Expert", color="C1", linestyle="--", alpha=0.7)
        ax.plot(t, noised[:, i], label="Noised (human)", color="C2", alpha=0.5)
        ax.plot(t_valid, predicted[valid, i], label="V3 prediction", color="C0")
        ax.set_ylabel(dim_names[i])
        ax.legend(loc="upper right", fontsize=8)
    axes[2, 0].set_xlabel("timestep")
    axes[2, 1].set_xlabel("timestep")
    fig.suptitle(f"Episode {episode_key} — V3 action prediction")
    fig.tight_layout()
    fname = f"{episode_key.replace('/', '_')}_traj.png"
    out_path = os.path.join(out_dir, fname)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ================================================================
# MuJoCo helpers
# ================================================================

def episode_random_seed(base_seed,episode_key):
    """Keep each episode's sampler/scene RNG independent of list order."""
    offset=int.from_bytes(hashlib.sha256(str(episode_key).encode()).digest()[:4],'little')
    return (int(base_seed)+offset) % (2**31)


def seed_episode(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


from eval.libero_state import quat_to_axisangle


def get_sim_frame(env, key: str = "agentview_image",
                  render_size: int = 256,
                  flip_vertical: bool = True,
                  flip_horizontal: bool = False) -> np.ndarray:
    """Render a single frame from the MuJoCo sim via observation dict.

    LIBERO with use_camera_obs=True puts frames in obs as
    obs["agentview_image"] and obs["robot0_eye_in_hand_image"].

    Args:
        env: LIBERO env
        key: which camera key to use (image/agentview_image/wrist_image/...)
        render_size: not used (kept for compat)
        flip_vertical: if True, np.flipud() the frame (default True,
            matches the old eval_libero_trajectory.py convention)
        flip_horizontal: if True, np.fliplr() the frame (default False)

    Returns (H, W, 3) uint8.
    """
    # Map sim key names
    sim_key_map = {
        "image": "agentview_image",
        "agentview_image": "agentview_image",
        "wrist_image": "robot0_eye_in_hand_image",
        "robot0_eye_in_hand_image": "robot0_eye_in_hand_image",
    }
    sim_key = sim_key_map.get(key, key)
    # Get observation
    try:
        obs = env.env._get_observations() if hasattr(env, "env") else env._get_observations()
    except Exception as error:
        raise RuntimeError(f'Cannot obtain simulator camera {sim_key}') from error
    else:
        img = obs.get(sim_key)
        if img is None:
            raise ValueError(f'Simulator observation is missing required camera {sim_key}')
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        if img.ndim == 4:
            img = img[0]  # remove batch dim
        img = img.astype(np.uint8)
    # Apply orientation flip (match old eval_libero_trajectory.py)
    if flip_vertical:
        img = np.flipud(img).copy()
    if flip_horizontal:
        img = np.fliplr(img).copy()
    return img


def get_sim_eef_pose(obs: dict, rotation_convention: str = "libero") -> np.ndarray:
    """Get current EEF pose from sim observation.

    Returns (6,) array: [x, y, z, rx, ry, rz] in world frame.
    """
    pos = obs['robot0_eef_pos']
    quat = obs['robot0_eef_quat']  # (x,y,z,w)
    if isinstance(pos, torch.Tensor):
        pos = pos.cpu().numpy()
    if isinstance(quat, torch.Tensor):
        quat = quat.cpu().numpy()
    if not np.isfinite(pos).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError('Simulator EEF observation must contain a finite pose and valid quaternion')
    aa = quat_to_axisangle(quat,rotation_convention)
    return np.concatenate([pos, aa]).astype(np.float32)


def get_bddl_path(suite_name: str, task_name: str) -> str:
    """Get path to BDDL file for LIBERO task.

    Searches the BDDL directory for a file whose name contains the
    sanitized task name. This handles scene prefixes like
    KITCHEN_SCENE3_ or LIVING_ROOM_SCENE5_ that LIBERO prepends.
    """
    if get_libero_path is None:
        raise ImportError("libero not installed")
    # LIBERO task names are like "pick up the black bowl..."
    # BDDL files use lowercase with underscores only.
    safe_name = "".join(
        c if c.isalnum() else "_" for c in task_name.lower()
    ).strip("_")
    bddl_dir = os.path.join(get_libero_path("bddl_files"), suite_name)
    if not os.path.isdir(bddl_dir):
        return os.path.join(bddl_dir, f"{safe_name}.bddl")
    # Search for a file containing the task name (handles scene prefixes)
    for fname in os.listdir(bddl_dir):
        if safe_name in fname and fname.endswith(".bddl"):
            return os.path.join(bddl_dir, fname)
    return os.path.join(bddl_dir, f"{safe_name}.bddl")


# Map of LIBERO suite name to task names
LIBERO_SUITE_TASKS = {
    "libero_spatial": [],
    "libero_object": [],
    "libero_goal": [],
    "libero_10": [],
    "libero_90": [],
}


def _try_load_libero_task_list(suite_name: str) -> List[str]:
    """Try to load the task list for a LIBERO suite.

    Falls back to empty list if libero_task_map can't be loaded.
    """
    if suite_name in LIBERO_SUITE_TASKS and LIBERO_SUITE_TASKS[suite_name]:
        return LIBERO_SUITE_TASKS[suite_name]
    try:
        import importlib.util as _util
        import os as _os
        libero_dir = _os.path.dirname(__import__("libero").__file__)
        bench_file = _os.path.join(libero_dir, "libero", "benchmark",
                                    "libero_suite_task_map.py")
        if not _os.path.exists(bench_file):
            return []
        spec = _util.spec_from_file_location("_libero_task_map", bench_file)
        mod = _util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "libero_task_map") and suite_name in mod.libero_task_map:
            LIBERO_SUITE_TASKS[suite_name] = mod.libero_task_map[suite_name]
            return LIBERO_SUITE_TASKS[suite_name]
    except Exception:
        pass
    return []


def run_replay_in_sim(
    env,
    expert_actions: np.ndarray,
    expert_poses: Optional[np.ndarray] = None,
    max_steps: int = 200,
    render_size: int = 256,
    use_camera: str = "agentview_image",
    flip_vertical: bool = True,
    flip_horizontal: bool = False,
    live_view: bool = False,
    rotation_convention: str = "libero",
    initial_sim_state=None,
    record_frames: bool = True,
    expert_action_space: str = DELTA_OSC,
) -> Dict:
    """Replay dataset's expert actions in MuJoCo sim. Record frames.

    Absolute-OSC expert datasets (eval/expert_dataset.py) are replayed with the
    absolute controller; the controller returns to delta mode afterwards.

    This shows what the sim looks like if you apply the expert actions
    from the dataset. The sim state is reset, then each step applies
    the expert action (with gripper sign).

    Returns:
        dict with:
          - frames: list of (H, W, 3) uint8 sim frames (agentview)
          - sim_positions: (T, 6) array of EEF poses
          - errors: (T,) EEF position error vs dataset expert (if poses given)
          - n_steps: number of steps run
    """
    obs = reset_simulation(env, initial_sim_state)
    # Reset rebuilds robosuite controllers, so select the mode afterwards.
    absolute_expert = expert_action_space == ABSOLUTE_OSC
    if absolute_expert:
        set_osc_absolute(env, True)
    frames = []
    sim_positions = []
    errors = []
    success = task_succeeded(env, False, 0.)

    # Pad expert_actions to (N, 7) if needed
    n_actions = len(expert_actions)
    actions = expert_actions[:max_steps].copy()
    if actions.shape[1] < 7:
        # Pad with zero gripper
        pad = np.zeros((actions.shape[0], 7 - actions.shape[1]), dtype=actions.dtype)
        actions = np.concatenate([actions, pad], axis=1)
    # Hold the final gripper command and pose (zero delta or repeated absolute goal).
    actions = pad_expert_actions(actions, max_steps, expert_action_space)

    first_success_step = -1 if success else None
    for step in range(0 if success else max_steps):
        # Get current frame BEFORE step
        frame = (get_sim_frame(env, key=use_camera, render_size=render_size,
                                flip_vertical=flip_vertical,
                                flip_horizontal=flip_horizontal) if record_frames or live_view else None)
        
        if frame is not None and frame.size > 0:
            frames.append(frame.copy())
        if live_view:
            _live_view_show(frame, step, title="ALIGN Replay (expert)", live_view=live_view)
        sim_eef = get_sim_eef_pose(obs,rotation_convention)
        sim_positions.append(sim_eef)
        # Dataset poses are observations BEFORE actions[step], not after them.
        if expert_poses is not None and step < len(expert_poses):
            errors.append(float(np.linalg.norm(sim_eef[:3] - expert_poses[step, :3])))
        # Step sim with expert action
        action = actions[step].copy()
        # Clamp gripper to {-1, +1}
        if action.shape[0] >= 7:
            _, action[6] = executed_binary_gripper(action[6])
        obs, reward, done, info = env.step(action)
        success = task_succeeded(env, done, reward)
        if success:
            first_success_step = step
        # Get sim_eef AFTER step
        sim_eef_after = get_sim_eef_pose(obs,rotation_convention)
        sim_positions[-1] = sim_eef_after
        if success:
            break
    if absolute_expert:
        set_osc_absolute(env, False)

    return {
        "frames": frames,
        "expert_actions": actions[:len(sim_positions)],
        "sim_positions": np.asarray(sim_positions,dtype=np.float32).reshape(-1,6),
        "errors": np.array(errors),
        "n_steps": len(sim_positions),
        "success": success,
        "first_success_step": first_success_step,
        "termination_reason": 'task_success' if success else 'max_steps',
    }


def _predict_action_chunk(model, z_v_pooled_seq, z_s_seq, h_for_head, text_emb=None):
    """Produce an action chunk using the API required by the configured head.

    Diffusion and flow-matching heads are generative: their forward method only
    builds the conditioning tensor, so both must use ``sample_actions``.
    Deterministic heads directly return actions through ``predict_actions``.
    """
    if model.head_type in ("diffusion", "flow_matching"):
        if text_emb is not None:
            return model.sample_actions(z_v_pooled_seq, z_s_seq, h_for_head, text_emb=text_emb)
        return model.sample_actions(z_v_pooled_seq, z_s_seq, h_for_head)
    return model.predict_actions(z_v_pooled_seq, z_s_seq, h_for_head)


def run_model_in_sim(
    env,
    model: torch.nn.Module,
    device: torch.device,
    expert_actions: np.ndarray,
    expert_poses: Optional[np.ndarray] = None,
    chunk_size: int = 5,
    max_steps: int = 200,
    alpha: float = 1.0,
    action_scale: float = 1.0,
    switch_at: float = 0.5,
    render_size: int = 256,
    use_camera: str = "agentview_image",
    flip_vertical: bool = True,
    flip_horizontal: bool = False,
    noise_std: float = 0.0,
    action_horizon: int = 1,
    ensemble: str = "none",
    ensemble_decay: float = 0.9,
    debug: bool = False,
    timing_log: Optional[List[Dict]] = None,
    live_view: bool = False,
    initial_gripper: float = 0.0,
    observer_initial_gripper: Optional[float] = None,
    rotation_convention: str = "libero",
    task_text: Optional[str] = None,
    task_context_mode: str = "auto",
    initial_sim_state=None,
    record_frames: bool = True,
    task_estimator=None,
    actual_task_name: Optional[str] = None,
    task_context_oracle=None,
    expert_action_space: str = DELTA_OSC,
    switching=None,
    partner_offsets: Optional[np.ndarray] = None,
    goal_monitor=None,
) -> Dict:
    """Run V4 model in MuJoCo sim. Record frames.

    ``goal_monitor`` (an ``eval.task_code.GoalMatrix``) evaluates every task's goal at reset
    and after every executed step; it never changes the rollout.

    With ``switching`` (an ``eval.switching.SwitchingController``), live X-VLA
    and the model alternate control instead of a dataset prefix: X-VLA turns use
    the absolute controller, model turns the delta controller, and the task
    context is snapshotted/resumed at each handover (see eval/switching.py).

    With an absolute-OSC expert dataset, expert steps use the absolute
    controller and the controller switches to delta mode at the handover.

    If `timing_log` is provided, each step appends a dict with per-step
    timing information (used by tools/measure_action_horizon_speed.py
    to compare horizons). Each entry has:
      - step: int (env step index)
      - model_called: bool (whether the model was inferred this step)
      - step_ms: float (wall-clock time for this env step)
      - inference_ms: float (model forward+sample time, 0 if not called)

    Note: `step_ms` includes rendering, sim step, etc. `inference_ms`
    measures only the model forward pass.

    Ensemble modes:
      - "none"   (default): keep only the first `action_horizon` actions
                 of each chunk; execute them sequentially.
      - "uniform": keep all `chunk_size` predictions of each chunk; at
                 each env step, average all predictions whose target
                 step equals the current step. With action_horizon=H
                 and chunk_size=K, the average ensemble size is K/H.
      - "decay":  like "uniform" but weights decay with source age:
                 weight = ensemble_decay ** (current_call_index -
                 source_call_index). Newer predictions dominate.

    Phase 1 (steps < switch_at * original demonstration length):
      Expert controls 100%. Model runs in background to build
      Mamba state, memory bank, and intent tokens.

    Phase 2 (steps >= switch_at * original demonstration length):
      Model controls 100%. Uses accumulated context to continue
      the task autonomously.

    At each step:
      1. Render sim frame
      2. Build K-window of past (frames, states) from sim
      3. Run V4 model -> a_model (when buffer is empty / horizon reached)
      4. Apply: action = expert (phase 1) or a_model (phase 2)
      5. Step sim
      6. Compute EEF position error vs dataset expert (if poses given)

    Returns:
        dict with:
          - frames: list of (H, W, 3) uint8 sim frames
          - sim_positions: (T, 6) array of EEF poses
          - errors: (T,) EEF position error vs dataset expert (if poses given)
          - stored_actions: (T, 6) array of model predictions
          - n_steps: number of steps run
          - switch_step: int -- step at which model took over
    """
    # Pad expert_actions to (N, 7) for the "noised human" baseline (alpha-blend)
    if not 0 <= switch_at <= 1 or max_steps < 1 or not len(expert_actions):
        raise ValueError('Expected nonempty actions, max_steps > 0 and switch_at in [0,1]')
    n_actions = len(expert_actions)
    actions = expert_actions[:max_steps].copy()
    if actions.shape[1] < 7:
        pad = np.zeros((actions.shape[0], 7 - actions.shape[1]), dtype=actions.dtype)
        actions = np.concatenate([actions, pad], axis=1)
    ep_len = n_actions
    # Expert-only tail holds position and the last gripper command.
    actions = pad_expert_actions(actions, max_steps, expert_action_space)
    obs = reset_simulation(env, initial_sim_state)
    frames = []
    sim_positions = []
    errors = []
    stored_actions = []
    executed_actions = []
    step_actor = []      # 'xvla'/'align' under switching, else 'expert'/'policy'
    absolute_rows = []   # executed row is an absolute OSC goal (not a delta)
    partner_offset_rows = []  # partner-noise offsets actually applied (partner steps only)
    episode_success = task_succeeded(env, False, 0.)
    success_before_handover = episode_success
    success_after_handover = False
    first_success_step = -1 if episode_success else None
    if goal_monitor is not None:
        goal_monitor.reset(env)  # binds to this scene (fails loudly) and records step -1
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    text_emb = None
    if (getattr(model, "text_condition", None) is not None or getattr(model,"task_context_bag_text",False)):
        if not task_text:
            raise ValueError("Text-conditioned checkpoint requires a task instruction")
        with torch.no_grad():
            text_emb = model.encode_task_text([task_text])

    # Reset memory bank at start of episode
    if getattr(model, 'use_memory_bank', False) and model.memory_module is not None:
        model.memory_module.reset(batch_size=1, device=device)

    from models.intention_stream import IntentionStream
    observation_history = getattr(model, "history_size", chunk_size)
    intention_stream = (IntentionStream(model, getattr(model, "history_size", chunk_size))
                        if getattr(model, "intention_encoder", None) is not None or
                           getattr(model, 'task_context', None) is not None or
                           (getattr(model,"use_memory_bank",False) and getattr(model,"memory_mode","legacy")=="episodic") or
                           getattr(model, "head_history_mode", "mean") == "full" else None)

    # State buffer (K-window) — each entry is a (7,) state vector
    pose_buffer = []
    # Frame buffer (K-window) — each entry is (V, H, W, 3) uint8, V = num cameras
    frame_buffer = []

    def _normalize_frame(f):
        """Make sure frame is (H, W, 3) uint8."""
        if f is None:
            return None
        if f.ndim == 4:
            f = f[0]
        return f.astype(np.uint8)

    def _render_all_cameras():
        """Render all cameras and return (V, H, W, 3) uint8 stack."""
        per_cam = []
        for camera_view in use_camera:
            f = _normalize_frame(get_sim_frame(env, key=camera_view,
                                              render_size=render_size,
                                              flip_vertical=flip_vertical,
                                              flip_horizontal=flip_horizontal))
            per_cam.append(f)
        return np.stack(per_cam, axis=0)  # (V, H, W, 3)

    # Get initial sim state to populate buffer
    init_eef = get_sim_eef_pose(obs,rotation_convention)
    init_state = np.concatenate([init_eef, [initial_gripper]]).astype(np.float32)  # (7,)
    last_state = init_state.copy()
    init_frame_stack = _render_all_cameras()  # (V, H, W, 3)

    # Pad initial buffers with K copies of the initial state/frame
    for k in range(observation_history):
        pose_buffer.append(init_state.copy())
        frame_buffer.append(init_frame_stack.copy())

    n_steps = max_steps
    if switching is not None:
        # Handover steps are decided online by the turn controller.
        # A task-context policy, or a pure current-observation policy (no context, intent,
        # memory or history stream: nothing to snapshot, it simply acts on its turns).
        if (getattr(model, 'task_context', None) is None) != (intention_stream is None):
            raise ValueError('Switching evaluation requires a task-context policy or a pure '
                             'current-observation policy without an intention stream')
        if task_context_mode not in ('handover', 'dynamic') or \
                (task_context_mode == 'dynamic') != (switching.config.context == 'dynamic'):
            raise ValueError('Switching uses --task-context-mode handover (refresh/fixed snapshots) '
                             'or dynamic (switching context dynamic)')
        if task_estimator is not None or task_context_oracle is not None:
            raise ValueError('Switching evaluation does not support task estimators or oracle context')
        switch_step = None
        resolved_context_mode = task_context_mode
        absolute_expert = False
        set_osc_absolute(env, True)  # turn 1 is X-VLA (native absolute OSC)
    else:
        switch_step = max_steps if switch_at == 1 else int(ep_len * switch_at)
        if 0 < switch_at < 1 and switch_step >= max_steps:
            raise ValueError('max_steps ends before requested handover')
        resolved_context_mode = context_handover_mode(task_context_mode, switch_step, switch_at == 1)
        # Reset rebuilt the controller in delta mode; absolute experts need absolute
        # control until the handover step switches it back.
        absolute_expert = expert_action_space == ABSOLUTE_OSC and switch_step > 0
        if absolute_expert:
            set_osc_absolute(env, True)
    if task_context_oracle is not None and (resolved_context_mode != 'handover' or task_estimator is None
            or getattr(model,'task_context',None) is None):
        raise ValueError('Oracle context requires a context policy, estimator, and explicit handover snapshot')
    peak_snapshot = None
    if getattr(model,'task_context',None) is not None and resolved_context_mode in ('freeze', 'stable'):
        if task_estimator is None:
            raise ValueError('Stable/highest-score selection requires --task-estimator; use handover for the legacy snapshot or dynamic for continuing tokens')
        peak_snapshot = (StableTaskSnapshot if resolved_context_mode == 'stable' else PeakTaskSnapshot)(task_estimator)
    task_trace = None
    if task_estimator is not None:
        if getattr(model,'task_context',None) is None or intention_stream is None:
            raise ValueError('Task-label estimation requires a task-context policy')
        task_trace = TaskEstimationTrace(task_estimator,actual_task_name,switch_step,n_actions,
            context_intervention=task_context_oracle.info if task_context_oracle is not None else None)

    # Validate action_horizon: must be at least 1 (always re-infer) and at most
    # chunk_size (use the whole chunk before re-inferring).
    if action_horizon < 1:
        raise ValueError(
            f"action_horizon must be >= 1 (got {action_horizon})"
        )
    if action_horizon > chunk_size:
        raise ValueError(
            f"action_horizon ({action_horizon}) cannot exceed chunk_size "
            f"({chunk_size}); the model only outputs chunk_size actions per "
            f"call."
        )

    # Validate ensemble mode.
    if ensemble not in ("none", "uniform", "decay"):
        raise ValueError(
            f"ensemble must be one of 'none', 'uniform', 'decay' "
            f"(got {ensemble!r})"
        )
    if not (0.0 < ensemble_decay <= 1.0):
        raise ValueError(
            f"ensemble_decay must be in (0, 1] (got {ensemble_decay})"
        )

    # Buffer of overlapping predictions. Each entry is
    # (target_step, weight, action_vector).
    # - ensemble="none":   only push the first `action_horizon` entries
    #   from each chunk; pop them in FIFO order at execution time.
    # - ensemble="uniform" / "decay": push all `chunk_size` entries
    #   from each chunk; at execution time, weighted-average all
    #   entries whose `target_step == step`.
    pending_actions: List[Tuple[int, float, np.ndarray]] = []

    # Tracks the chronological index of each model call (for "decay" mode).
    n_model_calls_so_far: int = 0
    # Maps each entry's source call index (so we can decay its weight).
    pending_source_call_idx: List[int] = []
    switching_expert_success = False

    for step in range(0 if episode_success else n_steps):
        step_t0 = time.perf_counter()  # wall-clock for the entire env step
        inference_ms = 0.0             # model forward time (0 if not called)
        # 1. Render current sim frame BEFORE step
        current_frame_stack = _render_all_cameras()  # (V, H, W, 3)
        # Record the first camera's view for video output
        if record_frames:
            frames.append(current_frame_stack[0].copy())
        _live_view_show(current_frame_stack[0], step, title="ALIGN Model Rollout", live_view=live_view)

        sim_eef = get_sim_eef_pose(obs,rotation_convention)
        sim_positions.append(sim_eef)
        if expert_poses is not None and step < len(expert_poses):
            errors.append(float(np.linalg.norm(sim_eef[:3] - expert_poses[step, :3])))

        # 2. Update sliding windows: pop oldest, push newest
        sim_state = carry_gripper_state(last_state, sim_eef)
        pose_buffer.append(sim_state)
        pose_buffer.pop(0)
        frame_buffer.append(current_frame_stack)
        frame_buffer.pop(0)

        # 3. Build K-window tensors
        if intention_stream is not None:
            f_t = torch.from_numpy(current_frame_stack).unsqueeze(0).to(device)
            s_t = torch.from_numpy(sim_state).float().unsqueeze(0).to(device)
        else:
            win_states = np.stack(pose_buffer, axis=0).astype(np.float32)
            win_frames = np.stack(frame_buffer, axis=0)
            f_t = torch.from_numpy(win_frames).unsqueeze(0).to(device)
            s_t = torch.from_numpy(win_states).float().unsqueeze(0).to(device)

        # 4. Run V4 model every `action_horizon` steps, OR when the buffer is
        # empty (whichever comes first). With ensemble="none", the buffer
        # drains after H steps, so this is equivalent to "every H steps".
        # With ensemble="uniform" / "decay", the buffer keeps K predictions
        # around for ensembling; we still call the model every H steps.
        model_inferred_this_step = False
        transition = switching.begin_step(step, obs, env) if switching is not None else None
        if switching is not None:
            context_handover = transition == 'to_align'
            expert_acting = switching.actor == SWITCH_XVLA
        else:
            context_handover = getattr(model, 'task_context', None) is not None and step == switch_step
            expert_acting = step < switch_step
        if context_handover:
            # Replan at authority transfer; queued human-phase predictions must
            # not become the first autonomous action. Preserve all observed state.
            pending_actions.clear()
            pending_source_call_idx.clear()
        should_infer = (
            step % action_horizon == 0  # every action_horizon steps
            or not pending_actions      # buffer drained (only happens in "none")
        )
        stream_out = None
        if intention_stream is not None:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                                     enabled=device.type == "cuda"):
                with sdpa_kernel(backends=[SDPBackend.MATH]):
                    observer_state = {}
                    if (intention_stream.timestep == 0 and getattr(model, 'task_context', None) is not None
                            and observer_initial_gripper is not None and observer_initial_gripper != initial_gripper):
                        # Frozen observer keeps its training-time t = 0 gripper; the policy reads initial_gripper.
                        observer_state['observer_state'] = s_t.clone()
                        observer_state['observer_state'][:, 6] = observer_initial_gripper
                    stream_out = intention_stream.observe(
                        f_t, s_t, produce_intent=should_infer,
                        store_memory=not should_infer and peak_snapshot is None, **observer_state,
                    )
            selection = None
            if peak_snapshot is not None:
                selected,selection = peak_snapshot.observe(step,intention_stream.cache.last_task)
                if selection['updated']:
                    intention_stream.freeze_task()
                    pending_actions.clear()
                    pending_source_call_idx.clear()
                    should_infer = True
                # Apply the selected task to this observation, not the next one.
                stream_out['intent_emb'] = torch.cat([selected,stream_out['intent_emb'][:,selected.shape[1]:]],dim=1)
                bank = getattr(model,'memory_module',None)
                if not should_infer and bank is not None and hasattr(bank,'observe_only'):
                    cognitive = (model.memory_cognitive_input(stream_out.get('intent_emb'))
                                 if hasattr(model, 'memory_cognitive_input') else None)
                    bank.observe_only(stream_out['z_v_pooled_seq'][:,-1],stream_out['z_s_seq'][:,-1],cognitive,
                        observed_mask=stream_out['observed_mask'],timestamp=stream_out['timestamp'])
            if switching is not None and switching.config.context != 'dynamic':
                if transition == 'to_align' and (switching.turn_index == 2 or switching.config.context == 'refresh'):
                    intention_stream.freeze_task()  # turn 2; and turn 4 when refreshing
                elif transition == 'to_xvla' and switching.config.context == 'refresh':
                    intention_stream.resume_human()  # task inference sees X-VLA's return move
            elif context_handover and resolved_context_mode == 'handover':
                intention_stream.freeze_task()
            if task_context_oracle is not None and step >= switch_step:
                selected = task_context_oracle.observe(step,switch_step,intention_stream.cache.last_task)
                # Only replace task tokens. Recurrence, live execution, visual
                # features, and model parameters remain on their normal path.
                intention_stream.cache.task_snapshot = selected
                stream_out['intent_emb'] = torch.cat([selected,stream_out['intent_emb'][:,selected.shape[1]:]],dim=1)
            if task_trace is not None:
                # Read the continuing estimate separately from a possible actor
                # snapshot. Explicit oracle runs mark privileged GT selection.
                inferred = intention_stream.cache.last_task
                used = stream_out['intent_emb'][:,:task_estimator.token_shape[0]]
                task_trace.observe(step,inferred,used,execution_token=stream_out['intent_emb'][:,task_estimator.token_shape[0]:task_estimator.token_shape[0]+1],
                                   snapshot_selection=selection)
        if should_infer:
            if hasattr(model, "predict_sim_action_chunk"):
                a_model_full = model.predict_sim_action_chunk(obs, task_text=task_text, env=env)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=device.type == "cuda"):
                        with sdpa_kernel(backends=[SDPBackend.MATH]):
                            out = stream_out if stream_out is not None else model(f_t, s_t)
                            intent_emb = out.get("intent_emb", None)
                            # Use the same memory contract as training, including
                            # perceptual/state retrieval without intention tokens.
                            memory_context = {key: out[key] for key in ("observed_mask", "timestamp")
                                              if key in out}
                            visual, states, intent = model.condition_actions(
                                out["z_v_pooled_seq"], out["z_s_seq"], intent_emb,
                                **memory_context,
                            )
                            a_model_full = _predict_action_chunk(
                                model, visual, states, intent, text_emb=text_emb,
                            )
            inference_t1 = time.perf_counter()

            # Record this model call's index for "decay" mode weighting.
            source_call_idx = n_model_calls_so_far
            n_model_calls_so_far += 1

            # The chunk has shape (1, chunk_size, A). Decide how many
            # predictions to push onto the buffer based on the ensemble mode.
            chunk_np = a_model_full[0, :chunk_size, :].float().cpu().numpy()  # (K, A)
            if ensemble == "none":
                # Original horizon-only behavior: the first action is
                # consumed immediately, the next `action_horizon - 1` are
                # pushed to the queue in FIFO order.
                for k in range(1, action_horizon):
                    target = step + k
                    weight = 1.0  # unused in "none" mode but kept for API consistency
                    pending_actions.append((target, weight, chunk_np[k]))
                    pending_source_call_idx.append(source_call_idx)
                # Take action for this step now.
                a_model = chunk_np[0]
            else:
                # "uniform" or "decay": push all chunk_size predictions
                # (with weights); averaging happens at execution time below.
                for k in range(chunk_size):
                    target = step + k
                    if ensemble == "uniform":
                        weight = 1.0
                    else:  # "decay"
                        # Weight decays with age from this call. The current
                        # call has age 0 (weight 1.0); future calls will decay
                        # this entry's weight as they accumulate. The actual
                        # decay is applied at execution time when we know
                        # the current call index.
                        weight = 1.0
                    pending_actions.append((target, weight, chunk_np[k]))
                    pending_source_call_idx.append(source_call_idx)
                # a_model is computed by the ensemble-averaging block below,
                # which averages all entries whose target_step == step.
                a_model = None
            model_inferred_this_step = True
            inference_ms = (inference_t1 - step_t0) * 1000.0
        else:
            # Buffer has entries from a previous model call.
            if ensemble == "none":
                # FIFO pop the front (the next-step action).
                a_model = pending_actions.pop(0)[2]
                pending_source_call_idx.pop(0)
            else:
                # Ensemble averaging happens below; placeholder.
                a_model = None

        # Ensemble averaging for non-"none" modes. Find all entries in the
        # buffer whose target_step == step, weight them (with optional
        # age-based decay), and average to produce a_model.
        if ensemble != "none" and pending_actions:
            matching = [
                (w, a, sc) for (t, w, a), sc in zip(pending_actions, pending_source_call_idx)
                if t == step
            ]
            if matching:
                # Apply decay only in "decay" mode; "uniform" uses raw weights.
                current_call_idx = n_model_calls_so_far
                if ensemble == "decay":
                    weights_arr = np.array([
                        w * (ensemble_decay ** (current_call_idx - sc))
                        for w, _, sc in matching
                    ])
                else:  # "uniform"
                    weights_arr = np.array([w for w, _, _ in matching])
                actions_arr = np.array([a for _, a, _ in matching])  # (E, A)
                weights_arr /= weights_arr.sum()
                a_model = (weights_arr[:, None] * actions_arr).sum(axis=0)
            else:
                # No matching entries — shouldn't happen with ensemble != "none"
                # if K >= H. Fall back to a zero action.
                action_dim = (
                    getattr(getattr(model, "intention_head", None), "action_dim", None)
                    or 7  # default for LIBERO
                )
                a_model = np.zeros(action_dim, dtype=np.float32)

        # Buffer pruning (only for ensemble != "none"): drop entries with
        # target_step <= step (already used) and entries older than the chunk
        # window (target_step > step + chunk_size, which means no future step
        # can ever match them again).
        if ensemble != "none":
            new_pending = []
            new_sources = []
            for (t, w, a), sc in zip(pending_actions, pending_source_call_idx):
                if t > step and t <= step + chunk_size:
                    new_pending.append((t, w, a))
                    new_sources.append(sc)
            pending_actions = new_pending
            pending_source_call_idx = new_sources

        if debug and model_inferred_this_step:
            print(f"Step {step}: model re-inferred (buffer size: {len(pending_actions)})")

        # Native policy chunks may contain absolute goals. Convert only when
        # executing, using the current pose even when reusing a queued chunk.
        if absolute_expert and step == switch_step:
            # Handover: the policy acts through the delta controller from this step.
            set_osc_absolute(env, False)
        if transition in ('to_align', 'to_xvla'):
            set_osc_absolute(env, transition == 'to_xvla')
        if hasattr(model, "to_libero_action"):
            if absolute_expert and step < switch_step:
                # Conversion targets the delta controller the policy uses after handover.
                with osc_delta_mode(env):
                    a_model = model.to_libero_action(a_model, obs, env)
            else:
                a_model = model.to_libero_action(a_model, obs, env)
        # 5. Build the final action
        a_model_scaled = a_model.copy()
        a_model_scaled[:6] *= action_scale

        if switching is not None and expert_acting:
            # Live X-VLA: absolute world-frame goal; gripper to dataset convention
            # so the shared conversion below yields the same simulator command.
            final_action = switching.xvla_action().copy()
            final_action[6] = dataset_gripper_from_simulator(final_action[6])
        elif expert_acting:
            # Phase 1: expert controls, model observes
            final_action = actions[step].copy()
            # Simulate human mistake / teleop noise on the expert action.
            # Only noise the first 6 dimensions (pose deltas); keep gripper intact.
            if noise_std > 0.0 and final_action.shape[0] >= 6:
                final_action[:6] += np.random.normal(
                    0.0, noise_std, size=6
                ).astype(np.float32)
        else:
            # Phase 2: model controls
            final_action = a_model_scaled.copy()
        if partner_offsets is not None and expert_acting:
            # Imprecise partner (eval/partner_noise.py): offset its absolute world-frame goal.
            if not (switching is not None or absolute_expert):
                raise RuntimeError('Partner noise needs absolute-OSC partner commands')
            final_action = apply_partner_noise(final_action, partner_offsets[step])
            partner_offset_rows.append(partner_offsets[step])
        
        # Carry the executed command in dataset/model units into the next state.
        # Simulator polarity conversion below must not overwrite this value.
        if final_action.shape[0] < 7:
            final_action = np.pad(final_action, (0, 7 - final_action.shape[0]))
            final_action[6] = last_state[6]
        command, simulator_command = executed_binary_gripper(final_action[6])
        last_state = sim_state.copy()
        last_state[6] = command
        final_action[6] = simulator_command


        if debug:
            print(f"Step {step}: phase={'expert' if expert_acting else 'model'} "
                  f"action={a_model}")

        stored_actions.append(a_model_scaled.copy())
        executed_actions.append(final_action.copy())
        step_actor.append(switching.actor if switching is not None else ('expert' if expert_acting else 'policy'))
        absolute_rows.append(bool(expert_acting and (switching is not None or absolute_expert)))

        # 6. Step sim
        obs, reward, done, info = env.step(final_action)
        if switching is not None:
            switching.end_step(step, final_action[6])
        succeeded = task_succeeded(env, done, reward)
        if goal_monitor is not None:
            goal_monitor.observe(step)
        if succeeded:
            if first_success_step is None:
                first_success_step = step
            episode_success = True
            if switching is not None:
                # Credit only the controller that was acting when the task completed.
                if expert_acting:
                    switching_expert_success = True
                if switching.first_handover is None:
                    success_before_handover = True
                elif not expert_acting:
                    success_after_handover = True
            elif step < switch_step:
                success_before_handover = True
            else:
                success_after_handover = True
        sim_eef_after = get_sim_eef_pose(obs,rotation_convention)
        sim_positions[-1] = sim_eef_after

        # Timing log: record per-step wall-clock and inference time so the
        # caller can compute env-step latency vs amortized model latency.
        if timing_log is not None:
            step_dt = (time.perf_counter() - step_t0) * 1000.0
            timing_log.append({
                "step": step,
                "model_called": model_inferred_this_step,
                "step_ms": step_dt,
                "inference_ms": inference_ms,
            })

        if succeeded:
            break

    switching_summary = None
    if switching is not None:
        switching_summary = switching.summary(len(sim_positions), first_success_step)
        switching_summary['xvla_completed_task'] = switching_expert_success
        switch_step = switching.first_handover if switching.first_handover is not None else len(sim_positions)
    return {
        "switching": switching_summary,
        "frames": frames,
        "sim_positions": np.asarray(sim_positions,dtype=np.float32).reshape(-1,6),
        "errors": np.array(errors),
        "stored_actions": np.array(stored_actions) if stored_actions else np.zeros((0, 7)),
        "n_steps": len(sim_positions),
        "switch_step": switch_step,
        "task_context_mode": resolved_context_mode if getattr(model, 'task_context', None) is not None else None,
        "task_context_selection": (task_context_oracle.summary() if task_context_oracle is not None else
                                   peak_snapshot.summary() if peak_snapshot is not None else None),
        "termination_reason": 'task_success' if episode_success else 'max_steps',
        "episode_success": episode_success,
        "success_before_handover": success_before_handover,
        "success_after_handover": success_after_handover,
        "first_success_step": first_success_step,
        "policy_eligible": (switch_step < max_steps and not success_before_handover
                            and (switching is None or switching.first_handover is not None)),
        "executed_actions": np.asarray(executed_actions,dtype=np.float32).reshape(-1,7),
        "step_actor": np.asarray(step_actor, dtype='U6'),
        "absolute_rows": np.asarray(absolute_rows, dtype=bool),
        "partner_noise": (None if partner_offsets is None else dict(
            partner_steps=len(partner_offset_rows),
            rms_position_m=float(np.sqrt(np.mean(np.square(np.asarray(partner_offset_rows)[:, :3]))))
            if partner_offset_rows else 0.0,
            rms_rotation_rad=float(np.sqrt(np.mean(np.square(np.asarray(partner_offset_rows)[:, 3:6]))))
            if partner_offset_rows else 0.0)),
        "action_magnitude_model": float(np.mean(np.linalg.norm(
            np.array(stored_actions)[:min(n_actions, max_steps), :6], axis=1
        ))) if stored_actions else 0.0,
        # Absolute expert rows are world poses, not commands comparable with the policy's deltas.
        "action_magnitude_dataset": (None if expert_action_space == ABSOLUTE_OSC else float(np.mean(np.linalg.norm(
            actions[:min(n_actions, max_steps), :6], axis=1
        )))),
        "success": success_after_handover and not success_before_handover,
        "task_estimation": task_trace.summary() if task_trace is not None else None,
        "task_estimation_trace": task_trace,
        "goal_first_step": goal_monitor.result() if goal_monitor is not None else None,
    }


def _error_after_handover(errors, switch_step, switching):
    """Policy-only tracking error: under switching, only ALIGN-turn steps count."""
    errors = np.asarray(errors)
    if switching is None:
        return float(np.mean(errors[switch_step:])) if len(errors) > switch_step else None
    steps = [s for t in switching['turns'] if t['actor'] == 'align'
             for s in range(t['start'], min(t['end'], len(errors)))]
    return float(np.mean(errors[steps])) if steps else None


def summarize_switching(rows):
    """Turn outcomes across switching episodes (policy success is ALIGN-turn completion)."""
    rows = [r for r in rows if r.get('switching')]
    count = lambda predicate: sum(bool(predicate(r)) for r in rows)
    turn = lambda r, i: r['switching']['turns'][i] if len(r['switching']['turns']) > i else None
    first_end = {}
    for r in rows:
        first = turn(r, 0)
        if first is not None:
            first_end[first['reason']] = first_end.get(first['reason'], 0) + 1
    return dict(
        episodes=len(rows),
        first_turn_end_reasons=first_end,
        align_grasp_completed=count(lambda r: r['switching']['align_grasp_completed']),
        reached_final_align_turn=count(lambda r: r['switching']['reached_final_align_turn']),
        align_success=count(lambda r: r['success']),
        xvla_turn_success=count(lambda r: r['switching'].get('xvla_completed_task')),
        success_by_turn={str(t): count(lambda r, t=t: r['switching']['success_turn'] == t) for t in (1, 2, 3, 4)},
        align_success_given_grasp=(f"{count(lambda r: r['success'] and r['switching']['align_grasp_completed'])}/"
                                   f"{count(lambda r: r['switching']['align_grasp_completed'])}"),
    )


def _extract_dataset_frames(
    traj: Dict, max_steps: int = 200,
    target_camera: str = "image",
    flip_vertical: bool = True,
    flip_horizontal: bool = False,
) -> List[np.ndarray]:
    """Extract dataset frames for the given camera (default: agentview).

    Args:
        traj: trajectory dict with 'frames' key
        max_steps: max number of frames to extract
        target_camera: which camera to extract (default 'image' = agentview)
        flip_vertical: if True, np.flipud() each frame (match sim convention)
        flip_horizontal: if True, np.fliplr() each frame

    Returns a list of (H, W, 3) uint8 frames, up to max_steps.
    """
    frames_all = traj.get("frames")
    if frames_all is None:
        return []
    # traj["frames"] is (N, V, H, W, 3) or (N, H, W, 3)
    if frames_all.ndim == 5:
        # (N, V, H, W, 3) — find target camera
        cameras = traj.get("cam_name")
        if isinstance(cameras, list) and target_camera in cameras:
            cam_idx = cameras.index(target_camera)
        else:
            # Try to find by name in cam_name
            cam_name = traj.get("cam_name", "wrist_image")
            if isinstance(cam_name, list) and target_camera in cam_name:
                cam_idx = cam_name.index(target_camera)
            else:
                cam_idx = 0  # default to first view
        frames = frames_all[:, cam_idx]  # (N, H, W, 3)
    else:
        frames = frames_all  # (N, H, W, 3)
    out = []
    for i in range(min(len(frames), max_steps)):
        f = frames[i].astype(np.uint8)
        if flip_vertical:
            f = np.flipud(f).copy()
        if flip_horizontal:
            f = np.fliplr(f).copy()
        out.append(f)
    # Pad to max_steps by repeating last frame (so video length matches model rollout)
    while len(out) < max_steps:
        out.append(out[-1].copy())
    return out


def save_video_3panel(
    dataset_frames: List[np.ndarray],
    replay_frames: List[np.ndarray],
    model_frames: List[np.ndarray],
    out_path: str,
    fps: int = 20,
    switch_step: int = 0,
    turns: Optional[List[Dict]] = None,
) -> None:
    """Save a 3-panel MP4 video: [Dataset Recording | Expert Replay | Model Inference].

    Each panel has a label overlay at the top. The model panel shows a
    vertical line at the switch step to indicate when the model took over.

    Args:
        dataset_frames: original dataset recordings
        replay_frames: expert actions replayed in sim
        model_frames: model inference rollout in sim
        out_path: output video path
        fps: frames per second
        switch_step: step at which model took over (for visual indicator)
    """
    try:
        import imageio
    except ImportError:
        print(f"    ⚠️  imageio not installed; cannot save video")
        return

    try:
        from PIL import Image, ImageDraw, ImageFont
        _HAS_PIL = True
    except ImportError:
        _HAS_PIL = False

    n = len(model_frames)
    if n == 0 or not dataset_frames or not replay_frames:
        return


    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8)
    for i in range(n):
        d = dataset_frames[min(i,len(dataset_frames)-1)]
        r = replay_frames[min(i,len(replay_frames)-1)]
        m = model_frames[i]

        # Labels for each panel
        turn = next((t for t in turns if t['start'] <= i < t['end']), turns[-1]) if turns else None
        if turn is not None:
            just_handed = turn['start'] > 0 and i - turn['start'] < 10
            labels = [
                "Dataset Recording",
                f"Expert Replay: t={i}",
                f"t={i} Turn {turn['turn']}: " + ('X-VLA (live)' if turn['actor'] == 'xvla' else 'ALIGN')
                + (f"  << HANDOVER at t={turn['start']}" if just_handed else ''),
            ]
        elif i < switch_step:
            labels = [
                "Dataset Recording",
                f"Expert Replay: t={i}",
                f"Expert Replay (switch at t={switch_step})",
            ]
        else:
            labels = [
                "Dataset Recording",
                f"Expert Replay: t={i}",
                "Model Inference",
            ]
        # Ensure all are 3-channel uint8
        if d.ndim == 2:
            d = np.stack([d] * 3, axis=-1)
        if r.ndim == 2:
            r = np.stack([r] * 3, axis=-1)
        if m.ndim == 2:
            m = np.stack([m] * 3, axis=-1)

        # Crop to same size
        target_h = min(d.shape[0], r.shape[0], m.shape[0])
        target_w = min(d.shape[1], r.shape[1], m.shape[1])
        d = d[:target_h, :target_w].copy()
        r = r[:target_h, :target_w].copy()
        m = m[:target_h, :target_w].copy()

        # Add label overlays
        if _HAS_PIL:
            for arr, label in zip([d, r, m], labels):
                img = Image.fromarray(arr)
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 10)
                except Exception:
                    font = ImageFont.load_default()
                # Semi-transparent black background bar at top
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                bar_h = text_h + 8
                draw.rectangle([(0, 0), (arr.shape[1], bar_h)], fill=(0, 0, 0, 180))
                draw.text((8, 4), label, fill=(255, 255, 255), font=font)
                arr[:] = np.array(img)

        # Add switch indicator on model panel (vertical red line)
        if turn is not None:
            if turn['start'] > 0 and i - turn['start'] < 10:
                # Red frame around the model panel for 10 frames after every handover.
                color = [255, 0, 0] if turn['actor'] == 'align' else [255, 160, 0]
                m[:5], m[-5:], m[:, :5], m[:, -5:] = color, color, color, color
        elif switch_step > 0 and i == switch_step and i < len(model_frames):
            m[0:target_h, 0:3] = [255, 0, 0]  # red left edge marker

        panel = np.concatenate([d, r, m], axis=1)
        writer.append_data(panel)
    writer.close()


# ================================================================
# Main evaluation
# ================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate ALIGN or XVLA on LIBERO using the same simulator protocol."
    )
    parser.add_argument("--data", required=True,
                        help="Path to HDF5 dataset.")
    parser.add_argument('--expert-data', default=None,
                        help='Optional expert-prefix HDF5 (e.g. recorded native X-VLA rollouts). --data still '
                             'defines episode selection and the checkpoint split; expert actions, poses, frames, '
                             'initial states and demonstration lengths come from this file. Its meta/action_space '
                             'may be absolute_osc (see eval/expert_dataset.py).')
    parser.add_argument("--checkpoint", required=True,
                        help="ALIGN .pt checkpoint, or XVLA HF snapshot/cache directory/repo ID")
    parser.add_argument("--policy-type", choices=["align", "xvla"], default="align")
    parser.add_argument("--hf-cache-dir", default=None, help="Hugging Face hub cache for XVLA")
    parser.add_argument("--xvla-tokenizer", default=None, help="Local BART tokenizer snapshot for offline XVLA")
    parser.add_argument("--xvla-dtype", choices=["float32", "bfloat16"], default=None)
    parser.add_argument("--xvla-denoising-steps", type=int, default=None)
    parser.add_argument("--cameras", nargs="+", default=None,
                        help="Camera names (default: checkpoint camera order). "
                             "MUST match the cameras used during training "
                             "(e.g. 'image wrist_image' for 2-cam checkpoints).")
    parser.add_argument("--memory-intervention",choices=["normal","bypass","empty"],default="normal")
    parser.add_argument("--n-episodes", type=int, default=1,
                        help="Number of episodes to evaluate.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Simulator and policy sampling seed (default 42).")
    parser.add_argument("--val-episodes", type=str, default=None,
                        help="Path to a text file with episode keys to evaluate "
                             "(one per line, e.g. 'ep_000001'). "
                             "Use scripts/save_val_episodes.py to generate this from a training run.")
    parser.add_argument('--split-prefix', default=None,
                        help="Multi-dataset checkpoints: keep only protected-split keys with this prefix "
                             "(e.g. 'libero_goal__') and strip it before matching --data episodes. "
                             "'auto' uses '<--data file stem>__'. Default: no filtering.")
    parser.add_argument('--episode-set', choices=['development', 'comparison'], default='development',
                        help='Saved development by default; comparison uses an explicit episode file and reports training overlap')
    parser.add_argument('--preflight-only', action='store_true',
                        help='Validate checkpoint split, cameras and handover without loading DINO or running simulation')
    parser.add_argument('--replay-only', action='store_true',
                        help='Validate expert replay on the saved development split without loading the policy or DINO')
    parser.add_argument('--task-context-mode', choices=['auto', 'freeze', 'stable', 'handover', 'dynamic'], default='auto',
                        help='Stable: EMA scores, five supporting observations and 0.1 margin. Freeze: highest-score task snapshot from the first observation, replace only on a strictly higher score; '
                             'requires --task-estimator. Handover: legacy fixed snapshot. Auto: freeze with a human prefix, dynamic otherwise')
    parser.add_argument('--task-estimator', default=None,
                        help='Training-only task-label probe NPZ; supplies snapshot scores in stable/freeze modes and task diagnostics in all modes')
    parser.add_argument('--oracle-task-bank', default=None,
                        help='Privileged evaluation-only bank of GT-selected native task snapshots')
    parser.add_argument('--oracle-task-mode', choices=['none','repair','episode'], default='none',
                        help='Oracle diagnostic: repair only wrongly decoded handover tokens, or replace every episode task snapshot')
    parser.add_argument('--replay-position-tolerance', type=float, default=.02,
                        help='Maximum mean and initial pre-action EEF replay error in metres (default .02)')
    # Compatibility with earlier commands; replay never filters policy episodes.
    parser.add_argument('--allow-unverified-replay', action='store_true', default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument('--initial-states', default=None,
                        help='Optional NPZ mapping each converted episode key to its original flat simulator state')
    parser.add_argument("--noise-std", type=float, default=0.00001,
                        help="Gaussian noise std for noised actions.")
    parser.add_argument("--max-steps", type=int, default=300,
                        help="Max steps per episode.")
    parser.add_argument("--task-text", type=str, default=None,
                        help="Task text (default: read from HDF5 if available).")
    parser.add_argument("--out-dir", default=None,
                        help="Output dir for plots (default: alongside checkpoint).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--plot", action="store_true", default=True,
                        help="Save trajectory plots (default: on).")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    # MuJoCo / LIBERO options
    parser.add_argument("--use-mujoco", action="store_true", default=True,
                        help="Run episodes in MuJoCo sim (default on).")
    parser.add_argument("--no-mujoco", dest="use_mujoco", action="store_false",
                        help="Skip MuJoCo evaluation (offline only).")
    parser.add_argument('--physics-backend', choices=['mujoco', 'warp', 'warp-resident'], default='mujoco',
                        help='mujoco: CPU reference; warp: GPU physics with CPU substep controllers; warp-resident: GPU physics and substep OSC.')
    parser.add_argument('--warp-device', default='cuda:0', help='Warp CUDA device (after CUDA_VISIBLE_DEVICES).')
    parser.add_argument('--warp-contact-capacity', type=int, default=256)
    parser.add_argument('--warp-constraint-capacity', type=int, default=1024)
    parser.add_argument("--save-video", action="store_true", default=True,
                        help="Save 3-panel side-by-side video (default on).")
    parser.add_argument("--no-video", dest="save_video", action="store_false",
                        help="Skip video saving.")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Blend factor: action = (1-alpha) * a_human + alpha * a_model. "
                             "Default 1.0 (use model only).")
    parser.add_argument("--switch-at", type=float, default=0.5,
                        help="Fraction of episode after which model takes over. "
                             "0.5 = switch at halfway. 0.0 = model from start. 1.0 = expert only.")
    parser.add_argument("--action-scale", type=float, default=1.0,
                        help="Scale factor applied to model actions before applying to sim. "
                             "Useful if model outputs are too small/large. "
                             "Example: 10.0 multiplies model action by 10. "
                             "Default: 1.0 (no scaling).")
    parser.add_argument("--action-horizon", type=int, default=1,
                        help="Number of consecutive actions taken from each model "
                             "chunk before re-inferring. With horizon=H and chunk=K, "
                             "the model is called every H steps (each call costs K/H "
                             "effective). Must satisfy 1 <= horizon <= chunk_size. "
                             "Default: 1 (re-infer every step, original behavior).")
    parser.add_argument("--ensemble", type=str, default="none",
                        choices=["none", "uniform", "decay"],
                        help="Temporal ensembling mode for overlapping predictions. "
                             "When 'none' (default), only the first `action_horizon` "
                             "predictions from each chunk are used. When 'uniform' or "
                             "'decay', all `chunk_size` predictions are kept and averaged "
                             "with weights at each step. Average ensemble size is K/H. "
                             "Compatible with --action-horizon.")
    parser.add_argument("--ensemble-decay", type=float, default=0.9,
                        help="Decay factor for ensemble='decay' mode. Weight of each "
                             "entry is (ensemble_decay ** age_in_calls). Newer predictions "
                             "dominate. Default: 0.9.")
    parser.add_argument("--save-timing", type=str, default=None,
                        help="If set, save per-step timing log (step_ms, inference_ms) "
                             "to the given path as JSON. Used by "
                             "tools/measure_action_horizon_speed.py to compare "
                             "horizon settings.")
    parser.add_argument("--debug", action="store_true",
                        help="Print per-step model action values.")
    parser.add_argument("--libero-suite", default=None,
                        choices=["libero_spatial", "libero_object",
                                 "libero_goal", "libero_10", "libero_90"],
                        help="LIBERO benchmark suite. Auto-detected from --data filename if not set.")
    parser.add_argument("--render-size", type=int, default=256,
                        help="Frame size for MuJoCo rendering.")
    parser.add_argument("--no-flip-vertical", action="store_true",
                        help="Skip vertical flip on sim and dataset frames "
                             "(default: flip vertical like old eval).")
    parser.add_argument("--no-flip-horizontal", action="store_true",
                        help="Skip horizontal flip on sim and dataset frames "
                             "(default: don't flip horizontal).")
    parser.add_argument("--live-view", action="store_true",
                        help="Open an OpenCV window showing each sim frame in "
                             "real-time during eval. Requires opencv-python and "
                             "a display (X-forwarding or local monitor). Press "
                             "'q' or ESC to close the window.")
    parser.add_argument("--rotation-convention",choices=["libero","shortest"],default="libero",help="LIBERO positive-X axis-angle branch; shortest reproduces the old incompatible input representation")
    noise_group = parser.add_argument_group('imprecise partner (eval/partner_noise.py; absolute-OSC partner only)')
    noise_group.add_argument('--partner-noise-pos', type=float, default=0.0,
        help='Marginal per-axis std (m) of an AR(1) offset on the partner\'s absolute position goal.')
    noise_group.add_argument('--partner-noise-rot', type=float, default=0.0,
        help='Marginal per-axis std (rad) of an AR(1) rotation offset on the partner\'s absolute orientation goal.')
    noise_group.add_argument('--partner-noise-rho', type=float, default=0.95,
        help='Per-step AR(1) correlation of the partner offset (0.95 at 20 Hz ~ 1 s time constant).')
    switching_group = parser.add_argument_group('switching protocol (live X-VLA and ALIGN alternate; eval/switching.py)')
    switching_group.add_argument('--protocol', choices=['handover', 'switching'], default='handover',
        help='handover: dataset expert prefix then the policy (default). switching: X-VLA approach -> ALIGN grasp '
             '-> X-VLA short move -> ALIGN; --switch-at is not used.')
    switching_group.add_argument('--switching-xvla-checkpoint', default=None,
        help='X-VLA LIBERO snapshot/cache directory/repo ID (uses --hf-cache-dir, --xvla-tokenizer, --xvla-dtype, '
             '--xvla-denoising-steps). Needs an environment with both runtimes, e.g. ~/.venvs/align-xvla.')
    switching_group.add_argument('--switching-context', choices=['refresh', 'fixed', 'dynamic'], default=None,
        help='refresh: re-snapshot the task context after X-VLA\'s return move; fixed: keep the turn-2 snapshot '
             '(both with --task-context-mode handover); dynamic: never snapshot (--task-context-mode dynamic, the default then).')
    switching_group.add_argument('--switching-schedule', choices=['full', 'no_return', 'xvla_grasp', 'live_handover'], default='full',
        help='full: X-VLA approach -> ALIGN grasp -> X-VLA move -> ALIGN. Baselines: no_return (no X-VLA move; '
             'ALIGN grasps and finishes) and xvla_grasp (X-VLA approaches and grasps, then ALIGN finishes). '
             'live_handover: X-VLA acts live for exactly the turn-1 cap, then ALIGN finishes (no recorded prefix needed).')
    switching_group.add_argument('--switching-first-steps', type=int, default=None,
        help='Fixed turn-1 cap in steps from the episode start, instead of --switching-first-fraction of the recorded '
             'partner length. With it, switching runs without --expert-data: each episode starts from the seeded reset '
             'after --partner-settle-steps delta no-op steps (the native X-VLA contract).')
    switching_group.add_argument('--partner-settle-steps', type=int, default=10,
        help='Settling steps after a seeded reset when no recorded partner initial state exists (fixed-step switching).')
    switching_group.add_argument('--switching-first-fraction', type=float, default=.4,
        help='Turn 1 cap as a fraction of the estimated episode length (expert-data episode length).')
    switching_group.add_argument('--switching-close-margin', type=int, default=10,
        help='End turn 1 this many steps before X-VLA\'s queued gripper-close command.')
    switching_group.add_argument('--switching-grasp-steps', type=int, default=10,
        help='End turn 2 after ALIGN executes this many consecutive closed-gripper commands.')
    switching_group.add_argument('--switching-return-steps', type=int, default=10,
        help='Length of X-VLA\'s turn 3.')
    switching_group.add_argument('--xvla-proprio-mode', choices=['author', 'measured'], default='author',
        help='X-VLA proprioception convention for the live turns (see eval/eval_xvla_libero_native.py).')
    code_group = parser.add_argument_group('task code (Phase 2 oracle-code interventions; eval/task_code.py)')
    code_group.add_argument('--task-code', choices=TASK_CODES, default='correct',
        help='What the POLICY is told: correct (true instruction), wrong (the donor task\'s instruction from '
             '--task-code-donors; bag-text checkpoints only) or null (ACI task/execution slots hidden). The X-VLA '
             'partner, the expert prefix and success always keep the true task.')
    code_group.add_argument('--task-code-donors', default=DEFAULT_DONOR_MAP,
        help='Pre-registered donor map (JSON: true instruction -> donor instruction; a derangement).')
    code_group.add_argument('--cfg-weight', type=float, default=1.0,
        help='Classifier-free guidance weight w (eps_null + w (eps_code - eps_null)); w != 1 needs --task-code '
             'correct and a checkpoint trained with --task-context-dropout > 0. Default 1 (ordinary sampler).')
    code_group.add_argument('--record-goal-matrix', action='store_true',
        help='Evaluate all 10 LIBERO-Goal goals at reset and after every executed step; record per episode the '
             'first step at which each held (goal_first_step; -1 = at reset, null = never).')
    args = parser.parse_args(argv)
    try:
        partner_noise_config = PartnerNoiseConfig(args.partner_noise_pos, args.partner_noise_rot,
                                                  args.partner_noise_rho)
    except ValueError as error:
        parser.error(str(error))
    if partner_noise_config.enabled and (args.policy_type != 'align' or args.replay_only):
        parser.error('Partner noise applies to the partner turns of an ALIGN handover or switching rollout')
    if args.protocol == 'switching':
        if args.policy_type != 'align' or args.replay_only:
            parser.error('Switching evaluates an ALIGN policy rollout with live X-VLA turns')
        if not args.switching_xvla_checkpoint:
            parser.error('--protocol switching requires --switching-xvla-checkpoint')
        if args.task_context_mode not in ('handover', 'dynamic'):
            parser.error('--protocol switching requires --task-context-mode handover or dynamic')
        if args.switching_context is None:
            args.switching_context = 'dynamic' if args.task_context_mode == 'dynamic' else 'refresh'
        if (args.switching_context == 'dynamic') != (args.task_context_mode == 'dynamic'):
            parser.error('--switching-context dynamic goes with --task-context-mode dynamic; '
                         'refresh/fixed go with --task-context-mode handover')
        if args.task_estimator or args.oracle_task_bank or args.oracle_task_mode != 'none':
            parser.error('--protocol switching does not support task estimators or oracle context')
        if args.physics_backend != 'mujoco':
            parser.error('--protocol switching is supported with --physics-backend mujoco only')
        if args.cameras not in (None, ['image', 'wrist_image']):
            parser.error('--protocol switching needs cameras in order: image wrist_image')
        if args.render_size != 256:
            parser.error('--protocol switching runs live X-VLA, whose native LIBERO cameras are 256x256; use --render-size 256')
        try:
            SwitchingConfig(estimated_length=1, first_fraction=args.switching_first_fraction,
                            close_margin=args.switching_close_margin, grasp_steps=args.switching_grasp_steps,
                            return_steps=args.switching_return_steps, context=args.switching_context,
                            schedule=args.switching_schedule, first_steps=args.switching_first_steps)
        except ValueError as error:
            parser.error(str(error))
        if args.switching_schedule == 'live_handover' and args.switching_first_steps is None and not args.expert_data:
            parser.error('--switching-schedule live_handover needs --switching-first-steps or recorded --expert-data')
        if args.partner_settle_steps < 0:
            parser.error('--partner-settle-steps must be nonnegative')
    if not 0 <= args.switch_at <= 1 or args.max_steps < 1 or args.n_episodes < 1:
        parser.error('switch-at must be in [0,1]; max-steps and n-episodes must be positive')
    if args.replay_position_tolerance <= 0 or args.noise_std < 0:
        parser.error('Replay tolerance must be positive and noise-std nonnegative')
    if args.alpha != 1.:
        parser.error('This evaluator uses explicit expert/model handover and supports alpha=1 only')
    if args.policy_type == 'align':
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
        saved_cfg = checkpoint.get('config', {})
        del checkpoint
    else:
        saved_cfg = {}
    try:
        validate_task_code_args(args, saved_cfg)
        donor_map = load_donor_map(args.task_code_donors) if args.task_code == 'wrong' else None
        policy_initial_gripper = initial_gripper_value(saved_cfg)  # Missing key (older checkpoints): closed.
    except ValueError as error:
        parser.error(str(error))
    task_estimator = None
    if args.task_estimator:
        if not saved_cfg.get('task_context_config') or args.replay_only:
            parser.error('--task-estimator requires an ALIGN context-policy rollout; replay-only does not load context')
        try:
            task_estimator = TaskLabelEstimator(args.task_estimator)
        except (ValueError,OSError,KeyError) as error:
            parser.error(str(error))
    task_oracle_bank = None
    if args.oracle_task_mode != 'none' or args.oracle_task_bank:
        if (args.oracle_task_mode == 'none' or not args.oracle_task_bank or task_estimator is None
                or args.task_context_mode != 'handover' or not 0 < args.switch_at < 1
                or args.replay_only or args.episode_set != 'development'):
            parser.error('Oracle diagnostics require a bank, repair/episode mode, estimator, development split, and explicit handover with 0 < switch-at < 1')
        from eval.task_context_oracle import TaskContextOracleBank
        from data.task_context_dataset import file_hash
        try:
            task_oracle_bank = TaskContextOracleBank(args.oracle_task_bank,task_estimator,saved_cfg,file_hash(args.checkpoint))
        except (ValueError,OSError,KeyError) as error:
            parser.error(str(error))
        if abs(task_oracle_bank.metadata['handover_fraction']-args.switch_at)>1e-8:
            parser.error('Oracle bank handover fraction differs from switch-at')
    args.cameras = args.cameras or saved_cfg.get('cameras') or ['image', 'wrist_image']
    if saved_cfg.get('cameras') and args.cameras != saved_cfg['cameras']:
        parser.error('Camera order differs from checkpoint training cameras')
    if saved_cfg.get('num_cameras', len(args.cameras)) != len(args.cameras):
        parser.error('Camera count differs from checkpoint training cameras')
    split_prefix = resolve_split_prefix(args.split_prefix, args.data)
    try:
        episodes, episode_selection = select_evaluation_episodes(
            list_episodes(args.data), filter_split_prefix(saved_cfg, split_prefix),
            args.val_episodes, args.n_episodes, args.episode_set)
    except ValueError as error:
        parser.error(str(error))
    if split_prefix:
        episode_selection['split_prefix'] = split_prefix
    if not episodes:
        parser.error('No episodes selected')
    if args.out_dir is None:
        if args.policy_type == 'xvla':
            args.out_dir = str(Path('eval/libero_results/xvla_libero') / str(args.switch_at))
        elif args.protocol == 'switching':
            args.out_dir = str(Path(args.checkpoint).parent / (
                f'eval_switching_{args.switching_schedule}_{args.switching_context}_f{args.switching_first_fraction:g}_m{args.switching_close_margin}'
                f'_g{args.switching_grasp_steps}_r{args.switching_return_steps}'))
        else:
            args.out_dir = str(Path(args.checkpoint).parent / f'eval_corrected_{args.switch_at}_{args.task_context_mode}')
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    expert_path = args.expert_data or args.data
    with h5py.File(expert_path, 'r') as source:
        try:
            expert_action_space = dataset_action_space(source)
        except ValueError as error:
            parser.error(str(error))
        expert_source_meta = None
        if args.expert_data and 'meta' in source and 'source' in source['meta']:
            raw = source['meta']['source'][()]
            raw = raw.decode() if isinstance(raw, bytes) else str(raw)
            try:
                expert_source_meta = json.loads(raw)
            except ValueError:  # converted LeRobot datasets store a plain source name
                expert_source_meta = raw
    fixed_step_switching = args.protocol == 'switching' and args.switching_first_steps is not None and not args.expert_data
    if args.protocol == 'switching' and expert_action_space != ABSOLUTE_OSC and not fixed_step_switching:
        parser.error('--protocol switching needs --expert-data recorded in the evaluator reset path '
                     '(absolute_osc, e.g. data/libero_goal_xvla_native.h5): its initial states and lengths')
    if partner_noise_config.enabled and expert_action_space != ABSOLUTE_OSC:
        parser.error('Partner noise perturbs absolute-OSC partner goals; use --expert-data recorded as absolute_osc')
    if expert_action_space == ABSOLUTE_OSC:
        if args.physics_backend != 'mujoco':
            parser.error('Absolute-OSC expert data is supported with --physics-backend mujoco only')
        if args.noise_std > 1e-4:
            parser.error('Absolute-OSC expert actions are metres/radians; expert noise above 1e-4 is not supported')
        if args.initial_states:
            parser.error('Absolute-OSC expert data embeds its paired initial states; omit --initial-states')
    preflight_episodes = []
    with h5py.File(expert_path, 'r') as source, h5py.File(args.data, 'r') as base:
        missing = [key for key in episodes if key not in source]
        if missing:
            parser.error(f'Expert data is missing selected episodes {missing}; pass a matching --val-episodes file')
        for key in episodes:
            group = source[key]
            if expert_action_space == ABSOLUTE_OSC and 'initial_sim_state' not in group:
                parser.error(f'{key}: absolute-OSC expert episodes must embed the initial_sim_state '
                             'their commands were recorded from')
            if args.expert_data:
                try:
                    texts = [json.loads(h5[key]['texts'][()])[0] for h5 in (source, base)]
                except (KeyError, ValueError, IndexError):
                    parser.error(f'{key}: expert and base datasets need a task text')
                if texts[0] != texts[1]:
                    parser.error(f'{key}: expert task text differs from --data')
            if any(camera not in group['frames'] for camera in args.cameras):
                parser.error(f'{key}: dataset is missing a requested camera')
            n = len(group['actions'])
            if not n or 'poses' not in group or len(group['poses']) != n:
                parser.error(f'{key}: expected aligned nonempty actions and poses')
            if any(len(group['frames'][camera]) != n for camera in args.cameras):
                parser.error(f'{key}: frame/action lengths differ')
            if group['actions'].shape[1:] != (7,) or group['poses'].shape[1:] != (6,):
                parser.error(f'{key}: expected 7D actions and 6D poses')
            if not np.isfinite(group['actions'][:]).all() or not np.isfinite(group['poses'][:]).all():
                parser.error(f'{key}: nonfinite actions or poses')
            try:
                _, state_source = load_initial_sim_state(key,
                    group['initial_sim_state'][()] if 'initial_sim_state' in group else None, args.initial_states)
            except ValueError as error:
                parser.error(str(error))
            if args.protocol == 'switching':
                switch, mode = None, args.task_context_mode
                first_cap = (args.switching_first_steps if args.switching_first_steps is not None
                             else int(n * args.switching_first_fraction))
                if first_cap >= args.max_steps:
                    parser.error(f'{key}: max-steps ends before the first switching turn can end')
            else:
                switch = args.max_steps if args.switch_at == 1 else int(n * args.switch_at)
                if args.switch_at not in (0, 1) and switch >= args.max_steps:
                    parser.error(f'{key}: max-steps ends before requested handover')
                try:
                    mode = context_handover_mode(args.task_context_mode, switch, args.switch_at == 1)
                except ValueError as error:
                    parser.error(str(error))
            preflight_episodes.append(dict(episode=key, demonstration_steps=n, switch_step=switch,
                context_mode=mode, initial_state_source=state_source,
                demonstration_initial_state_available=state_source != 'captured seeded reset'))
    if donor_map is not None or args.record_goal_matrix:
        # The same instruction run_model_in_sim receives: traj["text"] = first element of the
        # expert file's JSON texts list (--task-text is rejected with a wrong code).
        with h5py.File(expert_path, 'r') as source:
            try:
                episode_instructions = [json.loads(source[key]['texts'][()])[0] for key in episodes]
            except (KeyError, ValueError, IndexError, TypeError):
                parser.error('--task-code wrong / --record-goal-matrix need a task text in every selected episode')
        try:
            if donor_map is not None:
                donor_map.check_covers(episode_instructions)
            if args.record_goal_matrix:
                check_goal_matrix_tasks(episode_instructions)
        except ValueError as error:
            parser.error(str(error))
    from data.task_context_dataset import file_hash
    peak_selection =bool(saved_cfg.get('task_context_config') and not args.replay_only and
                          any(row['context_mode'] in ('freeze','stable') for row in preflight_episodes))
    if peak_selection and task_estimator is None:
        parser.error('Stable/highest-score selection requires --task-estimator; use --task-context-mode handover for a fixed handover snapshot')
    evaluation_protocol = dict(physics_backend=args.physics_backend,
        warp_device=args.warp_device if args.physics_backend.startswith('warp') else None,
        warp_contact_capacity=args.warp_contact_capacity if args.physics_backend.startswith('warp') else None,
        warp_constraint_capacity=args.warp_constraint_capacity if args.physics_backend.startswith('warp') else None,
        schema='align-libero-evaluation-v4', episode_selection=episode_selection,
        replay_filters_policy_episodes=False,
        stop_on_task_success=True,
        task_snapshot_selection=(('stable_decoder_evidence' if args.task_context_mode == 'stable' else 'highest_decoder_score') if peak_selection else
            'handover' if any(row['context_mode']=='handover' for row in preflight_episodes) else 'dynamic'),
        checkpoint_sha256=file_hash(args.checkpoint) if args.policy_type == 'align' else None,
        cameras=args.cameras, task_context_mode=args.task_context_mode,
        precision=dict(context='fp32', diffusion='fp32', trainable_condition='bf16 on CUDA'),
        evaluator_sha256=file_hash(__file__),
        protocol_sha256=file_hash(Path(__file__).with_name('libero_protocol.py')),
        replay_check='task predicate + mean and initial pre-action EEF error',
        replay_position_tolerance=args.replay_position_tolerance,
        initial_state='demonstration state when present; otherwise paired captured seeded reset',
        expert_action_space=expert_action_space,
        expert_data=(dict(path=args.expert_data, sha256=file_hash(args.expert_data), source=expert_source_meta)
                     if args.expert_data else None),
        initial_states_sha256=file_hash(args.initial_states) if args.initial_states else None,
        task_estimator=(dict(path=args.task_estimator,sha256=file_hash(args.task_estimator),
            context_fingerprint=task_estimator.metadata['context_fingerprint'],
            training_episodes=len(task_estimator.metadata['fitting_episodes']),
            training_only=True,diagnostic_only=not peak_selection,
            used_for_task_snapshot_selection=peak_selection,probabilities_calibrated=False)
            if task_estimator is not None else None),
        episodes=preflight_episodes)
    evaluation_protocol['protocol'] = args.protocol
    evaluation_protocol['policy_initial_gripper'] = dict(state=saved_cfg.get('initial_gripper_state', 'closed'),
        value=policy_initial_gripper, applies='episodes without a recorded gripper or initial_gripper attr',
        observer='legacy expert-data value (closed fallback)')
    if args.protocol == 'switching':
        evaluation_protocol['switching'] = dict(
            turns=['xvla approach', 'align grasp', 'xvla return move', 'align to completion'],
            xvla_checkpoint=args.switching_xvla_checkpoint, xvla_proprio_mode=args.xvla_proprio_mode,
            context=args.switching_context, schedule=args.switching_schedule,
            first_fraction=None if args.switching_first_steps is not None else args.switching_first_fraction,
            first_steps=args.switching_first_steps,
            partner_initial_state=('seeded reset + %d delta settling steps (no recorded partner rollout)' % args.partner_settle_steps
                                   if fixed_step_switching else 'recorded partner rollout initial_sim_state'),
            close_margin=args.switching_close_margin, grasp_steps=args.switching_grasp_steps,
            return_steps=args.switching_return_steps,
            estimated_length=('not used (fixed turn-1 cap in steps)' if args.switching_first_steps is not None
                              else 'expert-data episode length (recorded X-VLA rollout)'),
            success_credit='policy success = task completed during an ALIGN turn; X-VLA-turn completions are reported separately',
            switch_at_used=False)
        evaluation_protocol['task_snapshot_selection'] = f'switching_{args.switching_context}'
        evaluation_protocol['switching']['turns'] = {
            'full': ['xvla approach', 'align grasp', 'xvla return move', 'align to completion'],
            'no_return': ['xvla approach', 'align grasp and completion (baseline)'],
            'xvla_grasp': ['xvla approach and grasp', 'align to completion (baseline)'],
            'live_handover': ['xvla acts for the fixed turn-1 cap', 'align to completion']}[args.switching_schedule]
    if task_oracle_bank is not None:
        evaluation_protocol.update(task_oracle=task_oracle_bank.provenance(args.oracle_task_mode),
            privileged=True, deployable=False, ground_truth_is_model_input=True,
            task_snapshot_selection='oracle_'+args.oracle_task_mode)
        evaluation_protocol['task_estimator'].update(diagnostic_only=False,used_for_task_snapshot_selection=True)
    (Path(args.out_dir) / 'preflight.json').write_text(json.dumps(dict(
        protocol=evaluation_protocol, simulation_verified=False,
        libero_available=LIBERO_AVAILABLE, evaluation_args=vars(args)), indent=2) + '\n')
    if args.preflight_only:
        print(f'Preflight passed: {len(episodes)} episodes from {episode_selection["source"]}.')
        print(f'LIBERO available: {LIBERO_AVAILABLE}; simulation has not run.')
        print(f'Protocol: {Path(args.out_dir) / "preflight.json"}')
        return
    if args.use_mujoco and not LIBERO_AVAILABLE:
        raise RuntimeError('LIBERO is not installed in this environment; preflight passed, simulation has not run')
    if saved_cfg.get('task_context_matmul_tf32') is not None:
        torch.backends.cuda.matmul.allow_tf32 = saved_cfg['task_context_matmul_tf32']
    if args.policy_type == "xvla" and args.memory_intervention != "normal":
        parser.error("XVLA does not support ALIGN memory interventions")
    if args.policy_type == "xvla" and args.cameras != ["image", "wrist_image"]:
        parser.error("XVLA LIBERO requires cameras in order: image wrist_image")

    if args.live_view and not CV2_AVAILABLE:
        print("  ⚠️  --live-view requested but opencv-python is not installed.")
        print("      Install with: pip install opencv-python")
        print("      Continuing without live view.")
        args.live_view = False

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"\n=== {args.policy_type.upper()} Trajectory Evaluation ===")
    print(f"  Data:        {args.data}")
    print(f"  Checkpoint:  {args.checkpoint}")
    print(f"  Device:      {device}")
    print(f"  Noise std:   {args.noise_std}")
    if partner_noise_config.enabled:
        print(f"  Partner noise: {partner_noise_config.as_dict()}")
    print(f"  Cameras:     {args.cameras}")

    # Load model
    if args.replay_only:
        model, cfg = None, dict(saved_cfg)
        cfg.setdefault('chunk_size', 8)
    elif args.policy_type == "xvla":
        from eval.xvla_libero_adapter import XVLALiberoAdapter
        model = XVLALiberoAdapter(args.checkpoint, device, cache_dir=args.hf_cache_dir,
            tokenizer_path=args.xvla_tokenizer, dtype=args.xvla_dtype,
            denoising_steps=args.xvla_denoising_steps)
        cfg = dict(chunk_size=model.chunk_size, num_cameras=2, head_type="xvla", use_text=True)
        print(f"  XVLA:        {model.metadata}")
    else:
        model, cfg = load_intention_model(args.checkpoint, device)
    if model is not None:
        try:
            # Sets head.null_task_context / head.guidance_weight once for the whole run.
            apply_task_code(model, args, donor_map)
        except ValueError as error:
            parser.error(str(error))
        print(f"  Task code:   {args.task_code}; cfg weight {args.cfg_weight:g}"
              + (f"; donors {donor_map.path} ({donor_map.sha256[:12]})" if donor_map is not None else ''))
    if task_estimator is not None:
        task_estimator.validate_branch(model.task_context)
    switching_xvla = None
    if args.protocol == 'switching':
        pure_observation_policy = (getattr(model, 'task_context', None) is None
            and getattr(model, 'intention_encoder', None) is None
            and not getattr(model, 'use_memory_bank', False)
            and getattr(model, 'head_history_mode', 'mean') != 'full')
        if getattr(model, 'task_context', None) is None and not pure_observation_policy:
            parser.error('--protocol switching requires a task-context ALIGN checkpoint or a pure '
                         'current-observation policy (no intent, memory or history stream)')
        from eval.xvla_libero_adapter import XVLALiberoAdapter
        switching_xvla = XVLALiberoAdapter(args.switching_xvla_checkpoint, device, cache_dir=args.hf_cache_dir,
            tokenizer_path=args.xvla_tokenizer, dtype=args.xvla_dtype,
            denoising_steps=args.xvla_denoising_steps)
        evaluation_protocol['switching']['xvla_metadata'] = switching_xvla.metadata
        print(f"  Switching X-VLA: {switching_xvla.metadata['checkpoint']} ({args.switching_context} context)")
    chunk_size = cfg["chunk_size"]
    print(f"  Chunk (K):   {chunk_size}")
    print(f"  Head:        {cfg.get('head_type', 'mamba')}")
    # Verify camera count matches the model
    model_cameras = cfg.get("num_cameras", 1)
    args_cameras = len(args.cameras)
    if model_cameras != args_cameras:
        print(f"  ⚠️  Camera count mismatch!")
        print(f"      Model expects {model_cameras} cameras, but you passed {args_cameras} ({args.cameras})")
        print(f"      Use --cameras to match the training config.")
    if args.policy_type == "xvla" and not args.replay_only:
        print(f"  Text:        BART tokens (length={model.metadata['tokenizer_max_length']})")
    elif cfg.get("use_text", False):
        print(f"  Text:        enabled (dim={cfg.get('text_dim', 256)})")

    # Auto-detect libero suite from dataset filename if not specified
    if args.libero_suite is None:
        data_name = Path(args.data).stem  # e.g. "libero_spatial"
        known_suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
        for suite in known_suites:
            if suite in data_name:
                args.libero_suite = suite
                break
        if args.libero_suite is None:
            args.libero_suite = "libero_spatial"  # fallback
        print(f"  Auto-detected suite: {args.libero_suite}")
    goal_matrix = None
    if args.record_goal_matrix:
        if args.libero_suite != 'libero_goal':
            parser.error('--record-goal-matrix covers the 10 LIBERO-Goal tasks; use --libero-suite libero_goal')
        goal_matrix = GoalMatrix.from_bddl(args.libero_suite, LIBERO_GOAL_INSTRUCTIONS, get_bddl_path)
        print(f'  Goal matrix: {len(goal_matrix.goals)} LIBERO-Goal goals evaluated every step')

    print(f'  Episodes: {len(episodes)} ({episode_selection["source"]})')

    # Output directory for plots
    if args.out_dir is None:
        args.out_dir = (str(Path("eval/libero_results/xvla_libero") / str(args.switch_at))
                        if args.policy_type == "xvla" else
                        str(Path(args.checkpoint).parent) + "/" + str(args.switch_at))
        
        # Make sure it exists
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    else:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Skip MuJoCo if --no-mujoco
    if not args.use_mujoco:
        print("  ⚠️  --no-mujoco passed; skipping MuJoCo sim eval.")
        print("      (Offline-only eval was removed; this script is sim-focused.)")
        return

    if not LIBERO_AVAILABLE:
        raise RuntimeError('LIBERO is not installed in this environment; preflight passed, simulation has not run')

    print(f"\n{'='*68}")
    print(f"=== MuJoCo Sim Evaluation (alpha={args.alpha}) ===")
    print(f"{'='*68}")

    # Try to load the LIBERO task list for this suite
    task_list = _try_load_libero_task_list(args.libero_suite)
    if not task_list:
        print(f"  ⚠️  Could not load task list for suite '{args.libero_suite}'")
        print(f"      Falling back to using trajectories from the HDF5")
    else:
        print(f"  Suite: {args.libero_suite} ({len(task_list)} tasks)")

    # Compute flip flags (same convention as old eval_libero_trajectory.py)
    flip_vertical = not args.no_flip_vertical
    flip_horizontal = not args.no_flip_horizontal
    if args.memory_intervention != "normal" and getattr(model, 'use_memory_bank', False):
        original_condition = model.condition_actions
        def condition_with_intervention(p,s,intent=None,**kwargs):
            if args.memory_intervention == "bypass":
                return model.prepare_head_inputs(p,s,intent)
            model.memory_module.reset(p.shape[0],p.device)
            return original_condition(p,s,intent,**kwargs)
        model.condition_actions = condition_with_intervention

    print(f"  Flip vertical:   {flip_vertical}  (--no-flip-vertical to disable)")
    print(f"  Flip horizontal: {flip_horizontal}  (--no-flip-horizontal to enable)")

    mujoco_results = []
    all_timing_logs = []  # collected across episodes for --save-timing
    # Reset after checkpoint construction, which consumes a variant-dependent
    # number of random draws. Compare variants from the same seeded rollout.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    for ep_idx, ep_key in enumerate(episodes):
        traj = load_trajectory(expert_path, ep_key, args.cameras)
        if traj is None:
            raise ValueError(f'{ep_key}: cannot load expert trajectory from {expert_path}')
        # Find a matching LIBERO task
        task_name = traj.get("text", ep_key)
        if task_list and task_name not in task_list:
            best_match = None
            for t in task_list:
                if task_name.lower() in t.lower() or t.lower() in task_name.lower():
                    best_match = t
                    break
            if best_match:
                task_name = best_match
        bddl_path = get_bddl_path(args.libero_suite, task_name)
        if not os.path.exists(bddl_path):
            raise FileNotFoundError(f'{ep_key}: BDDL not found: {bddl_path}')

        print(f"\n  [{ep_idx+1}/{len(episodes)}] {ep_key} → task='{task_name}'")
        print(f"    BDDL: {bddl_path}")

        episode_seed = episode_random_seed(args.seed,ep_key)
        seed_episode(episode_seed)
        if args.physics_backend == 'warp':
            from eval.warp_backend import enable_robosuite_warp
            enable_robosuite_warp(device=args.warp_device,
                                  nconmax=args.warp_contact_capacity,
                                  njmax=args.warp_constraint_capacity)
        try:
            if OffScreenRenderEnv is None:
                raise ImportError("OffScreenRenderEnv not available")
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_path,
                use_camera_obs=not args.replay_only or args.save_video or args.live_view,
                camera_names=["agentview", "robot0_eye_in_hand"],
                camera_widths=args.render_size,
                camera_heights=args.render_size,
                reward_shaping=False,
                control_freq=20,
                initialization_noise=None,
            )
        except Exception as e:
            raise RuntimeError(f'{ep_key}: failed to create LIBERO environment') from e

        if args.physics_backend == 'warp-resident':
            from eval.warp_vector_env import WarpLiberoEnv
            env = WarpLiberoEnv(env, device=args.warp_device,
                               nconmax=args.warp_contact_capacity,
                               njmax=args.warp_constraint_capacity)

        # Pair both runs from exactly the same simulator state. A seeded reset
        # without a recorded state is explicitly not claimed to be the original demo.
        seed_episode(episode_seed)
        if hasattr(env, 'seed'):
            env.seed(episode_seed)
        env.reset()
        initial_sim_state, initial_state_source = load_initial_sim_state(
            ep_key, traj['initial_sim_state'], args.initial_states)
        if initial_sim_state is None:
            initial_sim_state = np.asarray(env.get_sim_state()).copy()
            if fixed_step_switching and args.partner_settle_steps:
                # Native X-VLA contract: settle in delta mode before the partner acts. Both the diagnostic
                # replay and the rollout then start from this post-settling state.
                for _ in range(args.partner_settle_steps):
                    env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
                initial_sim_state = np.asarray(env.get_sim_state()).copy()
                initial_state_source = (f'{initial_state_source} + {args.partner_settle_steps} delta no-op settling steps')
        # Expert replay verification runs even with --no-video.
        t0 = time.time()
        replay_result = run_replay_in_sim(
                env=env,
                expert_actions=traj["actions"],
                expert_poses=traj["poses"] if traj["poses"] is not None else None,
                max_steps=args.max_steps,
                render_size=args.render_size,
                use_camera="agentview_image",
                flip_vertical=flip_vertical,
                flip_horizontal=flip_horizontal,
                live_view=args.live_view,
                rotation_convention=args.rotation_convention,
                initial_sim_state=initial_sim_state,
                record_frames=args.save_video,
                expert_action_space=expert_action_space,
            )
        t_replay = time.time() - t0
        replay_check = assess_expert_replay(replay_result, args.replay_position_tolerance)
        replay_check['initial_state_source'] = initial_state_source
        np.savez_compressed(Path(args.out_dir) / f'{ep_key}_replay.npz',
            executed_actions=replay_result['expert_actions'],
            sim_positions=replay_result['sim_positions'],
            position_errors=replay_result['errors'], initial_sim_state=initial_sim_state)
        if args.replay_only and args.save_video:
            try:
                import imageio.v2 as imageio
                with imageio.get_writer(str(Path(args.out_dir) / f'{ep_key}_replay.mp4'), fps=20) as writer:
                    for frame in replay_result['frames']:
                        writer.append_data(frame)
            except Exception as error:
                print(f'    Failed to save replay video: {error}')
        print(f'    Expert replay: success={replay_check["task_success"]} '
              f'EEF error={replay_check["mean_position_error"]} valid={replay_check["valid"]}')
        if args.replay_only:
            mujoco_results.append(dict(episode=ep_key, task_name=task_name, episode_seed=episode_seed,
                n_steps=replay_result['n_steps'],
                first_success_step=replay_result['first_success_step'],
                termination_reason=replay_result['termination_reason'],
                reference_steps=len(traj['actions']), replay_check=replay_check,
                mean_error_replay=replay_check['mean_position_error'], mean_error_model=None,
                success=None, policy_eligible=False, status='replay validation only'))
            (Path(args.out_dir) / 'episode_results.json').write_text(json.dumps(dict(
                episodes=mujoco_results, requested_episodes=len(episodes)), indent=2))
            env.close()
            continue

        # Reseed after replay so video and task order cannot change
        # model initial conditions or the paired action-sampling noise stream.
        seed_episode(episode_seed)
        if hasattr(env,"seed"):env.seed(episode_seed)
        # ── Run 2: Model rollout in sim ──
        switching = None
        if switching_xvla is not None:
            from eval.eval_xvla_libero_native import NativeChunkPolicy
            xvla_text = args.task_text if args.task_text is not None else traj["text"]
            if xvla_text.strip().lower() != task_name.replace('_', ' ').strip().lower():
                raise ValueError(f'{ep_key}: X-VLA instruction {xvla_text!r} does not match task {task_name!r}')
            switching = SwitchingController(SwitchingConfig(
                estimated_length=len(traj['actions']), first_fraction=args.switching_first_fraction,
                close_margin=args.switching_close_margin, grasp_steps=args.switching_grasp_steps,
                return_steps=args.switching_return_steps, context=args.switching_context,
                schedule=args.switching_schedule, first_steps=args.switching_first_steps),
                NativeChunkPolicy(switching_xvla, args.xvla_proprio_mode), xvla_text)
        # Only the policy's text changes with the task code; partner, prefix and success keep the true task.
        true_task_text = args.task_text if args.task_text is not None else traj["text"]
        policy_text, policy_task_text = policy_task_texts(args.task_code, true_task_text, donor_map)
        if not model_uses_task_text(model):
            policy_task_text = None
        if args.task_code != 'correct':
            print(f"    Task code {args.task_code}: policy told {policy_task_text!r} (true task {true_task_text!r})")
        t0 = time.time()
        ep_timing_log = [] if args.save_timing else None
        model_result = run_model_in_sim(
            env=env,
            model=model,
            device=device,
            expert_actions=traj["actions"],
            initial_gripper=episode_policy_initial_gripper(traj, policy_initial_gripper),
            observer_initial_gripper=float(traj["states"][0, 6]),
            expert_poses=traj["poses"] if traj["poses"] is not None else None,
            chunk_size=chunk_size,
            max_steps=args.max_steps,
            alpha=args.alpha,
            action_scale=args.action_scale if args.action_scale is not None else 1.0,
            switch_at=args.switch_at,
            render_size=args.render_size,
            use_camera=args.cameras,
            flip_vertical=flip_vertical,
            flip_horizontal=flip_horizontal,
            noise_std=args.noise_std,
            action_horizon=args.action_horizon,
            ensemble=args.ensemble,
            ensemble_decay=args.ensemble_decay,
            timing_log=ep_timing_log,
            debug=args.debug,
            live_view=args.live_view,
            rotation_convention=args.rotation_convention,
            task_text=policy_text,
            task_context_mode=args.task_context_mode,
            initial_sim_state=initial_sim_state,
            record_frames=args.save_video,
            task_estimator=task_estimator,
            actual_task_name=task_name,
            task_context_oracle=(task_oracle_bank.episode(ep_key,task_name,args.oracle_task_mode)
                                 if task_oracle_bank is not None else None),
            expert_action_space=expert_action_space,
            switching=switching,
            partner_offsets=(partner_noise_offsets(partner_noise_config, args.max_steps,
                                                         partner_noise_seed(args.seed, ep_key))
                                   if partner_noise_config.enabled else None),
            goal_monitor=goal_matrix,
        )
        if goal_matrix is not None:
            # The true task's row must reproduce the evaluator's own success predicate.
            check_goal_matrix_true_task(model_result['goal_first_step'], task_name, model_result['first_success_step'])
            print(f"    Goal matrix: {goal_matrix.evaluations} evaluations, {goal_matrix.seconds * 1e3:.1f} ms; reached "
                  f"{ {k: v for k, v in model_result['goal_first_step'].items() if v is not None} }")
        if ep_timing_log is not None:
            all_timing_logs.append({"episode": ep_key, "timing": ep_timing_log})
        t_model = time.time() - t0

        # ── Compute metrics ──
        # EEF error for model rollout vs expert
        reference_steps = len(traj["poses"]) if traj["poses"] is not None else 0
        model_errors = model_result["errors"][:reference_steps]
        eef_err_model = float(np.mean(model_errors)) if len(model_errors) else None
        replay_errors = replay_result["errors"][:reference_steps]
        eef_err_replay = float(np.mean(replay_errors)) if len(replay_errors) else None

        if args.save_video:
            replay_error_display = f'{eef_err_replay:.4f} m' if eef_err_replay is not None else 'N/A'
            print(f"    Replay run:  {replay_result['n_steps']:3d} steps  "
                f"EEF err: {replay_error_display}  ({t_replay:.1f}s)")
        switch_step = model_result.get("switch_step", 0)
        model_error_display = f'{eef_err_model:.4f} m' if eef_err_model is not None else 'N/A'
        print(f"    Model run:   {model_result['n_steps']:3d} steps  "
              f"EEF err: {model_error_display}  ({t_model:.1f}s)  "
              f"switch at step {switch_step}  "
              f"Success: {model_result['success']}  ")
        if model_result['switching'] is not None:
            for turn in model_result['switching']['turns']:
                extra = {k: v for k, v in turn.items() if k not in ('turn', 'actor', 'start', 'end', 'steps', 'reason')}
                print(f"    Turn {turn['turn']} {turn['actor']:5s} steps {turn['start']}-{turn['end']} "
                      f"({turn['reason']}) {extra if extra else ''}")
        if model_result['task_context_selection'] is not None:
            selected = model_result['task_context_selection']
            if selected['strategy'].startswith('oracle_'):
                print(f'    PRIVILEGED task oracle: {selected["strategy"]}, replaced={selected["replaced"]}, source={selected["source_step"]}')
            else:
                print(f'    Selected task snapshot: observation {selected["selected_step"]}, '
                      f'score={selected["selected_score"]}, records={len(selected["updates"])}')
        if model_result['task_estimation'] is not None:
            task_summary = model_result['task_estimation']
            print(f'    Actual task: {task_summary["actual_task"]}')
            for point in ('initial','handover','last_reference','final'):
                estimate = task_summary['checkpoints'][point]
                if estimate is not None:
                    inferred = estimate['inferred']
                    print(f'    Task estimate {point} (step {estimate["step"]}): '
                          f'{inferred["predicted_task"]}; correct={inferred["correct"]}; '
                          f'score={inferred["top1_probability"]:.3f} (uncalibrated)')
        # Diagnostic: action magnitude comparison
        mag_model = model_result.get("action_magnitude_model", 0.0)
        mag_dataset = model_result.get("action_magnitude_dataset", 0.0)
        if mag_dataset is not None and mag_dataset > 0:
            scale_ratio = mag_model / mag_dataset
            print(f"    Action magnitudes: model={mag_model:.4f}  "
                  f"dataset={mag_dataset:.4f}  ratio={scale_ratio:.3f}")
            if scale_ratio < 0.5:
                print(f"    ⚠️  Model output is {scale_ratio:.1%} of dataset action scale")

        # Record executed simulator commands, predictions and phase-specific
        # success even when video/plots are disabled.
        np.savez_compressed(Path(args.out_dir) / f'{ep_key}_rollout.npz',
            executed_actions=model_result['executed_actions'],
            predicted_actions=model_result['stored_actions'],
            sim_positions=model_result['sim_positions'],
            position_errors=model_result['errors'],
            replay_position_errors=replay_result['errors'],
            initial_sim_state=initial_sim_state,
            switch_step=model_result['switch_step'],
            step_actor=model_result['step_actor'], absolute_rows=model_result['absolute_rows'],
            turn_starts=np.asarray([t['start'] for t in (model_result['switching'] or {}).get('turns', [])], dtype=np.int64),
            turn_actors=np.asarray([t['actor'] for t in (model_result['switching'] or {}).get('turns', [])], dtype='U6'))
        if model_result['task_estimation_trace'] is not None:
            model_result['task_estimation_trace'].save(Path(args.out_dir)/f'{ep_key}_task_estimates')

        # ── Save video (3-panel side-by-side) ──
        if args.save_video:
            try:
                # Get dataset frames (agentview camera, numpy uint8)
                dataset_frames = _extract_dataset_frames(
                    traj, max_steps=model_result['n_steps'],
                    target_camera="image",  # agentview
                    flip_vertical=False,
                    flip_horizontal=False,
                )
                video_path = os.path.join(
                    args.out_dir, f"{ep_key}_{args.libero_suite}.mp4",
                )
                save_video_3panel(
                    dataset_frames=dataset_frames,
                    replay_frames=replay_result["frames"],
                    model_frames=model_result["frames"],
                    out_path=video_path,
                    fps=20,
                    switch_step=switch_step,
                    turns=(model_result['switching'] or {}).get('turns'),
                )
                print(f"    Video: {video_path}")
            except Exception as e:
                print(f"    ⚠️  Failed to save video: {e}")

        # ── Save trajectory plot ──
        if args.plot and len(model_result["sim_positions"]) > 0:
            try:
                t_arr = np.arange(len(model_result["sim_positions"]))
                # fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
                # for i, (ax, name) in enumerate(zip(axes, ["x", "y", "z"])):
                #     ax.plot(t_arr, model_result["sim_positions"][:, i],
                #             label="model_sim", color="C0")
                #     if len(replay_result["sim_positions"]) == len(t_arr):
                #         ax.plot(t_arr, replay_result["sim_positions"][:, i],
                #                 label="replay_sim", color="C2", alpha=0.6)
                #     if traj["poses"] is not None:
                #         ax.plot(t_arr[:len(traj["poses"])],
                #                 traj["poses"][:len(t_arr), i],
                #                 label="expert (dataset)", color="C1", linestyle="--")
                #     ax.set_ylabel(f"pos_{name}")
                #     ax.legend()
                # axes[0].set_title(
                #     f"{ep_key} — {task_name} (alpha={args.alpha})"
                # )
                # axes[-1].set_xlabel("timestep")
                
                fig, axes = plt.subplots(7, 1, figsize=(13, 10), sharex=True)
                for i, (ax, name) in enumerate(zip(axes, ["x", "y", "z", "ax", "ay", "az", "gripper"])):
                    ax.plot(t_arr, model_result["stored_actions"][:, i],
                            label="model_sim", color="C0")
                    # if len(traj["actions"]) == len(t_arr):
                    ax.plot(t_arr, replay_result["expert_actions"][:, i],
                            label="replay_sim", color="C2", alpha=0.6)
                    if model_result['switching'] is not None:
                        for turn in model_result['switching']['turns']:
                            if turn['start'] > 0:
                                ax.axvline(x=turn['start'], color='red', linestyle='--')
                            if turn['actor'] == 'xvla':
                                ax.axvspan(turn['start'], turn['end'], color='gray', alpha=.1)
                    else:
                        ax.axvline(x=switch_step, color='red', linestyle='--')
                    ax.set_ylabel(f"action_{name}")
                    ax.legend()  
                axes[0].set_title(
                    f"{ep_key} — {task_name} " + (
                        '(turns at t=' + ', '.join(str(t['start']) for t in model_result['switching']['turns']) + ')'
                        if model_result['switching'] is not None else f"(switch at t={switch_step})")
                )
                axes[-1].set_xlabel("timestep")      
                fig.tight_layout()
                plot_path = os.path.join(args.out_dir, f"{ep_key}_mujoco_traj.png")
                fig.savefig(plot_path)
                plt.close(fig)
                print(f"    Plot: {plot_path}")
            except Exception as e:
                print(f"    ⚠️  Failed to save plot: {e}")

        # Track aggregate
        mujoco_results.append({
            "episode": ep_key,
            "task_name": task_name,
            "n_steps": model_result["n_steps"],
            "memory_intervention":args.memory_intervention,
            "episode_seed":episode_seed,
            "reference_steps": reference_steps,
            "mean_error_replay": eef_err_replay,
            "mean_error_model": eef_err_model,
            "success": model_result["success"],
            "episode_success": model_result['episode_success'],
            "success_before_handover": model_result['success_before_handover'],
            "success_after_handover": model_result['success_after_handover'],
            "first_success_step": model_result['first_success_step'],
            "policy_eligible": model_result['policy_eligible'],
            "switch_step": model_result['switch_step'],
            "task_context_mode": model_result['task_context_mode'],
            "task_context_selection": model_result['task_context_selection'],
            "termination_reason": model_result['termination_reason'],
            "task_estimation": model_result['task_estimation'],
            "replay_check": replay_check,
            "status": 'evaluated',
            "switching": model_result['switching'],
            "partner_noise": model_result['partner_noise'],
            "mean_error_after_handover": _error_after_handover(model_errors, switch_step, model_result['switching']),
            "policy_task_text": policy_task_text,
            **({"goal_first_step": model_result['goal_first_step']} if goal_matrix is not None else {}),
        })
        progress_path = Path(args.out_dir) / "episode_results.json"
        progress_temporary = progress_path.with_suffix(".json.tmp")
        progress_temporary.write_text(json.dumps({"episodes": mujoco_results,
                                                "requested_episodes": len(episodes)}, indent=2))
        progress_temporary.replace(progress_path)

        try:
            if env is not None and hasattr(env, "close"):
                env.close()
        except Exception:
            pass

    # ── Aggregate MuJoCo metrics ──
    if mujoco_results:
        replay_errs = [r['mean_error_replay'] for r in mujoco_results
                       if r['mean_error_replay'] is not None and np.isfinite(r['mean_error_replay'])]
        model_errs = [r['mean_error_model'] for r in mujoco_results
                      if r['mean_error_model'] is not None and np.isfinite(r['mean_error_model'])]
        print(f"\n{'='*68}")
        print(f"=== MuJoCo Aggregate (alpha={args.alpha}) ===")
        print(f"{'='*68}")
        if replay_errs:
            print(f"  Replay EEF err:  {np.mean(replay_errs):.4f} m  (n={len(replay_errs)})")
        if model_errs:
            print(f"  Model  EEF err:  {np.mean(model_errs):.4f} m  (n={len(model_errs)})")
        print(f"\n  Per-episode:")
        
        for r in mujoco_results:
            tn = r.get("task_name", "?")
            print(f"    {tn[:50]:<50}  "
                  f"replay={r['mean_error_replay']}  "
                  f"model={r['mean_error_model']}  "
                  f"steps={r['n_steps']}")

        eligible_results = [r for r in mujoco_results if r['policy_eligible']]
        per_task_success = summarize_task_success(eligible_results)
        success_count = sum(task["success_count"] for task in per_task_success.values())
        evaluation_complete = len(mujoco_results) == len(episodes)
        expert_replay_all_passed = all(r['replay_check']['valid'] for r in mujoco_results)
        rate = f'{success_count}/{len(eligible_results)}' if eligible_results else None
        evaluated_results = [r for r in mujoco_results if r['status'] == 'evaluated']
        episode_success_count = sum(bool(r['episode_success']) for r in evaluated_results)
        print("\n  Per-task success:")
        for task_name, counts in per_task_success.items():
            print(f"    {task_name}: {counts['success_count']}/{counts['n_episodes']} "
                  f"({counts['success_rate']:.1%})")
        print(f'\n  Policy success: {rate}; all requested episodes completed: {evaluation_complete}')
        print(f'  Expert replay checks all passed: {expert_replay_all_passed} (informational)')

        # Save JSON summary
        summary = {
            "policy_type": args.policy_type,
            "policy_metadata": getattr(model, "metadata", {}),
            "evaluation_args": vars(args),
            "evaluation_protocol": evaluation_protocol,
            "task_code": task_code_summary(args, donor_map),
            "evaluation_kind": ('privileged oracle-context diagnostic' if task_oracle_bank is not None else
                                'expert replay validation' if args.replay_only else 'policy rollout'),
            "evaluation_complete": evaluation_complete,
            "expert_replay_all_passed": expert_replay_all_passed,
            "qualified": evaluation_complete,  # Deprecated compatibility alias; no replay gating.
            "replay_pass_count": sum(r['replay_check']['valid'] for r in mujoco_results),
            "requested_episodes": len(episodes),
            "n_policy_episodes": len(eligible_results),
            "n_evaluated_episodes": len(evaluated_results),
            "episode_success_count": episode_success_count,
            "episode_success_rate": (f'{episode_success_count}/{len(evaluated_results)}'
                                     if evaluated_results else None),
            "expert_completed_episodes": sum(bool(r.get('success_before_handover')) for r in mujoco_results),
            "checkpoint": args.checkpoint,
            "data": args.data,
            "alpha": args.alpha,
            "rotation_convention": args.rotation_convention,
            "n_episodes": len(mujoco_results),
            "success_count": success_count,
            "success_rate": rate,
            "diagnostic_success_rate": rate,
            "per_task_success": per_task_success,
            "task_estimation": summarize_task_estimation(mujoco_results),
            "switching_summary": (summarize_switching(evaluated_results) if args.protocol == 'switching' else None),
            "episodes": mujoco_results,
            "aggregate": {
                "mean_replay_err": float(np.mean(replay_errs)) if replay_errs else None,
                "mean_model_err": float(np.mean(model_errs)) if model_errs else None,
            },
        }
        # Keep corrected protocol results separate from historical sidecars.
        summary_path = Path(args.out_dir) / 'result.json'
        # Atomic: a run killed mid-write leaves no truncated result.json (launchers treat it as finished).
        summary_temporary = summary_path.with_suffix('.json.tmp')
        with open(summary_temporary, "w") as f:
            json.dump(summary, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(summary_temporary, summary_path)
        print(f"\n  Summary written to: {summary_path}")

        quick_summary,quick_paths = write_evaluation_summary(summary_path)
        print('\n'+render_evaluation_summary(quick_summary,detailed=False))
        print('  Quick summaries: '+', '.join(str(path) for path in quick_paths))

        # Optional: save per-step timing log for action-horizon benchmarks
        if args.save_timing and all_timing_logs:
            from pathlib import Path as _Path
            timing_path = _Path(args.save_timing)
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            with open(timing_path, "w") as f:
                json.dump(all_timing_logs, f, indent=2)
            print(f"  Timing log written to: {timing_path} ({len(all_timing_logs)} episodes)")

    _live_view_close()


if __name__ == "__main__":
    main()
