"""Expert-prefix datasets whose actions use a different OSC control mode.

ALIGN's LIBERO HDF5 stores delta OSC actions. An expert dataset recorded from a
policy that commands absolute OSC goals (native X-VLA) cannot be expressed as
delta actions without clipping, so it stores the executed absolute commands and
declares ``meta/action_space = "absolute_osc"``. The evaluator then executes the
expert steps with the absolute controller and switches back to delta control
before the evaluated policy acts.

Absolute action rows are ``[x, y, z, rx, ry, rz, gripper]`` in the simulator
world frame (axis-angle orientation). The gripper column keeps ALIGN's dataset
convention (0=closed, 1=open), like the delta datasets.
"""
from contextlib import contextmanager

import numpy as np

DELTA_OSC = 'delta_osc'
ABSOLUTE_OSC = 'absolute_osc'
ACTION_SPACES = (DELTA_OSC, ABSOLUTE_OSC)


def _decode(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def dataset_action_space(h5):
    """Datasets without the marker are ALIGN's historical delta-action files."""
    meta = h5.get('meta')
    if meta is None or 'action_space' not in meta:
        return DELTA_OSC
    space = _decode(meta['action_space'][()])
    if space not in ACTION_SPACES:
        raise ValueError(f'Unknown expert dataset action space: {space}')
    return space


def osc_controllers(env):
    controllers = [robot.controller for robot in env.robots]
    for controller in controllers:
        if getattr(controller, 'control_dim', None) != 6 or not hasattr(controller, 'use_delta'):
            raise ValueError('Absolute expert actions require a 6-D OSC pose controller')
    return controllers


def set_osc_absolute(env, enabled):
    """robosuite rebuilds controllers on reset, so call this after every reset."""
    for controller in osc_controllers(env):
        controller.use_delta = not enabled


@contextmanager
def osc_delta_mode(env):
    """Temporarily expose delta mode, e.g. to convert a policy action, without stepping."""
    controllers = osc_controllers(env)
    previous = [controller.use_delta for controller in controllers]
    for controller in controllers:
        controller.use_delta = True
    try:
        yield
    finally:
        for controller, value in zip(controllers, previous):
            controller.use_delta = value


def pad_expert_actions(actions, length, action_space):
    """Hold the last command after the expert ends.

    A zero row means "do not move" only for delta actions; for absolute goals it
    would command the world origin, so absolute rows repeat the final goal.
    """
    if action_space not in ACTION_SPACES:
        raise ValueError(f'Unknown expert action space: {action_space}')
    actions = np.asarray(actions)[:length].copy()
    if len(actions) >= length:
        return actions
    if action_space == ABSOLUTE_OSC:
        pad = np.repeat(actions[-1:], length - len(actions), axis=0)
    else:
        pad = np.zeros((length - len(actions), actions.shape[1]), dtype=actions.dtype)
        pad[:, 6] = actions[-1, 6]
    return np.concatenate([actions, pad], axis=0)


def dataset_gripper_from_simulator(command):
    """Simulator Panda polarity (+1 closed, -1 open) -> dataset 0=closed, 1=open."""
    command = float(command)
    if command not in (-1., 1.):
        raise ValueError('Expected a binary simulator gripper command')
    return 1. if command < 0 else 0.
