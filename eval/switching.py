"""Turn-taking ("switching") evaluation: live X-VLA and ALIGN alternate control.

Turns, all within one simulator rollout and one ``--max-steps`` budget:

1. X-VLA (native absolute OSC, live): approaches the object. Ends at the first
   step where X-VLA's queued chunk shows its next gripper-close command
   ``close_margin`` steps ahead or fewer, or at ``int(first_fraction * L)``,
   whichever comes first (``L`` = estimated episode length).
2. ALIGN (delta OSC): grasps. Ends after ALIGN has executed ``grasp_steps``
   consecutive closed-gripper commands. If that never happens, ALIGN keeps
   control to the end (no X-VLA rescue).
3. X-VLA, restarted with a fresh chunk: ``return_steps`` steps toward the goal.
4. ALIGN until task success or the step limit.

X-VLA's chunks are only visible one chunk (30 actions) ahead: a close command
that first appears early in a freshly predicted chunk is seen with fewer than
``close_margin`` steps to spare. The realised margin is recorded.

Schedules (``--switching-schedule``):
  ``full``        the four turns above (default).
  ``no_return``   baseline: turns 1-2 only; ALIGN grasps and finishes alone (the
                  step its grasp count is reached is still recorded).
  ``xvla_grasp``  baseline: X-VLA approaches AND grasps; it hands over once it has
                  executed ``grasp_steps`` consecutive closed commands (or at the
                  turn-1 cap when no close is in its lookahead), then ALIGN finishes.
  ``live_handover`` live counterpart of the recorded-prefix handover: X-VLA acts for
                  exactly the turn-1 cap (no close-ahead trigger), then ALIGN finishes
                  alone. Use with ``first_steps`` when no recorded partner rollout exists.

Turn-1 cap: ``int(first_fraction * L)`` by default, or a fixed ``first_steps`` (steps from
the episode start) when given; a fixed cap needs no estimated episode length.

Task context (ALIGN):
  ``refresh``: snapshot at turn 2; resume inference at turn 3; snapshot again at
               turn 4, so the snapshot ALIGN finishes with has seen X-VLA's move.
  ``fixed``:   snapshot at turn 2 only; turns 3-4 reuse it.
  ``dynamic``: never snapshot; the student's task inference keeps updating from every
               observation in every turn (``--task-context-mode dynamic``).
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

XVLA, ALIGN = 'xvla', 'align'
CONTEXT_MODES = ('refresh', 'fixed', 'dynamic')
SCHEDULES = ('full', 'no_return', 'xvla_grasp', 'live_handover')


@dataclass
class SwitchingConfig:
    estimated_length: int
    first_fraction: float = .4
    close_margin: int = 10
    grasp_steps: int = 10
    return_steps: int = 10
    context: str = 'refresh'
    schedule: str = 'full'
    length_source: str = 'expert dataset episode length'
    first_steps: Optional[int] = None

    def __post_init__(self):
        if self.estimated_length < 1:
            raise ValueError('Estimated episode length must be positive')
        if not 0 < self.first_fraction <= 1:
            raise ValueError('first_fraction must be in (0, 1]')
        if self.first_steps is not None and self.first_steps < 1:
            raise ValueError('first_steps must be a positive step count')
        if min(self.close_margin, self.grasp_steps, self.return_steps) < 0 or self.grasp_steps < 1 \
                or self.return_steps < 1:
            raise ValueError('Switching step counts must be positive (close margin nonnegative)')
        if self.context not in CONTEXT_MODES:
            raise ValueError(f'Unknown switching context mode {self.context!r}')
        if self.schedule not in SCHEDULES:
            raise ValueError(f'Unknown switching schedule {self.schedule!r}')

    @property
    def first_turn_cap(self):
        if self.first_steps is not None:
            return int(self.first_steps)
        return int(self.first_fraction * self.estimated_length)


@dataclass
class Turn:
    actor: str
    start: int
    end: Optional[int] = None
    reason: Optional[str] = None
    info: dict = field(default_factory=dict)


class SwitchingController:
    """Decides who acts each step and supplies live X-VLA actions.

    ``xvla_policy`` follows ``eval.eval_xvla_libero_native.NativeChunkPolicy``:
    ``reset()``, ``step(obs, task_text, env)`` returning a simulator action
    ``[x, y, z, rx, ry, rz, +1 closed / -1 open]``, and a ``queue`` deque of the
    remaining queued actions after the one returned.
    """

    def __init__(self, config: SwitchingConfig, xvla_policy, task_text: str):
        if not task_text:
            raise ValueError('X-VLA needs the task instruction')
        self.config, self.policy, self.task_text = config, xvla_policy, task_text
        self.turns: List[Turn] = []
        self.closed_run = 0
        self.xvla_closed_run = 0
        self._pending_xvla = None
        self._xvla_open = True

    # -- state -------------------------------------------------------------
    @property
    def turn(self) -> Optional[Turn]:
        return self.turns[-1] if self.turns else None

    @property
    def turn_index(self) -> int:
        return len(self.turns)

    @property
    def actor(self) -> Optional[str]:
        return self.turn.actor if self.turn else None

    @property
    def first_handover(self) -> Optional[int]:
        return self.turns[1].start if len(self.turns) > 1 else None

    def _start(self, actor, step, **info):
        if self.turn is not None:
            self.turn.end = step
        self.turns.append(Turn(actor, step, info=info))
        if actor == XVLA:
            self.policy.reset()  # fresh chunk; first call uses the measured pose
            self._pending_xvla = None
        else:
            self.closed_run = 0

    def _end(self, reason, **info):
        self.turn.reason = reason
        self.turn.info.update(info)

    # -- per step ----------------------------------------------------------
    def begin_step(self, step, obs, env):
        """Return the transition that happens before acting at ``step``.

        One of None, 'start_xvla' (turn 1), 'to_align' (turns 2/4) or
        'to_xvla' (turn 3). For X-VLA turns the action to execute is then
        available from ``xvla_action()``.
        """
        if not self.turns:
            self._start(XVLA, step)
            transition = 'start_xvla'
        else:
            transition = None
        index, turn = self.turn_index, self.turn
        schedule = self.config.schedule
        if schedule == 'xvla_grasp' and index == 1 and self.xvla_closed_run >= self.config.grasp_steps:
            self._end('xvla_held_close', closed_steps=self.xvla_closed_run)
            self._start(ALIGN, step)
            return 'to_align'
        if (schedule == 'no_return' and turn.actor == ALIGN and self.closed_run >= self.config.grasp_steps
                and 'grasp_completed_step' not in turn.info):
            turn.info['grasp_completed_step'] = step  # baseline: record, but keep ALIGN in control
        if schedule == 'full' and turn.actor == ALIGN and index == 2 and self.closed_run >= self.config.grasp_steps:
            self._end('align_held_close', closed_steps=self.closed_run)
            self._start(XVLA, step)
            index, turn, transition = self.turn_index, self.turn, 'to_xvla'
        if turn.actor == XVLA and index == 3 and step - turn.start >= self.config.return_steps:
            self._end('return_steps_done')
            self._start(ALIGN, step)
            return 'to_align'
        if turn.actor == XVLA:
            action = self.policy.step(obs, self.task_text, env)
            if index == 1:
                if schedule == 'xvla_grasp':
                    reason = self._xvla_grasp_cap(step, action)
                elif schedule == 'live_handover':
                    reason = self._fixed_handover(step)
                else:
                    reason = self._first_turn_end(step, action)
                if reason is not None:
                    self._start(ALIGN, step)
                    return 'to_align'
            self._pending_xvla = np.asarray(action, dtype=np.float32).copy()
        return transition

    def _first_turn_end(self, step, action):
        """Look for X-VLA's next close command in this action plus its queue."""
        upcoming = [action] + list(self.policy.queue)
        close_in = next((j for j, a in enumerate(upcoming) if self._xvla_open and a[6] > 0), None)
        cap = self.config.first_turn_cap
        if close_in is not None and close_in <= self.config.close_margin:
            self._end('xvla_close_ahead', close_in_steps=close_in, planned_close_step=step + close_in,
                      lookahead_limited=close_in < self.config.close_margin)
            return 'xvla_close_ahead'
        if step >= cap:
            self._end('first_fraction_cap', cap_step=cap,
                      close_in_steps=close_in, planned_close_step=None if close_in is None else step + close_in)
            return 'first_fraction_cap'
        return None

    def _fixed_handover(self, step):
        """live_handover: hand over exactly at the turn-1 cap, whatever X-VLA plans next."""
        cap = self.config.first_turn_cap
        if step >= cap:
            self._end('first_fraction_cap', cap_step=cap)
            return 'first_fraction_cap'
        return None

    def _xvla_grasp_cap(self, step, action):
        """xvla_grasp baseline: stop at the cap only if X-VLA is not closing or about to close."""
        upcoming = [action] + list(self.policy.queue)
        close_in = next((j for j, a in enumerate(upcoming) if a[6] > 0), None)
        cap = self.config.first_turn_cap
        if step >= cap and self._xvla_open and close_in is None:
            self._end('first_fraction_cap', cap_step=cap, close_in_steps=None, planned_close_step=None)
            return 'first_fraction_cap'
        return None

    def xvla_action(self):
        if self.actor != XVLA or self._pending_xvla is None:
            raise RuntimeError('No X-VLA action for this step')
        action, self._pending_xvla = self._pending_xvla, None
        return action

    def end_step(self, step, simulator_gripper):
        """Record the executed simulator gripper command (+1 closed)."""
        closed = float(simulator_gripper) > 0
        if self.actor == XVLA:
            self._xvla_open = not closed
            self.xvla_closed_run = self.xvla_closed_run + 1 if closed else 0
            if closed and self.turn_index == 3:
                self.turn.info['closed_steps'] = self.turn.info.get('closed_steps', 0) + 1
            elif not closed and self.turn_index == 3:
                self.turn.info['opened_steps'] = self.turn.info.get('opened_steps', 0) + 1
        else:
            self.closed_run = self.closed_run + 1 if closed else 0

    def summary(self, n_steps, first_success_step=None):
        turns = []
        for i, turn in enumerate(self.turns):
            end = turn.end if turn.end is not None else n_steps
            reason = turn.reason or ('task_success' if first_success_step is not None else 'max_steps')
            turns.append(dict(turn=i + 1, actor=turn.actor, start=turn.start, end=end, steps=end - turn.start,
                              reason=reason, **turn.info))
        success_turn = None
        if first_success_step is not None and first_success_step >= 0:
            success_turn = next((t for t in turns if t['start'] <= first_success_step < t['end']), turns[-1])
        schedule = self.config.schedule
        if schedule == 'full':
            grasp, final = len(turns) >= 3, len(turns) >= 4
        elif schedule == 'no_return':
            grasp = len(turns) >= 2 and 'grasp_completed_step' in turns[1]
            final = len(turns) >= 2
        else:
            grasp, final = None, len(turns) >= 2  # X-VLA grasps in this baseline
        return dict(
            config=dict(schedule=schedule,
                        estimated_length=self.config.estimated_length, length_source=self.config.length_source,
                        first_fraction=self.config.first_fraction, first_turn_cap=self.config.first_turn_cap,
                        close_margin=self.config.close_margin, grasp_steps=self.config.grasp_steps,
                        return_steps=self.config.return_steps, context=self.config.context),
            turns=turns,
            reached_final_align_turn=final,
            align_grasp_completed=grasp,
            success_turn=None if success_turn is None else success_turn['turn'],
            success_actor=None if success_turn is None else success_turn['actor'],
        )
