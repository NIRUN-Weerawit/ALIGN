"""Phase 2 task-code interventions for eval/eval_libero_v4_trajectory.py.

``--task-code`` decides what the POLICY is told about the task; nothing else changes:

* ``correct`` (default): the true instruction (the evaluator's usual behaviour).
* ``wrong``: the donor task's instruction from a pre-registered derangement
  (``configs/phase2/wrong_task_donors.json``). Needs a bag-text checkpoint.
* ``null``: the ACI head hides its task + execution slots (``head.null_task_context``),
  as the stripped ``baseline_*``/``bc_*`` heads always do. The text payload is still
  encoded from the true instruction because the slots are masked, so its value cannot matter.

The X-VLA partner (switching), the expert prefix and success always keep the TRUE task.

``--cfg-weight W`` sets the classifier-free guidance weight ``head.guidance_weight``
(eps = eps_null + W (eps_code - eps_null)); W != 1 needs the correct code and a checkpoint
trained with task-context dropout.

The checkpoint's ``task_context_dropout`` is recorded in result.json (``task_code.
checkpoint_task_context_dropout``). ``null`` on a checkpoint trained without dropout is allowed
(a diagnostic on older checkpoints) but warned about: that head never saw hidden slots.

``--record-goal-matrix`` evaluates the BDDL goal of every LIBERO-Goal task on the live
simulator at reset and after every executed step, and records per episode the first step at
which each task's goal held: -1 at reset, otherwise the 0-based index of the step after which
it held (the evaluator's ``first_success_step`` convention); ``None`` if it never held before
the rollout ended. The rollout still stops on the TRUE task's success.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

TASK_CODES = ('correct', 'wrong', 'null')
DEFAULT_DONOR_MAP = 'configs/phase2/wrong_task_donors.json'
REPO_ROOT = Path(__file__).resolve().parent.parent

# The 10 LIBERO-Goal instructions exactly as the datasets store them (first element of the
# JSON ``texts`` list). Each has a BDDL file of the same name under bddl_files/libero_goal.
LIBERO_GOAL_INSTRUCTIONS = (
    'open the middle drawer of the cabinet',
    'open the top drawer and put the bowl inside',
    'push the plate to the front of the stove',
    'put the bowl on the plate',
    'put the bowl on the stove',
    'put the bowl on top of the cabinet',
    'put the cream cheese in the bowl',
    'put the wine bottle on the rack',
    'put the wine bottle on top of the cabinet',
    'turn on the stove',
)


def normalize_instruction(text) -> str:
    """Canonical lookup form of an instruction.

    Accepts the plain instruction (what ``load_trajectory`` returns as ``traj["text"]``), a
    raw dataset ``texts`` value (JSON list whose first element is the instruction, as str or
    bytes), or a BDDL-style name with underscores. Lower-cases and collapses whitespace.
    """
    if isinstance(text, bytes):
        text = text.decode()
    if not isinstance(text, str):
        raise TypeError(f'Instruction must be a string, got {type(text).__name__}')
    value = text.strip()
    if value.startswith('['):
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], str):
            value = parsed[0]
    return ' '.join(value.replace('_', ' ').lower().split())


def resolve_donor_map_path(path) -> Path:
    """The path as given; a relative path that does not exist falls back to the repo root."""
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    rooted = REPO_ROOT / candidate
    return rooted if rooted.exists() else candidate


@dataclass(frozen=True)
class DonorMap:
    """Pre-registered wrong-task map: normalized true instruction -> donor instruction."""
    path: str
    sha256: str
    donors: Dict[str, str]

    def donor_for(self, instruction) -> str:
        key = normalize_instruction(instruction)
        if key not in self.donors:
            raise KeyError(f'Donor map {self.path} has no entry for instruction {instruction!r}')
        return self.donors[key]

    def check_covers(self, instructions: Iterable) -> None:
        missing = sorted({normalize_instruction(text) for text in instructions} - set(self.donors))
        if missing:
            raise ValueError(f'Donor map {self.path} does not cover evaluated instruction(s) {missing}')


def validate_derangement(pairs: Dict[str, str]) -> None:
    """Normalized key -> normalized value must be a permutation of the keys with no fixed point."""
    fixed = sorted(key for key, value in pairs.items() if key == value)
    if fixed:
        raise ValueError(f'Donor map is not a derangement: {fixed} map to themselves')
    unknown = sorted(set(pairs.values()) - set(pairs))
    if unknown:
        raise ValueError(f'Donor map is not a derangement: donor(s) {unknown} are not tasks of the map')
    counts: Dict[str, int] = {}
    for value in pairs.values():
        counts[value] = counts.get(value, 0) + 1
    reused = sorted(value for value, count in counts.items() if count > 1)
    if reused:
        raise ValueError(f'Donor map is not a derangement: donor(s) {reused} are used more than once')


def load_donor_map(path) -> DonorMap:
    """Load and validate a donor map JSON object; keys starting with '_' are comments."""
    resolved = resolve_donor_map_path(path)
    try:
        raw = resolved.read_bytes()
    except OSError as error:
        raise ValueError(f'Cannot read donor map {path}: {error}') from error
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise ValueError(f'Donor map {path} is not valid JSON: {error}') from error
    if not isinstance(data, dict):
        raise ValueError(f'Donor map {path} must be a JSON object mapping instruction -> donor')
    donors: Dict[str, str] = {}
    normalized: Dict[str, str] = {}
    for key, value in data.items():
        if key.startswith('_'):
            continue
        if not isinstance(value, str) or not value.strip() or not key.strip():
            raise ValueError(f'Donor map {path}: entry {key!r} must map to a nonempty instruction string')
        true_key, donor_key = normalize_instruction(key), normalize_instruction(value)
        if true_key in donors:
            raise ValueError(f'Donor map {path}: duplicate task {key!r} after normalization')
        donors[true_key] = value.strip()
        normalized[true_key] = donor_key
    if len(donors) < 2:
        raise ValueError(f'Donor map {path} needs at least two tasks')
    validate_derangement(normalized)
    return DonorMap(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), donors=donors)


def _has_aci_task_slots(saved_cfg: dict) -> bool:
    return bool(saved_cfg.get('task_context_config') and saved_cfg.get('task_context_fusion') == 'aci'
                and saved_cfg.get('head_type') in ('diffusion', 'flow_matching')
                and not saved_cfg.get('task_context_strip_tokens', False))


def validate_task_code_args(args, saved_cfg: dict) -> None:
    """Checkpoint-config checks before any episode, simulator or model work (raises ValueError)."""
    mode, weight = args.task_code, args.cfg_weight
    # Recorded in result.json by task_code_summary; None for non-ALIGN policies (no saved config).
    args.checkpoint_task_context_dropout = (checkpoint_task_context_dropout(saved_cfg)
                                            if args.policy_type == 'align' else None)
    if mode not in TASK_CODES:
        raise ValueError(f'--task-code must be one of {TASK_CODES}')
    if not (isinstance(weight, (int, float)) and math.isfinite(weight) and weight >= 0):
        raise ValueError('--cfg-weight must be finite and nonnegative')
    intervened = mode != 'correct' or weight != 1.
    if intervened and (args.policy_type != 'align' or args.replay_only):
        raise ValueError('--task-code wrong/null and --cfg-weight != 1 apply to an ALIGN policy rollout')
    if args.record_goal_matrix:
        if args.replay_only:
            raise ValueError('--record-goal-matrix records policy rollouts; replay-only has none')
        if args.physics_backend != 'mujoco':
            raise ValueError('--record-goal-matrix is supported with --physics-backend mujoco only')
    if mode == 'wrong':
        if args.task_text is not None:
            raise ValueError('--task-code wrong takes the donor from the episode instruction; omit --task-text')
        if not saved_cfg.get('task_context_bag_text', False):
            raise ValueError('--task-code wrong needs a text-coded checkpoint (task_context_bag_text)')
    if mode == 'null' and not _has_aci_task_slots(saved_cfg):
        raise ValueError('--task-code null needs an ACI diffusion/flow head with task slots '
                         '(task_context_fusion aci, not a stripped baseline_*/bc_* checkpoint)')
    if weight != 1.:
        if mode != 'correct':
            raise ValueError('--cfg-weight != 1 guides toward the correct code; use it with --task-code correct')
        if not _has_aci_task_slots(saved_cfg):
            raise ValueError('--cfg-weight != 1 needs an ACI diffusion/flow head with task slots')
        if not checkpoint_task_context_dropout(saved_cfg) > 0.:
            raise ValueError('--cfg-weight != 1 needs a checkpoint trained with --task-context-dropout > 0 '
                             f'(this checkpoint has task_context_dropout={saved_cfg.get("task_context_dropout", 0.)})')
    if mode == 'null' and not checkpoint_task_context_dropout(saved_cfg) > 0.:
        # Allowed: a legitimate diagnostic on older checkpoints, but not the null code the O arms train.
        print('WARNING: --task-code null on a checkpoint trained with task_context_dropout='
              f'{checkpoint_task_context_dropout(saved_cfg):g}: out-of-distribution null code, the head never saw '
              'hidden task/execution slots in training. Recorded as task_code.checkpoint_task_context_dropout.',
              file=sys.stderr, flush=True)


def checkpoint_task_context_dropout(saved_cfg: dict) -> float:
    """The checkpoint's task-context dropout; a missing key means the run predates the flag (0, as the loader)."""
    return float(saved_cfg.get('task_context_dropout', 0.) or 0.)


def model_uses_task_text(model) -> bool:
    """Same condition run_model_in_sim uses to encode the instruction (or XVLA's text input)."""
    return bool(getattr(model, 'text_condition', None) is not None
                or getattr(model, 'task_context_bag_text', False)
                or hasattr(model, 'predict_sim_action_chunk'))


def apply_task_code(model, args, donor_map: Optional[DonorMap] = None) -> None:
    """Validate the loaded model against the task code, then set the head controls once."""
    mode, weight = args.task_code, float(args.cfg_weight)
    head = getattr(model, 'intention_head', None)
    aci = head is not None and hasattr(head, 'null_task_context') and hasattr(head, 'guidance_weight')
    if mode == 'wrong':
        if not getattr(model, 'task_context_bag_text', False):
            raise ValueError('--task-code wrong needs a text-coded model (task_context_bag_text)')
        if donor_map is None:
            raise ValueError('--task-code wrong needs a donor map')
        vocabulary = getattr(getattr(model, 'text_encoder', None), 'word_to_id', None)
        if vocabulary is not None:
            import re
            unknown = sorted({word for donor in donor_map.donors.values()
                              for word in re.findall(r'[a-z0-9]+', donor.lower()) if word not in vocabulary})
            if unknown:
                raise ValueError(f'Donor instructions use words outside the checkpoint text vocabulary: {unknown}')
    if mode == 'null' or weight != 1.:
        if not aci or getattr(head, 'strip_task_context', False):
            raise ValueError('--task-code null / --cfg-weight != 1 need an ACI head with task slots')
    if weight != 1. and not float(getattr(head, 'task_context_dropout', 0.)) > 0.:
        raise ValueError('--cfg-weight != 1 needs a head trained with task-context dropout > 0')
    if aci:
        head.null_task_context = mode == 'null'
        head.guidance_weight = weight


def policy_task_texts(mode: str, true_text: str, donor_map: Optional[DonorMap] = None) -> Tuple[str, Optional[str]]:
    """(text handed to the policy's text encoder, text recorded as ``policy_task_text``)."""
    if mode == 'wrong':
        if donor_map is None:
            raise ValueError('--task-code wrong needs a donor map')
        donor = donor_map.donor_for(true_text)
        return donor, donor
    if mode == 'null':
        # The payload is masked out of attention; encode the true text only to satisfy the model.
        return true_text, None
    return true_text, true_text


def task_code_summary(args, donor_map: Optional[DonorMap] = None) -> dict:
    """Top-level ``task_code`` block of result.json."""
    return {
        'mode': args.task_code,
        'donor_map': donor_map.path if donor_map is not None else None,
        'donor_map_sha256': donor_map.sha256 if donor_map is not None else None,
        'cfg_weight': float(args.cfg_weight),
        'goal_matrix': bool(args.record_goal_matrix),
        # Set by validate_task_code_args from the saved config; None for non-ALIGN policies.
        'checkpoint_task_context_dropout': getattr(args, 'checkpoint_task_context_dropout', None),
    }


def underlying_bddl_domain(env):
    """The LIBERO BDDL domain behind an OffScreenRenderEnv (``env.env``) or the domain itself."""
    current = env
    for _ in range(6):
        if current is None:
            break
        if hasattr(current, 'object_states_dict') and hasattr(current, '_eval_predicate'):
            return current
        current = getattr(current, 'env', None)
    raise ValueError('Goal matrix needs a LIBERO BDDL environment exposing object_states_dict and _eval_predicate')


class GoalMatrix:
    """First step at which each task's BDDL goal holds on the live simulator.

    ``goals`` maps a canonical instruction to its parsed ``goal_state`` (a conjunction of
    predicates such as ``['on', 'akita_black_bowl_1', 'plate_1']``). A goal already observed
    is not re-evaluated, so the per-step cost falls as goals are reached.
    """

    def __init__(self, goals: Dict[str, Sequence[Sequence[str]]], sources: Optional[Dict[str, str]] = None,
                 known_predicates: Optional[Iterable[str]] = None):
        if not goals:
            raise ValueError('Goal matrix needs at least one task')
        for instruction, goal_state in goals.items():
            if not goal_state or any(len(p) not in (2, 3) for p in goal_state):
                raise ValueError(f'Goal of {instruction!r} must be a nonempty list of unary/binary predicates')
        self.goals = {instruction: [list(p) for p in goal_state] for instruction, goal_state in goals.items()}
        self.sources = dict(sources or {})
        # None: LIBERO's own predicate registry (libero.libero.envs.predicates).
        self.known_predicates = set(known_predicates) if known_predicates is not None else None
        self.first_step: Optional[Dict[str, Optional[int]]] = None
        self._domain = None
        self.seconds = 0.
        self.evaluations = 0

    @classmethod
    def from_bddl(cls, suite: str, instructions: Sequence[str],
                  bddl_path: Callable[[str, str], str]) -> 'GoalMatrix':
        """Parse each task's BDDL with LIBERO's own robosuite_parse_problem."""
        from libero.libero.envs.bddl_utils import robosuite_parse_problem
        goals, sources = {}, {}
        for instruction in instructions:
            path = bddl_path(suite, instruction)
            safe = ''.join(c if c.isalnum() else '_' for c in instruction.lower()).strip('_')
            stem = Path(path).stem.lower()
            # get_bddl_path matches substrings; require the file to be exactly this task
            # (optionally behind a LIBERO scene prefix), never a longer task containing it.
            if not os.path.exists(path) or (stem != safe and not stem.endswith('_' + safe)):
                raise FileNotFoundError(f'Goal matrix: no BDDL file for {instruction!r} in {suite} (got {path})')
            goals[instruction] = robosuite_parse_problem(path)['goal_state']
            sources[instruction] = path
        if len(set(sources.values())) != len(sources):
            raise ValueError('Goal matrix: two instructions resolved to the same BDDL file')
        return cls(goals, sources)

    def bind(self, env) -> None:
        """Check every goal predicate and object exists in this scene; fail loudly otherwise."""
        domain = underlying_bddl_domain(env)
        known = self.known_predicates
        if known is None:
            from libero.libero.envs.predicates import get_predicate_fn_dict
            known = set(get_predicate_fn_dict())
        problems = []
        for instruction, goal_state in self.goals.items():
            for predicate in goal_state:
                if predicate[0] not in known:
                    problems.append(f'{instruction!r}: unknown predicate {predicate[0]!r}')
                missing = [name for name in predicate[1:] if name not in domain.object_states_dict]
                if missing:
                    problems.append(f'{instruction!r}: objects {missing} are not in this scene')
        if problems:
            raise ValueError('Goal matrix cannot evaluate every task on this scene: ' + '; '.join(problems))
        self._domain = domain

    def _holds(self, goal_state) -> bool:
        return all(bool(self._domain._eval_predicate(predicate)) for predicate in goal_state)

    def reset(self, env) -> None:
        """Bind to the episode's environment and evaluate the post-reset state as step -1."""
        self.bind(env)
        self.first_step = {instruction: None for instruction in self.goals}
        self.seconds, self.evaluations = 0., 0
        self.observe(-1)

    def observe(self, step: int) -> None:
        if self.first_step is None:
            raise ValueError('Reset the goal matrix with the episode environment first')
        start = time.perf_counter()
        for instruction, goal_state in self.goals.items():
            if self.first_step[instruction] is None and self._holds(goal_state):
                self.first_step[instruction] = int(step)
        self.seconds += time.perf_counter() - start
        self.evaluations += 1

    def result(self) -> Dict[str, Optional[int]]:
        if self.first_step is None:
            raise ValueError('Goal matrix has not observed an episode')
        return dict(self.first_step)


def check_goal_matrix_true_task(goal_first_step: Dict[str, Optional[int]], true_instruction: str,
                                first_success_step: Optional[int]) -> None:
    """The true task's row must reproduce the evaluator's own success step exactly."""
    key = normalize_instruction(true_instruction)
    rows = {normalize_instruction(name): value for name, value in goal_first_step.items()}
    if key not in rows:
        raise ValueError(f'Goal matrix has no row for the true task {true_instruction!r}')
    if rows[key] != first_success_step:
        raise RuntimeError(f'Goal matrix disagrees with the task predicate for {true_instruction!r}: '
                           f'goal first step {rows[key]} vs first_success_step {first_success_step}')


def check_goal_matrix_tasks(instructions: Iterable, tasks: Sequence[str] = LIBERO_GOAL_INSTRUCTIONS) -> None:
    known = {normalize_instruction(task) for task in tasks}
    unknown = sorted({normalize_instruction(text) for text in instructions} - known)
    if unknown:
        raise ValueError(f'--record-goal-matrix covers the LIBERO-Goal tasks only; evaluated instruction(s) {unknown} are not among them')
