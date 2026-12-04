#!/usr/bin/env python
"""Phase 2 analysis: the oracle-first 2x2 factorial (B0/B1/O0/O1) on LIBERO-Goal.

Reads only raw evaluator outputs, laid out by the Phase 2 launcher as

    EVAL_ROOT/<arm>/train_seed_<s>/<cell>/eval_seed_<e>/result.json      (+ eval_seed_<e>.log)

    arm   B0 (bc, obs + state), B1 (+ history), O0 (+ oracle code), O1 (history + code)
    cell  ho_<f>  handover at f in 0.0 0.1 0.2 0.4;  sw_<f>  switching cap f in 0.2 0.4
          O arms only, f in 0.0 0.2:  ho_<f>__wrong  ho_<f>__null  ho_<f>__cfg<w>  (w in 2 3)

and writes ``tables.md`` and ``stats.json`` to ``--out``.

Success is the per-episode ``success`` flag of result.json: the TRUE task's success credited to the
policy, for every code condition. Optional evaluator fields (``task_code`` block, per-episode
``policy_task_text`` and ``goal_first_step``) are used when present and reported when absent.

Task families follow the pre-registered endpoint list of docs/RESEARCH_PLAN_2026_12_04.md (ambiguous
families bowl, wine, drawer) and reports/task_token_swap_20261202/prepare.py: bowl = the bowl on the
plate / stove / top of the cabinet (15 of the 44 episodes); wine = both wine-bottle tasks (9); drawer =
open the middle drawer + open the top drawer and put the bowl inside (8); others = the remaining three
tasks (12). Gate G1's bowl criterion uses this 15-episode bowl family.

Policy-ineligible episodes (per-episode ``policy_eligible`` false, e.g. the expert prefix already solved
the task; absent in older files = eligible) are kept in every level and contrast with their recorded
``success`` (intent-to-treat on the matched initial states, so results read as k/44); their count is
reported per cell.

Statistics
----------
For an (arm, cell), p[s, e] is the success of episode e under training seed s, averaged over that
seed's eval seeds. Hierarchical bootstrap with B replicates (``numpy.random.default_rng([seed, S, E])``,
one draw per grid shape, shared by every statistic of that shape): each replicate resamples the S
training seeds with replacement and the E episodes (the 44 fixed initial states, clusters) with
replacement. The episodes are the same initial states under every training seed and arm (crossed, not
nested), so by default one episode draw is applied to all resampled seeds (--episode-resampling nested
draws episodes independently per resampled seed instead). The replicate statistic is the mean of
p over the resampled S x E grid; the 95% CI is the 2.5/97.5 percentile. Paired contrasts form the
per-(seed, episode) difference first (pairing by training seed and episode) and resample that, so all
arms of a contrast move together. Training seeds are matched by value; if the arms share no seed
value they are matched by sorted index and the contrast is flagged. Pairing by training seed is used
because, at a given seed, the B, O0 and O1 runs share the episode split, batch order, crop schedule and
per-epoch RNG seeding (scripts/run_intention_ablation.py); only weight initialisation differs (B0/B1
share initialisation inside the B run; O1's head init is not matched to B1's). IQM (Agarwal et al. 2021) is the
25% trimmed mean of the training-seed means (reported with >= 3 seeds; with exactly 3 it equals the
mean) and, rliable-style, of the (training seed x task) success-rate matrix.

Missing data are never dropped silently: every run expected by the layout (arms x training seeds x
cells x eval seeds; seeds inferred from the tree unless given) that is absent, failed, unreadable or
does not hold exactly --n-episodes episodes is listed at the top of tables.md and in stats.json, and
every statistic touching such a cell is flagged partial (computed on what exists).

Usage
-----
    python scripts/phase2/analyze.py --eval-root DIR --out DIR [--donors configs/phase2/wrong_task_donors.json]
        [--bootstrap 10000] [--seed 0] [--train-seeds 42 43 44] [--eval-seeds 42 43 44] [--n-episodes 44]
        [--episode-resampling crossed|nested]
"""
import argparse
import datetime
import hashlib
import json
import math
import re
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DONORS = Path("configs/phase2/wrong_task_donors.json")

ARMS = ("B0", "B1", "O0", "O1")
CODE_ARMS = ("O0", "O1")
ARM_LABEL = OrderedDict([
    ("B0", "bc_no_memory: current obs + state"),
    ("B1", "baseline_no_memory: + history (policy temporal Mamba)"),
    ("O0", "context_no_memory + bag-of-words task code (dropout 0.2), no history"),
    ("O1", "context_no_memory + bag-of-words task code (dropout 0.2) + history"),
])
HANDOVER_FRACS = ("0.0", "0.1", "0.2", "0.4")
SWITCHING_FRACS = ("0.2", "0.4")
CODE_FRACS = ("0.0", "0.2")
CFG_WEIGHTS = (2, 3)
BASE_CELLS = tuple(f"ho_{f}" for f in HANDOVER_FRACS) + tuple(f"sw_{f}" for f in SWITCHING_FRACS)
N_EPISODES = 44

# Pre-registered families (plan endpoint list; as reports/task_token_swap_20261202/prepare.py).
BOWL = ("put the bowl on the plate", "put the bowl on the stove", "put the bowl on top of the cabinet")
WINE = ("put the wine bottle on the rack", "put the wine bottle on top of the cabinet")
DRAWER = ("open the middle drawer of the cabinet", "open the top drawer and put the bowl inside")
OTHERS = ("push the plate to the front of the stove", "put the cream cheese in the bowl", "turn on the stove")
INSTRUCTIONS = tuple(sorted(BOWL + WINE + DRAWER + OTHERS))
FAMILIES = OrderedDict([("bowl", BOWL), ("wine", WINE), ("drawer", DRAWER), ("others", OTHERS)])
FAMILY_OF = {t: fam for fam, tasks in FAMILIES.items() for t in tasks}
PREREGISTERED_DONORS = OrderedDict([
    ("put the bowl on the stove", "put the bowl on the plate"),
    ("put the bowl on the plate", "put the bowl on top of the cabinet"),
    ("put the bowl on top of the cabinet", "open the top drawer and put the bowl inside"),
    ("open the top drawer and put the bowl inside", "put the bowl on the stove"),
    ("put the wine bottle on top of the cabinet", "put the wine bottle on the rack"),
    ("put the wine bottle on the rack", "put the wine bottle on top of the cabinet"),
    ("turn on the stove", "push the plate to the front of the stove"),
    ("push the plate to the front of the stove", "turn on the stove"),
    ("open the middle drawer of the cabinet", "put the cream cheese in the bowl"),
    ("put the cream cheese in the bowl", "open the middle drawer of the cabinet"),
])
GATE_G1 = OrderedDict([("arm", "O1"), ("cell", "ho_0.0"), ("overall_pct", 70.0), ("bowl_pct", 80.0)])
CONTRASTS = OrderedDict([  # name -> terms (arm, weight); evaluated per base cell
    ("history B1-B0", (("B1", 1), ("B0", -1))),
    ("history O1-O0", (("O1", 1), ("O0", -1))),
    ("code O0-B0", (("O0", 1), ("B0", -1))),
    ("code O1-B1", (("O1", 1), ("B1", -1))),
    ("interaction (O1-O0)-(B1-B0)", (("O1", 1), ("O0", -1), ("B1", -1), ("B0", 1))),
])
PAIRING_NOTE = ("Contrasts pair arms by training seed because, at a given seed, the B, O0 and O1 runs share the "
                "episode split, batch order, crop schedule and per-epoch RNG seeding "
                "(`scripts/run_intention_ablation.py`); only weight initialisation differs (B0/B1 share "
                "initialisation inside the B run; O1's head init is not matched to B1's).")
INELIGIBLE_CONVENTION = ("Convention: policy-ineligible episodes stay in every level and contrast with their "
                         "recorded `success` (intent-to-treat on the matched initial states, so results read "
                         "as k/44 like the earlier reports).")
CELL_RE = re.compile(r"^(?P<kind>ho|sw)_(?P<frac>\d+(?:\.\d+)?)"
                     r"(?:__(?P<cond>wrong|null|cfg(?P<w>\d+(?:\.\d+)?)))?$")


def fmt_weight(w):
    """Guidance weight as used in cell names: 2.0 -> '2', 1.5 -> '1.5'."""
    w = float(w)
    return str(int(w)) if w.is_integer() else repr(w)


def code_cells():
    cells = []
    for f in CODE_FRACS:
        cells += [f"ho_{f}__wrong", f"ho_{f}__null"] + [f"ho_{f}__cfg{fmt_weight(w)}" for w in CFG_WEIGHTS]
    return tuple(cells)


def expected_cells(arm):
    return BASE_CELLS + (code_cells() if arm in CODE_ARMS else ())


def parse_cell(name):
    """'ho_0.2__cfg2' -> dict(kind='ho', frac=0.2, base='ho_0.2', condition='correct', cfg_weight=2.0)."""
    m = CELL_RE.match(name)
    if not m:
        return None
    cond, weight = m["cond"] or "correct", 1.0
    if cond.startswith("cfg"):
        cond, weight = "correct", float(m["w"])
    return dict(kind=m["kind"], frac=float(m["frac"]), base=f"{m['kind']}_{m['frac']}", condition=cond,
                cfg_weight=weight)


def normalize_instruction(text):
    """Canonical instruction (as eval/task_code.py normalize_instruction): first element of a JSON list,
    underscores to spaces, lower case, collapsed whitespace. None stays None."""
    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode()
    if isinstance(text, (list, tuple)):
        return normalize_instruction(text[0]) if text else None
    text = str(text).strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, list) and parsed:
            return normalize_instruction(parsed[0])
    return " ".join(text.replace("_", " ").lower().split())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_donor_map(path):
    """Returns (map, info). Accepts a flat {true: donor} JSON ('_'-prefixed keys ignored) or one nested
    under 'donors'/'donor_map'/'map'. Falls back to the pre-registered map (with a warning) if absent."""
    info = OrderedDict(path=None, sha256=None, source=None, warnings=[])
    candidates = [Path(path)] if path is not None else []
    if path is not None and not Path(path).is_absolute():
        candidates.append(REPO / path)
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        info["source"] = "built-in pre-registered map (donor file not found)"
        info["warnings"].append(f"donor map file {path} not found; using the pre-registered map in analyze.py")
        return OrderedDict(PREREGISTERED_DONORS), info
    raw = json.loads(found.read_text())
    if isinstance(raw, dict):
        for key in ("donors", "donor_map", "map"):
            if isinstance(raw.get(key), dict):
                raw = raw[key]
                break
    mapping = OrderedDict((normalize_instruction(k), normalize_instruction(v)) for k, v in raw.items()
                          if not str(k).startswith("_") and isinstance(v, (str, list)))
    info.update(path=str(found), sha256=sha256_file(found), source="file")
    unknown = sorted(t for t in set(mapping) | set(mapping.values()) if t not in INSTRUCTIONS)
    if unknown:
        info["warnings"].append(f"donor map mentions unknown instructions: {unknown}")
    if set(mapping) != set(INSTRUCTIONS):
        info["warnings"].append(f"donor map covers {len(mapping)} instructions, not the 10 LIBERO-Goal tasks")
    if any(k == v for k, v in mapping.items()):
        info["warnings"].append("donor map is not a derangement (some task is its own donor)")
    if len(set(mapping.values())) != len(mapping):
        info["warnings"].append("donor map reuses a donor (not a permutation)")
    if dict(mapping) != dict(PREREGISTERED_DONORS):
        info["warnings"].append("donor map file differs from the pre-registered map in analyze.py")
    return mapping, info


def trim_mean(values, proportion=0.25):
    """scipy.stats.trim_mean semantics: cut int(proportion * n) from each end."""
    x = np.sort(np.asarray([v for v in values if v is not None and np.isfinite(v)], float))
    if x.size == 0:
        return None
    cut = int(proportion * x.size)
    return float(x[cut:x.size - cut].mean())


class Run:
    """One result.json (one arm x training seed x cell x eval seed)."""

    def __init__(self, key, path, data):
        self.arm, self.train_seed, self.cell, self.eval_seed = key
        self.path = Path(path)
        eps = data.get("episodes") or []
        self.ids = [str(e.get("episode")) for e in eps]
        self.tasks = [normalize_instruction(e.get("task_name")) for e in eps]
        self.success = np.array([np.nan if e.get("success") is None else float(bool(e["success"])) for e in eps],
                                float)
        # evaluator field; absent (older files) means eligible
        self.n_ineligible = sum(e.get("policy_eligible", True) is False for e in eps)
        self.has_policy_text = bool(eps) and all("policy_task_text" in e for e in eps)
        self.policy_text = [normalize_instruction(e.get("policy_task_text")) for e in eps]
        self.goals = []
        for e in eps:
            g = e.get("goal_first_step")
            self.goals.append(OrderedDict((normalize_instruction(k), v) for k, v in g.items())
                              if isinstance(g, dict) else None)
        self.switch_step = [e.get("switch_step") for e in eps]
        self.task_code = data.get("task_code") if isinstance(data.get("task_code"), dict) else None
        self.complete_flag = bool(data.get("evaluation_complete", False))
        self.success_count = data.get("success_count")
        self.args = data.get("evaluation_args") or {}
        self.checkpoint = data.get("checkpoint") or self.args.get("checkpoint")
        self.checkpoint_sha = (data.get("evaluation_protocol") or {}).get("checkpoint_sha256")
        self.n = len(eps)
        self.ep_index = None  # filled by Phase2Data

    @property
    def has_goals(self):
        return any(g is not None for g in self.goals)


class Phase2Data:
    """Scans the layout, loads runs, records missing/incomplete runs and consistency warnings."""

    def __init__(self, root, donors, donor_info, n_episodes=N_EPISODES, train_seeds=None, eval_seeds=None):
        self.root = Path(root)
        self.n_episodes = n_episodes
        self.donors, self.donor_info = donors, donor_info
        self.runs = OrderedDict()  # (arm, ts, cell, es) -> Run (complete or incomplete)
        self.problems = []  # missing / failed / incomplete runs
        self.warnings = []
        self.ignored = []
        self._warned = set()
        self._cache = {}
        discovered = self._discover()
        self.train_seeds = sorted(set(train_seeds) if train_seeds else {k[1] for k in discovered})
        self.eval_seeds = sorted(set(eval_seeds) if eval_seeds else {k[3] for k in discovered})
        self.seeds_inferred = dict(train=not train_seeds, eval=not eval_seeds)
        if not self.train_seeds or not self.eval_seeds:
            self.warn("no runs found, so the expected training/eval seeds cannot be inferred; pass --train-seeds "
                      "and --eval-seeds to list the expected runs")
        expected = [(a, ts, c, es) for a in ARMS for ts in self.train_seeds for c in expected_cells(a)
                    for es in self.eval_seeds]
        self.expected = expected
        expected_set = set(expected)
        self.extra_cells = sorted({(k[0], k[2]) for k in discovered if k[2] not in expected_cells(k[0])})
        keys = expected + [k for k in sorted(discovered) if k not in expected_set
                           and k[1] in self.train_seeds and k[3] in self.eval_seeds]
        for k in sorted(discovered):
            if k[1] not in self.train_seeds or k[3] not in self.eval_seeds:
                self.ignored.append(f"{self.rel(discovered[k])} (seed not in the requested seed list)")
        for key in keys:
            self._load(key, discovered.get(key))
        self._index_episodes()
        self._validate()

    # ---------------------------------------------------------------- discovery and loading
    def rel(self, path):
        try:
            return str(Path(path).relative_to(self.root))
        except ValueError:
            return str(path)

    def run_dir(self, key):
        arm, ts, cell, es = key
        return self.root / arm / f"train_seed_{ts}" / cell / f"eval_seed_{es}"

    def _discover(self):
        found = {}
        if not self.root.is_dir():
            self.warn(f"eval root {self.root} does not exist")
            return found
        seed_re = lambda prefix: re.compile(rf"^{prefix}_(-?\d+)$")
        ts_re, es_re = seed_re("train_seed"), seed_re("eval_seed")
        for arm_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            if arm_dir.name not in ARMS:
                self.ignored.append(f"{arm_dir.name}/ (not an arm)")
                continue
            for ts_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir()):
                m = ts_re.match(ts_dir.name)
                if not m:
                    self.ignored.append(f"{self.rel(ts_dir)}/ (not train_seed_<s>)")
                    continue
                for cell_dir in sorted(p for p in ts_dir.iterdir() if p.is_dir()):
                    if parse_cell(cell_dir.name) is None:
                        self.ignored.append(f"{self.rel(cell_dir)}/ (not a cell name)")
                        continue
                    for es_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
                        n = es_re.match(es_dir.name)
                        if not n:
                            self.ignored.append(f"{self.rel(es_dir)}/ (not eval_seed_<e>)")
                            continue
                        found[(arm_dir.name, int(m[1]), cell_dir.name, int(n[1]))] = es_dir
        return found

    def _problem(self, key, status, detail, used):
        arm, ts, cell, es = key
        self.problems.append(OrderedDict(arm=arm, train_seed=ts, cell=cell, eval_seed=es,
                                         path=self.rel(self.run_dir(key) / "result.json"), status=status,
                                         detail=detail, used_in_stats=used))

    def _load(self, key, run_dir):
        run_dir = run_dir or self.run_dir(key)
        result = run_dir / "result.json"
        if not result.is_file():
            status, details = ("absent" if not run_dir.exists() else "no result.json"), []
            progress = run_dir / "episode_results.json"
            if progress.is_file():
                try:
                    n = len(json.loads(progress.read_text()).get("episodes", []))
                    details.append(f"episode_results.json holds {n}/{self.n_episodes} episodes (in progress or "
                                   f"crashed; not used)")
                except (ValueError, OSError):
                    details.append("episode_results.json unreadable")
            log = run_dir.with_name(run_dir.name + ".log")
            if log.is_file():
                tail = log.read_bytes()[-4000:].decode(errors="replace")
                lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
                if "Traceback" in tail:
                    status = "failed"
                    exc = lines[-1].split(":")[0][:80] if lines else "?"
                    details.append(f"log ends with a traceback ({exc})")
                else:
                    details.append("log present, no traceback (still running?)")
            self._problem(key, status, "; ".join(details), False)
            return
        try:
            data = json.loads(result.read_text())
        except (ValueError, OSError) as exc:
            self._problem(key, "unreadable", type(exc).__name__, False)
            return
        run = Run(key, result, data)
        if run.n == 0:
            self._problem(key, "empty", "result.json has no episodes", False)
            return
        issues = []
        if run.n != self.n_episodes:
            issues.append(f"{run.n}/{self.n_episodes} episodes")
        if not run.complete_flag:
            issues.append("evaluation_complete is false")
        if issues:
            self._problem(key, "incomplete", "; ".join(issues), True)
        self.runs[key] = run

    def _index_episodes(self):
        order, task_of = [], {}
        runs = sorted(self.runs.values(), key=lambda r: (r.n != self.n_episodes, ARMS.index(r.arm),
                                                         r.train_seed, r.cell, r.eval_seed))
        reference = set(runs[0].ids) if runs else set()
        for run in runs:
            if run.n == self.n_episodes and set(run.ids) != reference:
                self.warn(f"{self.rel(run.path)}: episode ids differ from the reference run "
                          f"({self.rel(runs[0].path)})")
            for eid, task in zip(run.ids, run.tasks):
                if eid not in task_of:
                    task_of[eid] = task
                    order.append(eid)
                elif task_of[eid] != task:
                    self.warn(f"{self.rel(run.path)}: episode {eid} has task '{task}', elsewhere '{task_of[eid]}'")
        self.episodes = order
        self.task_of = task_of
        self.ep_pos = {e: i for i, e in enumerate(order)}
        for run in self.runs.values():
            run.ep_index = np.array([self.ep_pos[e] for e in run.ids], int)
        unknown = sorted({t for t in task_of.values() if t not in FAMILY_OF})
        if unknown:
            self.warn(f"unknown task names (family 'unknown'): {unknown}")
        self.family_idx = OrderedDict(
            (fam, np.array([i for i, e in enumerate(order) if FAMILY_OF.get(task_of[e]) == fam], int))
            for fam in list(FAMILIES) + (["unknown"] if unknown else []))
        self.task_idx = OrderedDict((t, np.array([i for i, e in enumerate(order) if task_of[e] == t], int))
                                    for t in sorted(set(task_of.values()), key=str))

    def warn(self, message):
        if message not in self._warned:
            self._warned.add(message)
            self.warnings.append(message)

    # ---------------------------------------------------------------- consistency checks
    def _validate(self):
        sha_of = defaultdict(set)
        owners = defaultdict(set)
        donor_sha = self.donor_info.get("sha256")
        for key, run in self.runs.items():
            arm, ts, cell, es = key
            where = self.rel(run.path)
            spec = parse_cell(cell)
            ck = run.checkpoint_sha or run.checkpoint
            if ck:
                sha_of[(arm, ts)].add(ck)
                owners[ck].add((arm, ts))
            seed = run.args.get("seed")
            try:
                seed_ok = seed is None or int(seed) == es
            except (TypeError, ValueError):
                seed_ok = False
            if not seed_ok:
                self.warn(f"{where}: evaluation_args.seed={seed} but directory says eval_seed_{es}")
            protocol = run.args.get("protocol", "handover")
            if spec["kind"] == "ho":
                switch_at = run.args.get("switch_at")
                if protocol != "handover":
                    self.warn(f"{where}: protocol '{protocol}' in a handover cell")
                if switch_at is not None and abs(float(switch_at) - spec["frac"]) > 1e-6:
                    self.warn(f"{where}: switch_at={switch_at} but cell says {spec['frac']}")
            else:
                first = run.args.get("switching_first_fraction")
                if protocol != "switching":
                    self.warn(f"{where}: protocol '{protocol}' in a switching cell")
                if first is not None and abs(float(first) - spec["frac"]) > 1e-6:
                    self.warn(f"{where}: switching_first_fraction={first} but cell says {spec['frac']}")
            valid = run.success[~np.isnan(run.success)]
            if run.success_count is not None and int(valid.sum()) != int(run.success_count):
                self.warn(f"{where}: sum of episode success ({int(valid.sum())}) != success_count "
                          f"({run.success_count})")
            tc = run.task_code
            if tc is None:
                if spec["condition"] != "correct" or spec["cfg_weight"] != 1.0:
                    self.warn(f"{where}: no task_code block; the {cell} condition cannot be verified")
            else:
                mode = tc.get("mode", "correct")
                if mode != spec["condition"]:
                    self.warn(f"{where}: task_code.mode='{mode}' but cell '{cell}' implies '{spec['condition']}'")
                cfg = float(tc.get("cfg_weight", 1.0) if tc.get("cfg_weight") is not None else 1.0)
                if abs(cfg - spec["cfg_weight"]) > 1e-9:
                    self.warn(f"{where}: task_code.cfg_weight={cfg} but cell '{cell}' implies {spec['cfg_weight']}")
                if spec["condition"] == "wrong":
                    sha = tc.get("donor_map_sha256")
                    if sha and donor_sha and sha != donor_sha:
                        self.warn(f"{where}: donor_map_sha256 differs from {self.donor_info['path']} "
                                  f"(policy_task_text is used as the donor where present)")
                    if not tc.get("goal_matrix") and not run.has_goals:
                        self.warn(f"{where}: wrong-code run without --record-goal-matrix; steering unavailable")
            self._check_texts(run, spec, where)
        for (arm, ts), shas in sha_of.items():
            if len(shas) > 1:
                self.warn(f"{arm}/train_seed_{ts}: runs use {len(shas)} different checkpoints")
        for ck, who in owners.items():
            if len(who) > 1:
                self.warn(f"one checkpoint ({str(ck)[:16]}) is evaluated under several arm/seed slots: "
                          f"{sorted(who)}")

    def _check_texts(self, run, spec, where):
        if not run.has_policy_text:
            return
        bad = defaultdict(int)
        for task, text in zip(run.tasks, run.policy_text):
            if run.arm not in CODE_ARMS:
                bad["B arm received an instruction"] += text is not None
            elif spec["condition"] == "correct":
                bad["policy text differs from the true task"] += text is not None and text != task
                bad["correct-code episode has no policy text (model not text-conditioned?)"] += text is None
            elif spec["condition"] == "null":
                bad["null-code episode received an instruction"] += text is not None
            else:
                bad["wrong-code episode has no policy text"] += text is None
                bad["wrong-code episode received the TRUE task"] += text == task
                bad["policy text differs from the donor map"] += (text is not None and text != task
                                                                  and text != self.donors.get(task))
        for what, n in bad.items():
            if n:
                self.warn(f"{where}: {what} in {n} episodes")

    # ---------------------------------------------------------------- access
    def seeds_with_data(self, arm, cell):
        return sorted({k[1] for k in self.runs if k[0] == arm and k[2] == cell})

    def runs_for(self, arm, ts, cell):
        return [r for k, r in self.runs.items() if k[0] == arm and k[1] == ts and k[2] == cell]

    def cell_partial(self, arm, cell):
        return any(p["arm"] == arm and p["cell"] == cell for p in self.problems)

    def donor_for(self, run, i):
        true = run.tasks[i]
        if run.has_policy_text and run.policy_text[i] is not None and run.policy_text[i] != true:
            return run.policy_text[i]
        return self.donors.get(true)

    def metric(self, run, name):
        """Per-episode values (NaN = unavailable) of a named metric for one run."""
        if name == "success":
            return run.success
        donor_hit = np.full(run.n, np.nan)
        after_switch = np.full(run.n, np.nan)
        for i, goals in enumerate(run.goals):
            donor = self.donor_for(run, i)
            if goals is None or donor is None:
                continue
            if donor not in goals:
                self.warn(f"{self.rel(run.path)}: donor '{donor}' is not a goal_first_step key")
                continue
            step = goals[donor]
            if step is not None and step < 0:  # -1: the donor goal already held at reset
                self.warn(f"{self.rel(run.path)}: donor goal held at reset (goal_first_step -1) in some episodes; "
                          f"counted as not reached by the policy")
            donor_hit[i] = float(step is not None and step >= 0)
            sw = run.switch_step[i] or 0
            after_switch[i] = float(step is not None and step >= max(sw, 0))
        s = run.success
        if name == "donor_reached":
            return donor_hit
        if name == "donor_reached_after_switch":
            return after_switch
        if name == "both":
            return s * donor_hit
        if name == "donor_only":
            return (1 - s) * donor_hit
        if name == "true_only":
            return s * (1 - donor_hit)
        if name == "neither":
            return (1 - s) * (1 - donor_hit)
        raise KeyError(name)

    def matrix(self, arm, cell, seeds, metric="success"):
        """(len(seeds), E): per training seed and episode, the metric averaged over that seed's eval seeds."""
        key = (arm, cell, tuple(seeds), metric)
        if key not in self._cache:
            E = len(self.episodes)
            out = np.full((len(seeds), E), np.nan)
            for i, ts in enumerate(seeds):
                acc, cnt = np.zeros(E), np.zeros(E)
                for run in self.runs_for(arm, ts, cell):
                    vals = self.metric(run, metric)
                    ok = ~np.isnan(vals)
                    np.add.at(acc, run.ep_index[ok], vals[ok])
                    np.add.at(cnt, run.ep_index[ok], 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[i] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
            self._cache[key] = out
        return self._cache[key]


class Bootstrap:
    """Hierarchical (training seed, episode) bootstrap with fixed draws per grid shape.

    'crossed' (default): one episode draw per replicate, applied to every resampled seed (the 44 initial
    states are shared by all seeds and arms). 'nested': a fresh episode draw for each resampled seed."""

    def __init__(self, n_boot, seed, episode_resampling="crossed"):
        if episode_resampling not in ("crossed", "nested"):
            raise ValueError(episode_resampling)
        self.n_boot, self.seed, self.mode = int(n_boot), int(seed), episode_resampling
        self._draws = {}

    def draws(self, S, E):
        if (S, E) not in self._draws:
            rng = np.random.default_rng([self.seed, S, E])
            si = rng.integers(0, S, size=(self.n_boot, S))
            ei = rng.integers(0, E, size=(self.n_boot, E) if self.mode == "crossed" else (self.n_boot, S, E))
            self._draws[(S, E)] = (si, ei)
        return self._draws[(S, E)]

    def summarize(self, M):
        """M: (S, E) per-(seed, episode) values. Returns (point, lo, hi, p_two_sided) or None."""
        M = np.asarray(M, float)
        if M.size == 0 or np.all(np.isnan(M)):
            return None
        S, E = M.shape
        si, ei = self.draws(S, E)
        ei = ei[:, None, :] if ei.ndim == 2 else ei
        G = M[si[:, :, None], ei].reshape(self.n_boot, -1)
        if np.isnan(M).any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                b = np.nanmean(G, axis=1)
            b = b[~np.isnan(b)]
            point = float(np.nanmean(M))
        else:
            b = G.mean(axis=1)
            point = float(M.mean())
        lo, hi = (float(x) for x in np.percentile(b, [2.5, 97.5]))
        p = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
        return point, lo, hi, p


class Analysis:
    def __init__(self, data, boot):
        self.d, self.boot = data, boot

    def subset(self, family):
        if family is None:
            return np.arange(len(self.d.episodes))
        return self.d.family_idx.get(family, np.array([], int))

    def level(self, arm, cell, family=None, metric="success"):
        seeds = self.d.seeds_with_data(arm, cell)
        if not seeds:
            return None
        idx = self.subset(family)
        M = self.d.matrix(arm, cell, seeds, metric)[:, idx]
        s = self.boot.summarize(M)
        if s is None:
            return None
        n = len(idx)
        point, lo, hi, _ = s
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            seed_means = np.nanmean(M, axis=1)
        out = OrderedDict(pct=100 * point, ci_pct=[100 * lo, 100 * hi], k=point * n, ci_k=[lo * n, hi * n],
                          n_episodes=n, train_seeds=seeds,
                          per_train_seed_pct=[None if np.isnan(v) else 100 * v for v in seed_means],
                          episode_coverage=float(np.mean(~np.isnan(M))),
                          complete=not self.d.cell_partial(arm, cell) and not np.isnan(M).any(),
                          n_runs=sum(len(self.d.runs_for(arm, ts, cell)) for ts in seeds))
        if family is None and metric == "success":
            out["eval_seeds"] = OrderedDict((str(ts), sorted(r.eval_seed for r in self.d.runs_for(arm, ts, cell)))
                                            for ts in seeds)
            out["per_run_k"] = OrderedDict(
                (str(ts), OrderedDict((str(r.eval_seed), int(np.nansum(r.success)))
                                      for r in sorted(self.d.runs_for(arm, ts, cell), key=lambda r: r.eval_seed)))
                for ts in seeds)
            runs = [r for ts in seeds for r in self.d.runs_for(arm, ts, cell)]
            out["policy_ineligible_episodes"] = sum(r.n_ineligible for r in runs)
            out["episode_rollouts"] = sum(r.n for r in runs)
            out["policy_ineligible_per_run"] = OrderedDict(
                (str(ts), OrderedDict((str(r.eval_seed), r.n_ineligible)
                                      for r in sorted(self.d.runs_for(arm, ts, cell), key=lambda r: r.eval_seed)))
                for ts in seeds)
            out["iqm_pct"] = trim_mean(100 * seed_means) if len(seeds) >= 3 else None
            if len(seeds) >= 3:
                cells = [100 * np.nanmean(M[i, t]) for i in range(len(seeds))
                         for t in self.d.task_idx.values() if t.size and not np.all(np.isnan(M[i, t]))]
                out["iqm_seed_x_task_pct"] = trim_mean(cells)
            else:
                out["iqm_seed_x_task_pct"] = None
        return out

    def contrast(self, terms, family=None, metric="success"):
        """terms: [(arm, cell, weight)]. Paired by training seed (value, else sorted index) and episode."""
        seed_lists = [self.d.seeds_with_data(a, c) for a, c, _ in terms]
        missing = [f"{a}/{c}" for (a, c, _), s in zip(terms, seed_lists) if not s]
        if missing:
            return OrderedDict(available=False, missing=missing)
        common = sorted(set.intersection(*map(set, seed_lists)))
        if common:
            pairs, paired_by = [common] * len(terms), "seed"
        else:
            n = min(len(s) for s in seed_lists)
            pairs, paired_by = [s[:n] for s in seed_lists], "sorted index (no common seed value)"
        idx = self.subset(family)
        D = sum(w * self.d.matrix(a, c, seeds, metric) for (a, c, w), seeds in zip(terms, pairs))[:, idx]
        s = self.boot.summarize(D)
        if s is None:
            return OrderedDict(available=False, missing=["no overlapping episodes"])
        point, lo, hi, p = s
        n = len(idx)
        dropped = sorted({ts for sl, pr in zip(seed_lists, pairs) for ts in sl if ts not in pr})
        complete = (not any(self.d.cell_partial(a, c) for a, c, _ in terms) and not dropped
                    and not np.isnan(D).any())
        return OrderedDict(available=True, diff_pp=100 * point, ci_pp=[100 * lo, 100 * hi], diff_k=point * n,
                           ci_k=[lo * n, hi * n], n_episodes=n, p_boot=p, excludes_zero=bool(lo > 0 or hi < 0),
                           paired_by=paired_by, train_seeds=pairs[0] if paired_by == "seed" else pairs,
                           dropped_unpaired_train_seeds=dropped, episode_coverage=float(np.mean(~np.isnan(D))),
                           complete=complete)

    # ---------------------------------------------------------------- sections
    def all_cells(self):
        cells = OrderedDict()
        for arm in ARMS:
            for c in list(expected_cells(arm)) + [c for a, c in self.d.extra_cells if a == arm]:
                cells.setdefault(arm, []).append(c)
        return cells

    def levels(self):
        return OrderedDict((arm, OrderedDict((c, self.level(arm, c)) for c in cells))
                           for arm, cells in self.all_cells().items())

    def families(self):
        return OrderedDict((arm, OrderedDict((c, OrderedDict((f, self.level(arm, c, f)) for f in self.d.family_idx))
                                             for c in cells)) for arm, cells in self.all_cells().items())

    def contrasts(self, family=None):
        return OrderedDict((name, OrderedDict((c, self.contrast([(a, c, w) for a, w in terms], family))
                                              for c in BASE_CELLS)) for name, terms in CONTRASTS.items())

    def gate(self, levels, families):
        arm, cell = GATE_G1["arm"], GATE_G1["cell"]
        overall, bowl = levels[arm].get(cell), families[arm].get(cell, {}).get("bowl")
        out = OrderedDict(rule=f"{arm} correct code at {cell}: >= {GATE_G1['overall_pct']:.0f}% overall AND "
                               f">= {GATE_G1['bowl_pct']:.0f}% on the bowl family",
                          overall=overall, bowl=bowl)
        if overall is None or bowl is None:
            why = f"{arm} {cell} has no data" if overall is None else f"{arm} {cell} has no bowl-family episodes"
            out.update(verdict="NOT EVALUATED", qualifiers=[why], provisional=None, pass_overall=None,
                       pass_bowl=None, robust=None, complete=False)
            return out
        po, pb = overall["pct"] >= GATE_G1["overall_pct"], bowl["pct"] >= GATE_G1["bowl_pct"]
        lo_ok = overall["ci_pct"][0] >= GATE_G1["overall_pct"] and bowl["ci_pct"][0] >= GATE_G1["bowl_pct"]
        hi_fail = overall["ci_pct"][1] < GATE_G1["overall_pct"] or bowl["ci_pct"][1] < GATE_G1["bowl_pct"]
        if po and pb:
            strength = "CI lower bounds clear both thresholds" if lo_ok else "point estimate only; a CI includes a threshold"
        else:
            strength = "a CI upper bound is below its threshold" if hi_fail else "point estimate only; CIs include the thresholds"
        complete = bool(overall["complete"] and bowl["complete"])
        n_seeds = len(overall["train_seeds"])
        qualifiers = [strength]
        if not complete:
            qualifiers.append("partial data")
        if n_seeds < 3:
            qualifiers.append(f"only {n_seeds} training seed(s); the plan requires 3")
        provisional = not complete or n_seeds < 3
        verdict = ("PROVISIONAL " if provisional else "") + ("PASS" if po and pb else "FAIL")
        out.update(verdict=verdict, qualifiers=qualifiers, provisional=provisional, strength=strength,
                   pass_overall=bool(po), pass_bowl=bool(pb), ci_lower_clears=bool(lo_ok),
                   ci_upper_below=bool(hi_fail), complete=complete, n_train_seeds=n_seeds,
                   enough_seeds=n_seeds >= 3)
        return out

    def steering(self):
        out = OrderedDict()
        for arm in CODE_ARMS:
            for f in CODE_FRACS:
                cell, correct = f"ho_{f}__wrong", f"ho_{f}"
                runs = [r for k, r in self.d.runs.items() if k[0] == arm and k[2] == cell]
                entry = OrderedDict(arm=arm, cell=cell, n_runs=len(runs),
                                    n_runs_with_goal_matrix=sum(r.has_goals for r in runs),
                                    complete=not self.d.cell_partial(arm, cell))
                entry["true_success"] = self.level(arm, cell)
                for m in ("donor_reached", "donor_reached_after_switch", "both", "donor_only", "true_only", "neither"):
                    entry[m] = self.level(arm, cell, metric=m)
                entry["true_success_wrong_minus_correct"] = self.contrast([(arm, cell, 1), (arm, correct, -1)])
                entry["donor_reached_under_correct_code"] = self.level(arm, correct, metric="donor_reached")
                entry["donor_reached_matched_B_arm"] = self.level("B" + arm[1], correct, metric="donor_reached")
                entry["donor_reached_wrong_minus_correct"] = self.contrast(
                    [(arm, cell, 1), (arm, correct, -1)], metric="donor_reached")
                per_task = OrderedDict()
                for r in runs:
                    for i, task in enumerate(r.tasks):
                        t = per_task.setdefault(task, OrderedDict(donor=self.d.donor_for(r, i), n=0, true_success=0,
                                                                  donor_reached=0, neither=0, goal_matrix_n=0))
                        t["n"] += 1
                        t["true_success"] += int(r.success[i] == 1)
                        g = r.goals[i]
                        donor = self.d.donor_for(r, i)
                        if g is not None and donor in g:
                            t["goal_matrix_n"] += 1
                            hit = g[donor] is not None and g[donor] >= 0
                            t["donor_reached"] += int(hit)
                            t["neither"] += int(not hit and r.success[i] != 1)
                entry["per_true_task"] = OrderedDict(sorted(per_task.items()))
                out[f"{arm} {cell}"] = entry
        return out

    def cfg(self):
        out = OrderedDict()
        for arm in CODE_ARMS:
            for f in CODE_FRACS:
                weights = {1.0: f"ho_{f}"}
                for w in CFG_WEIGHTS:
                    weights[float(w)] = f"ho_{f}__cfg{fmt_weight(w)}"
                for a, c in self.d.extra_cells:  # any other cfg weight found in the tree
                    spec = parse_cell(c)
                    if a == arm and spec["base"] == f"ho_{f}" and spec["condition"] == "correct":
                        weights.setdefault(spec["cfg_weight"], c)
                rows = OrderedDict()
                for w in sorted(weights):
                    cell = weights[w]
                    rows[fmt_weight(w)] = OrderedDict(
                        cell=cell, level=self.level(arm, cell),
                        minus_w1=None if w == 1.0 else self.contrast([(arm, cell, 1), (arm, f"ho_{f}", -1)]))
                out[f"{arm} ho_{f}"] = rows
        return out

    def null(self):
        out = OrderedDict()
        for o, b in (("O0", "B0"), ("O1", "B1")):
            for f in CODE_FRACS:
                cell, base = f"ho_{f}__null", f"ho_{f}"
                out[f"{o} null vs {b} @ {base}"] = OrderedDict(
                    null=self.level(o, cell), baseline=self.level(b, base), correct=self.level(o, base),
                    null_minus_baseline=self.contrast([(o, cell, 1), (b, base, -1)]),
                    correct_minus_null=self.contrast([(o, base, 1), (o, cell, -1)]),
                    null_minus_baseline_by_family=OrderedDict(
                        (fam, self.contrast([(o, cell, 1), (b, base, -1)], fam)) for fam in self.d.family_idx))
        return out


# -------------------------------------------------------------------- rendering
def jsonable(x):
    if isinstance(x, dict):
        return OrderedDict((str(k), jsonable(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if not math.isfinite(x) else round(x, 4)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def fmt_level(e, k=True):
    if e is None:
        return "—"
    s = f"{e['pct']:.1f} [{e['ci_pct'][0]:.1f}, {e['ci_pct'][1]:.1f}]"
    if k:
        s += f" ({e['k']:.1f}/{e['n_episodes']})"
    return s + ("" if e["complete"] else " †")


def fmt_diff(e):
    if e is None:
        return "—"
    if not e.get("available"):
        return "n/a (missing " + ", ".join(e["missing"]) + ")"
    s = f"{e['diff_pp']:+.1f} [{e['ci_pp'][0]:+.1f}, {e['ci_pp'][1]:+.1f}]"
    s += "*" if e["excludes_zero"] else ""
    s += "" if e["complete"] else " †"
    s += "" if e["paired_by"] == "seed" else " ‡"
    return s


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def gate_summary(g):
    """'PROVISIONAL PASS (qualifiers)': the same text in tables.md and on stdout."""
    return f"{g['verdict']} ({'; '.join(g['qualifiers'])})"


def seed_inference_warning(c):
    """Warning line when the expected training/eval seeds were inferred from the tree, else None."""
    what = [f"{name} seeds {c[f'{key}_seeds']}" for key, name in (("train", "training"), ("eval", "eval"))
            if c[f"{key}_seeds_inferred"]]
    if not what:
        return None
    return (f"Warning: {' and '.join(what)} were inferred from the tree, not given with --train-seeds/--eval-seeds; "
            "a seed absent from every run directory is not listed as missing.")


def ineligible_lines(stats):
    """One line per (arm, cell) whose runs contain policy-ineligible episodes."""
    lines = []
    for arm, cells in stats["levels"].items():
        for cell, e in cells.items():
            if e is None or not e.get("policy_ineligible_episodes"):
                continue
            per = ", ".join(f"train {ts} / eval {es}: {n}" for ts, runs in e["policy_ineligible_per_run"].items()
                            for es, n in runs.items() if n)
            lines.append(f"- {arm} {cell}: {e['policy_ineligible_episodes']} of {e['episode_rollouts']} "
                         f"episode rollouts ({per})")
    return lines


def missing_lines(data):
    lines = []
    by_arm = defaultdict(list)
    for p in data.problems:
        by_arm[p["arm"]].append(p)
    for arm in ARMS + tuple(sorted(set(by_arm) - set(ARMS))):
        probs = by_arm.get(arm, [])
        if not probs:
            continue
        have_any = any(k[0] == arm for k in data.runs)
        if not have_any and all(p["status"] == "absent" for p in probs):
            lines.append(f"- **{arm}**: no runs at all ({len(probs)} expected runs absent)")
            continue
        groups = OrderedDict()
        for p in probs:
            if p["status"] in ("absent", "no result.json") and not p["detail"]:
                groups.setdefault((p["train_seed"], p["cell"], p["status"]), []).append(p["eval_seed"])
            else:
                lines.append(f"- {arm} train_seed_{p['train_seed']} {p['cell']} eval_seed_{p['eval_seed']}: "
                             f"**{p['status']}**" + (f" ({p['detail']})" if p["detail"] else "")
                             + (" — used in stats" if p["used_in_stats"] else ""))
        for (ts, cell, status), seeds in groups.items():
            lines.append(f"- {arm} train_seed_{ts} {cell}: eval seeds {', '.join(map(str, seeds))} {status}")
    return lines


def render(stats, data):
    L = ["# Phase 2: oracle-first 2x2 factorial (LIBERO-Goal)", ""]
    m = stats["meta"]
    L += [f"Generated {m['generated']} by `scripts/phase2/analyze.py` from `{m['eval_root']}`.", ""]
    L += [f"- **{a}**: {ARM_LABEL[a]}" for a in ARMS]
    L += ["", "Success = per-episode `success` of result.json (the TRUE task, credited to the policy). Cells show "
              "success % [95% CI] (mean successes per 44). Hierarchical bootstrap "
              f"(episode draws {m['episode_resampling']}): "
              f"B = {m['bootstrap']}, rng seed {m['seed']}; each replicate resamples training seeds and the "
              f"{m['n_episodes']} episodes (initial states) with replacement; per-episode success is first "
              "averaged over that training seed's eval seeds. Contrasts are in percentage points, paired by "
              "training seed and episode. " + PAIRING_NOTE,
          "", "Marks: † partial (some expected runs missing or incomplete, or some (seed, episode) cells without "
              "data, e.g. no goal matrix; computed on what exists, k/44 is the rate scaled to 44); "
              "* 95% CI excludes 0; ‡ arms paired by sorted seed index (no common seed value).", ""]

    L += ["## Data completeness", ""]
    c = stats["completeness"]
    L += [f"Training seeds {c['train_seeds']} ({'inferred from the tree' if c['train_seeds_inferred'] else 'given'}), "
          f"eval seeds {c['eval_seeds']} ({'inferred' if c['eval_seeds_inferred'] else 'given'}). "
          f"Expected runs: {c['expected_runs']}; complete: {c['complete_runs']}; incomplete but used: "
          f"{c['incomplete_runs_used']}; missing/unusable: {c['missing_runs']}.", ""]
    sw = seed_inference_warning(c)
    if sw:
        L += [f"**{sw}**", ""]
    ml = missing_lines(data)
    if ml:
        L += ["**Missing or incomplete runs:**", ""] + ml + [""]
    elif not data.runs:
        L += ["**No runs found.**", ""]
    else:
        L += ["All expected runs are present and complete.", ""]
    if data.extra_cells:
        L += ["Cells outside the pre-registered layout (analysed in 'Extra cells'): "
              + ", ".join(f"{a}/{cl}" for a, cl in data.extra_cells), ""]
    if data.ignored:
        L += ["Ignored paths: " + "; ".join(data.ignored[:20]) + (" ..." if len(data.ignored) > 20 else ""), ""]
    warn = stats["warnings"]
    if warn:
        L += ["**Consistency warnings:**", ""] + [f"- {w}" for w in warn[:60]]
        if len(warn) > 60:
            L.append(f"- ... and {len(warn) - 60} more (see stats.json)")
        L.append("")
    il = ineligible_lines(stats)
    if il:
        L += ["**Warning: cells with policy-ineligible episodes** (`policy_eligible` false, e.g. the expert prefix "
              "already solved the task):", ""] + il + ["", INELIGIBLE_CONVENTION, ""]

    g = stats["gate_G1"]
    L += ["## Gate G1", "", f"Rule: {g['rule']}.", ""]
    if g["verdict"] == "NOT EVALUATED":
        L += [f"**NOT EVALUATED** ({'; '.join(g['qualifiers'])}).", ""]
    else:
        L += md_table(["", "success % [95% CI]", "threshold", "pass"], [
            ["overall", fmt_level(g["overall"]), f"{GATE_G1['overall_pct']:.0f}%", "yes" if g["pass_overall"] else "no"],
            ["bowl family", fmt_level(g["bowl"]), f"{GATE_G1['bowl_pct']:.0f}%", "yes" if g["pass_bowl"] else "no"]])
        L += ["", f"**G1: {g['verdict']}** ({'; '.join(g['qualifiers'])}).", ""]

    lv = stats["levels"]
    L += ["## Success by arm and cell (correct code)", ""]
    L += md_table(["cell"] + list(ARMS), [[cl] + [fmt_level(lv[a].get(cl)) for a in ARMS] for cl in BASE_CELLS])
    L += ["", "### O arms, all code conditions", ""]
    L += md_table(["cell"] + list(CODE_ARMS), [[cl] + [fmt_level(lv[a].get(cl)) for a in CODE_ARMS]
                                                for cl in code_cells()])
    L += [""]

    L += ["## Contrasts (percentage points, paired)", ""]
    ct = stats["contrasts"]
    L += md_table(["cell"] + list(ct), [[cl] + [fmt_diff(ct[n][cl]) for n in ct] for cl in BASE_CELLS])
    L += [""]

    fams = list(data.family_idx)
    sizes = {f: len(data.family_idx[f]) for f in fams}
    L += ["## Family breakdown (success %)", "",
          "Families (pre-registered endpoint list of docs/RESEARCH_PLAN_2026_12_04.md, as in "
          "reports/task_token_swap_20261202/prepare.py): "
          + " ".join(f"{f} = " + "; ".join(t) + "." for f, t in FAMILIES.items())
          + " Gate G1's bowl criterion uses the bowl family.", ""]
    rows = []
    for cl in BASE_CELLS:
        for a in ARMS:
            if lv[a].get(cl) is not None:
                rows.append([cl, a] + [fmt_level(stats["families"][a][cl].get(f)) for f in fams])
    L += md_table(["cell", "arm"] + [f"{f} (n={sizes[f]})" for f in fams], rows) if rows else ["No data.", ""]
    L += ["", "### Contrasts by family (percentage points)", ""]
    rows = []
    for cl in BASE_CELLS:
        for f in fams:
            cf = stats["contrasts_by_family"][f]
            if any(cf[n][cl].get("available") for n in cf):
                rows.append([cl, f] + [fmt_diff(cf[n][cl]) for n in cf])
    L += md_table(["cell", "family"] + list(CONTRASTS), rows) if rows else ["No pair of arms with data.", ""]
    L += [""]

    L += ["## Steering: wrong task code (O arms)", "",
          "The policy receives the donor task's instruction; the expert prefix and success keep the true task. "
          "Donor reached = the donor's goal predicate held at some rollout step (`goal_first_step` >= 0; -1, "
          "held at reset, does not count); rollouts stop on TRUE-task success. Neither = no true success and "
          "donor not reached. 'Δ true success' = wrong − correct code at the same f (paired). Controls: how "
          "often the same donor goal is reached with the correct code, and by the no-code B arm with the same "
          "history setting (O0 vs B0, O1 vs B1), when those cells recorded the goal matrix.", ""]
    rows = []
    for name, e in stats["steering"].items():
        gm = f"{e['n_runs_with_goal_matrix']}/{e['n_runs']}"
        rows.append([name, fmt_level(e["true_success"]), fmt_level(e["donor_reached"]), fmt_level(e["both"], False),
                     fmt_level(e["neither"]), fmt_diff(e["true_success_wrong_minus_correct"]),
                     fmt_level(e["donor_reached_under_correct_code"], False),
                     fmt_level(e["donor_reached_matched_B_arm"], False), gm])
    L += md_table(["arm cell", "true-task success", "donor goal reached", "both", "neither",
                   "Δ true success (wrong − correct)", "donor reached, correct code", "donor reached, B arm (no code)",
                   "runs w/ goal matrix"], rows)
    L += ["", "Per true task (all runs pooled; donor reached / true success / neither, out of n):", ""]
    rows = []
    for name, e in stats["steering"].items():
        for task, t in e["per_true_task"].items():
            gm = t["goal_matrix_n"]
            dr = f"{t['donor_reached']}/{gm}" if gm else "n/a"
            ne = f"{t['neither']}/{gm}" if gm else "n/a"
            rows.append([name, task, t["donor"], dr, f"{t['true_success']}/{t['n']}", ne])
    L += md_table(["arm cell", "true task", "donor", "donor reached", "true success", "neither"], rows) \
        if rows else ["No wrong-code runs.", ""]
    L += [""]

    L += ["## Classifier-free guidance (success % vs w; w = 1 is the plain handover cell)", ""]
    ws_names = sorted({w for ws in stats["cfg"].values() for w in ws}, key=float)
    rows = []
    for name, ws in stats["cfg"].items():
        cells = [fmt_level(ws[w]["level"]) if w in ws else "—" for w in ws_names]
        diffs = [fmt_diff(ws[w]["minus_w1"]) if w in ws else "—" for w in ws_names if w != "1"]
        rows.append([name] + cells + diffs)
    L += md_table(["arm cell"] + [f"w={w}" for w in ws_names] + [f"w{w} − w1" for w in ws_names if w != "1"], rows)
    L += [""]

    L += ["## Null code vs no-code baselines", "",
          "Does the dropped-code policy (task + execution slots hidden) match the no-code baseline with the "
          "same history setting? 'correct − null' is the within-checkpoint code value.", ""]
    rows = []
    for name, e in stats["null"].items():
        rows.append([name, fmt_level(e["null"]), fmt_level(e["baseline"]), fmt_diff(e["null_minus_baseline"]),
                     fmt_level(e["correct"]), fmt_diff(e["correct_minus_null"])])
    L += md_table(["comparison", "O null", "B baseline", "null − baseline", "O correct", "correct − null"], rows)
    L += [""]

    L += ["## Per training seed (successes per 44, mean over eval seeds) and IQM", "",
          "IQM = 25% trimmed mean over training-seed means (needs >= 3 seeds; equals the mean with exactly 3); "
          "IQM seed×task = rliable-style IQM over the (training seed × task) success rates.", ""]
    rows = []
    for a in ARMS:
        for cl, e in lv[a].items():
            if e is None:
                continue
            per = ", ".join(f"{ts}: {p * e['n_episodes'] / 100:.1f}" if p is not None else f"{ts}: —"
                            for ts, p in zip(e["train_seeds"], e["per_train_seed_pct"]))
            iqm = "—" if e["iqm_pct"] is None else f"{e['iqm_pct']:.1f}"
            iqm2 = "—" if e["iqm_seed_x_task_pct"] is None else f"{e['iqm_seed_x_task_pct']:.1f}"
            rows.append([a, cl, per, e["n_runs"], iqm, iqm2])
    L += md_table(["arm", "cell", "per training seed", "runs", "IQM %", "IQM seed×task %"], rows) \
        if rows else ["No data.", ""]
    L += [""]

    if data.extra_cells:
        L += ["## Extra cells (outside the pre-registered layout)", ""]
        L += md_table(["arm", "cell", "success"], [[a, cl, fmt_level(lv[a].get(cl))] for a, cl in data.extra_cells])
        L += [""]
    return "\n".join(L) + "\n"


def analyze(eval_root, out_dir, donors_path=DEFAULT_DONORS, n_boot=10_000, seed=0, train_seeds=None,
            eval_seeds=None, n_episodes=N_EPISODES, episode_resampling="crossed"):
    donors, donor_info = load_donor_map(donors_path)
    data = Phase2Data(eval_root, donors, donor_info, n_episodes, train_seeds, eval_seeds)
    for w in donor_info["warnings"]:
        data.warnings.insert(0, w)
    an = Analysis(data, Bootstrap(n_boot, seed, episode_resampling))
    levels, families = an.levels(), an.families()
    n_used_incomplete = sum(p["used_in_stats"] for p in data.problems)
    stats = OrderedDict()
    stats["meta"] = OrderedDict(
        generated=datetime.datetime.now().isoformat(timespec="seconds"), eval_root=str(Path(eval_root).resolve()),
        bootstrap=int(n_boot), seed=int(seed), n_episodes=n_episodes, episode_resampling=episode_resampling,
        method=f"hierarchical bootstrap over (training seed, episode), episode draws {episode_resampling}; "
               "percentile 95% CI; per-episode success averaged over each training seed's eval seeds first",
        arms=ARM_LABEL, families={f: list(t) for f, t in FAMILIES.items()},
        donor_map=OrderedDict(path=donor_info["path"], sha256=donor_info["sha256"], source=donor_info["source"],
                              map=donors),
        episodes=OrderedDict((e, data.task_of[e]) for e in data.episodes))
    stats["completeness"] = OrderedDict(
        train_seeds=data.train_seeds, eval_seeds=data.eval_seeds, train_seeds_inferred=data.seeds_inferred["train"],
        eval_seeds_inferred=data.seeds_inferred["eval"], expected_runs=len(data.expected),
        complete_runs=len(data.runs) - n_used_incomplete, incomplete_runs_used=n_used_incomplete,
        missing_runs=sum(not p["used_in_stats"] for p in data.problems),
        partial_cells=sorted({f"{p['arm']}/{p['cell']}" for p in data.problems}),
        extra_cells=[f"{a}/{c}" for a, c in data.extra_cells], ignored_paths=data.ignored)
    stats["completeness"]["seed_warning"] = seed_inference_warning(stats["completeness"])
    stats["missing"] = data.problems
    stats["warnings"] = data.warnings
    stats["policy_ineligible"] = OrderedDict(
        convention=INELIGIBLE_CONVENTION,
        episodes_per_cell=OrderedDict((f"{a}/{c}", e["policy_ineligible_episodes"])
                                      for a, cells in levels.items() for c, e in cells.items() if e is not None))
    stats["gate_G1"] = an.gate(levels, families)
    stats["levels"] = levels
    stats["families"] = families
    stats["contrasts"] = an.contrasts()
    stats["contrasts_by_family"] = OrderedDict((f, an.contrasts(f)) for f in data.family_idx)
    stats["steering"] = an.steering()
    stats["cfg"] = an.cfg()
    stats["null"] = an.null()
    stats["warnings"] = data.warnings  # metric evaluation may have added warnings
    stats = jsonable(stats)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    (out / "tables.md").write_text(render(stats, data))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", required=True, help="EVAL_ROOT/<arm>/train_seed_<s>/<cell>/eval_seed_<e>/")
    ap.add_argument("--out", required=True, help="directory for tables.md and stats.json")
    ap.add_argument("--donors", default=str(DEFAULT_DONORS), help="wrong-task donor map JSON")
    ap.add_argument("--bootstrap", type=int, default=10_000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=None,
                    help="expected training seeds (default: every train_seed_<s> found under any arm)")
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=None,
                    help="expected eval seeds (default: every eval_seed_<e> found anywhere)")
    ap.add_argument("--n-episodes", type=int, default=N_EPISODES, help="episodes expected per run")
    ap.add_argument("--episode-resampling", choices=("crossed", "nested"), default="crossed",
                    help="crossed: one episode draw shared by all resampled training seeds (default); "
                         "nested: an independent episode draw per resampled seed")
    a = ap.parse_args(argv)
    stats = analyze(a.eval_root, a.out, a.donors, a.bootstrap, a.seed, a.train_seeds, a.eval_seeds, a.n_episodes,
                    a.episode_resampling)
    c, g = stats["completeness"], stats["gate_G1"]
    print(f"wrote {Path(a.out) / 'tables.md'} and {Path(a.out) / 'stats.json'}")
    print(f"runs: {c['complete_runs']} complete, {c['incomplete_runs_used']} incomplete (used), "
          f"{c['missing_runs']} missing of {c['expected_runs']} expected; {len(stats['warnings'])} warnings")
    if c["seed_warning"]:
        print(c["seed_warning"])
    print(f"G1: {gate_summary(g)}")
    return stats


if __name__ == "__main__":
    main()
