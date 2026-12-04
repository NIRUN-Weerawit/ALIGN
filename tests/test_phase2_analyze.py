"""Phase 2 analysis (scripts/phase2/analyze.py): levels, paired contrasts, gate G1, steering, missing runs.

Synthetic eval trees copy the structure (not the content) of real evaluator result.json files.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("phase2_analyze", REPO / "scripts" / "phase2" / "analyze.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

# Task counts of the 44 LIBERO-Goal development episodes (bowl 15, wine 9, drawer 8, others 12).
COUNTS = {
    "open the middle drawer of the cabinet": 4, "open the top drawer and put the bowl inside": 4,
    "push the plate to the front of the stove": 3, "put the bowl on the plate": 5, "put the bowl on the stove": 5,
    "put the bowl on top of the cabinet": 5, "put the cream cheese in the bowl": 4,
    "put the wine bottle on the rack": 4, "put the wine bottle on top of the cabinet": 5, "turn on the stove": 5,
}
_tasks = [t for t, n in COUNTS.items() for _ in range(n)]
TASKS = [_tasks[i] for i in np.random.default_rng(1).permutation(len(_tasks))]
IDS = [f"ep_{10 * i + 3:06d}" for i in range(len(TASKS))]
N_BOWL, N_WINE, N_DRAWER, N_OTHER = (sum(COUNTS[t] for t in fam) for fam in (A.BOWL, A.WINE, A.DRAWER, A.OTHERS))
assert (N_BOWL, N_WINE, N_DRAWER, N_OTHER) == (15, 9, 8, 12)
TRAIN_SEEDS, EVAL_SEEDS = (0, 1, 2), (42, 43)


def default_success(arm, cell, task):
    """B0 never; B1 wine only; O0 bowl only (cfg2: all; wrong/null: none); O1 all (wrong/null: wine only)."""
    spec = A.parse_cell(cell)
    if arm == "B0":
        return False
    if arm == "B1":
        return task in A.WINE
    if arm == "O0":
        return spec["condition"] == "correct" and (spec["cfg_weight"] == 2.0 or task in A.BOWL)
    return spec["condition"] == "correct" or task in A.WINE


def default_donor_reached(arm, cell, task):
    return arm == "O1" and task in A.BOWL


def make_result(arm, ts, cell, es, success=default_success, donor_reached=default_donor_reached, n=44,
                task_code=True, donor_sha=None, goal_matrix=None, mode=None, policy_text_override=None):
    spec = A.parse_cell(cell)
    ho = spec["kind"] == "ho"
    cond = spec["condition"]
    text_model = arm in A.CODE_ARMS
    goal_matrix = (cond == "wrong") if goal_matrix is None else goal_matrix
    episodes = []
    for eid, task in zip(IDS[:n], TASKS[:n]):
        ok = bool(success(arm, cell, task))
        switch_step = int(round(spec["frac"] * 100)) if ho else 17
        rec = {
            "episode": eid, "task_name": task, "n_steps": 150 if ok else 300, "memory_intervention": "normal",
            "episode_seed": 1234, "reference_steps": 100, "mean_error_replay": 1e-9, "mean_error_model": 0.03,
            "success": ok, "episode_success": ok, "success_before_handover": False, "success_after_handover": ok,
            "first_success_step": 149 if ok else None, "policy_eligible": True, "switch_step": switch_step,
            "task_context_mode": "handover" if ho else "dynamic", "task_context_selection": None,
            "termination_reason": "task_success" if ok else "max_steps", "task_estimation": None,
            "replay_check": {"valid": True, "task_success": True, "mean_position_error": 1e-9,
                             "initial_position_error": 0.0, "position_tolerance": 0.02,
                             "pose_alignment": "observation before action", "reason": None,
                             "initial_state_source": "demonstration"},
            "status": "evaluated",
            "switching": None if ho else {"config": {"schedule": "full", "first_fraction": spec["frac"]},
                                          "turns": [], "xvla_completed_task": False},
            "partner_noise": None, "mean_error_after_handover": 0.03,
        }
        donor = A.PREREGISTERED_DONORS[task]
        if text_model:
            rec["policy_task_text"] = task if cond == "correct" else donor if cond == "wrong" else None
        else:
            rec["policy_task_text"] = None
        if policy_text_override is not None:
            rec["policy_task_text"] = policy_text_override(task)
        if goal_matrix:
            goals = {t: None for t in A.INSTRUCTIONS}
            if ok:
                goals[task] = 149
            if donor_reached(arm, cell, task):
                goals[donor] = 80
            rec["goal_first_step"] = goals
        episodes.append(rec)
    k = sum(e["success"] for e in episodes)
    per_task = {}
    for e in episodes:
        t = per_task.setdefault(e["task_name"], {"success_count": 0, "n_episodes": 0})
        t["success_count"] += int(e["success"])
        t["n_episodes"] += 1
    ckpt = f"/ckpt/{arm}/seed_{ts}/intention_best.pt"
    out = {
        "policy_type": "align", "policy_metadata": {},
        "evaluation_args": {"data": "data/libero_goal.h5", "checkpoint": ckpt, "n_episodes": 44, "seed": es,
                            "max_steps": 300, "protocol": "handover" if ho else "switching",
                            "switch_at": spec["frac"] if ho else 0.4,
                            "switching_first_fraction": 0.4 if ho else spec["frac"],
                            "task_context_mode": "handover" if ho else "dynamic"},
        "evaluation_protocol": {"schema": "align-libero-evaluation-v4", "protocol": "handover" if ho else "switching",
                                "checkpoint_sha256": hashlib.sha256(ckpt.encode()).hexdigest(),
                                "episodes": [{"episode": e["episode"]} for e in episodes]},
        "evaluation_kind": "policy rollout", "evaluation_complete": n == 44, "expert_replay_all_passed": True,
        "qualified": n == 44, "replay_pass_count": n, "requested_episodes": 44, "n_policy_episodes": n,
        "n_evaluated_episodes": n, "episode_success_count": k, "episode_success_rate": f"{k}/{n}",
        "expert_completed_episodes": 0, "checkpoint": ckpt, "data": "data/libero_goal.h5", "alpha": 1.0,
        "rotation_convention": "libero", "n_episodes": n, "success_count": k, "success_rate": f"{k}/{n}",
        "diagnostic_success_rate": f"{k}/{n}", "per_task_success": per_task, "task_estimation": None,
        "switching_summary": None if ho else {"episodes": n}, "episodes": episodes,
        "aggregate": {"mean_replay_err": 1e-9, "mean_model_err": 0.03},
    }
    if task_code:
        out["task_code"] = {"mode": mode or cond,
                            "donor_map": "configs/phase2/wrong_task_donors.json" if cond == "wrong" else None,
                            "donor_map_sha256": donor_sha if cond == "wrong" else None,
                            "cfg_weight": spec["cfg_weight"], "goal_matrix": goal_matrix}
    return out


def run_dir(root, arm, ts, cell, es):
    return Path(root) / arm / f"train_seed_{ts}" / cell / f"eval_seed_{es}"


def write_run(root, arm, ts, cell, es, **kw):
    d = run_dir(root, arm, ts, cell, es)
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(make_result(arm, ts, cell, es, **kw)))
    d.with_name(d.name + ".log").write_text("Summary written\n")
    return d


@pytest.fixture
def donors(tmp_path):
    path = tmp_path / "donors.json"
    path.write_text(json.dumps({"_comment": "test copy", **A.PREREGISTERED_DONORS}, indent=2))
    return path


def build_tree(root, donors, arms=A.ARMS, train_seeds=TRAIN_SEEDS, eval_seeds=EVAL_SEEDS, **kw):
    sha = hashlib.sha256(Path(donors).read_bytes()).hexdigest()
    for arm in arms:
        for ts in train_seeds:
            for cell in A.expected_cells(arm):
                for es in eval_seeds:
                    write_run(root, arm, ts, cell, es, donor_sha=sha, **kw)
    return root


def analyze(root, out, donors, n_boot=2000, **kw):
    return A.analyze(root, out, donors, n_boot=n_boot, seed=0, **kw)


def pct(n, d=44):
    return 100.0 * n / d


# ------------------------------------------------------------------------- full synthetic tree
@pytest.fixture
def full(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors)
    stats = analyze(root, tmp_path / "out", donors)
    return stats, tmp_path


def test_full_tree_levels_complete_and_clean(full):
    stats, tmp = full
    assert stats["missing"] == [] and stats["warnings"] == []
    c = stats["completeness"]
    assert c["expected_runs"] == (6 * 2 + 14 * 2) * 3 * 2 and c["complete_runs"] == c["expected_runs"]
    assert c["train_seeds"] == [0, 1, 2] and c["eval_seeds"] == [42, 43]
    L = stats["levels"]
    for cell in A.BASE_CELLS:
        assert L["B0"][cell]["pct"] == 0 and L["B0"][cell]["ci_pct"] == [0, 0]
        assert L["B1"][cell]["pct"] == pytest.approx(pct(N_WINE), abs=1e-3)
        assert L["B1"][cell]["k"] == pytest.approx(N_WINE, abs=1e-3)
        assert L["O0"][cell]["k"] == pytest.approx(N_BOWL, abs=1e-3)
        assert L["O1"][cell]["pct"] == 100 and L["O1"][cell]["complete"]
        lo, hi = L["B1"][cell]["ci_pct"]
        assert lo < L["B1"][cell]["pct"] < hi
    e = L["O0"]["ho_0.0"]
    assert e["train_seeds"] == [0, 1, 2] and e["n_runs"] == 6
    assert e["per_run_k"] == {str(ts): {"42": N_BOWL, "43": N_BOWL} for ts in TRAIN_SEEDS}
    assert e["iqm_pct"] == pytest.approx(pct(N_BOWL), abs=1e-3)  # 3 seeds: IQM = mean
    assert e["iqm_seed_x_task_pct"] is not None
    assert "ho_0.0__wrong" not in L["B0"]
    md = (tmp / "out" / "tables.md").read_text()
    assert "All expected runs are present and complete." in md
    assert f"{pct(N_BOWL):.1f}" in md


def test_full_tree_contrasts_and_interaction(full):
    stats, _ = full
    C = stats["contrasts"]
    expect = {"history B1-B0": N_WINE, "history O1-O0": 44 - N_BOWL, "code O0-B0": N_BOWL,
              "code O1-B1": 44 - N_WINE, "interaction (O1-O0)-(B1-B0)": (44 - N_BOWL) - N_WINE}
    for name, k in expect.items():
        for cell in A.BASE_CELLS:
            e = C[name][cell]
            assert e["available"] and e["complete"] and e["paired_by"] == "seed"
            assert e["diff_k"] == pytest.approx(k, abs=1e-3), (name, cell)
            assert e["diff_pp"] == pytest.approx(pct(k), abs=1e-3)
            assert e["ci_pp"][0] <= e["diff_pp"] <= e["ci_pp"][1]
            assert e["excludes_zero"]
    F = stats["contrasts_by_family"]
    assert F["bowl"]["code O1-B1"]["ho_0.0"]["diff_pp"] == 100
    wine = F["wine"]["code O1-B1"]["ho_0.0"]
    assert wine["diff_pp"] == 0 and wine["ci_pp"] == [0, 0] and not wine["excludes_zero"]
    assert F["others"]["history B1-B0"]["sw_0.4"]["diff_pp"] == 0
    fam = stats["families"]["O0"]["ho_0.2"]
    assert fam["bowl"]["pct"] == 100 and fam["bowl"]["n_episodes"] == N_BOWL
    assert fam["wine"]["pct"] == 0 and fam["others"]["pct"] == 0 and fam["others"]["n_episodes"] == N_OTHER
    assert fam["drawer"]["pct"] == 0 and fam["drawer"]["n_episodes"] == N_DRAWER
    assert list(stats["meta"]["families"]) == ["bowl", "wine", "drawer", "others"]
    assert stats["meta"]["families"]["bowl"] == list(A.BOWL)
    assert list(F) == ["bowl", "wine", "drawer", "others"]


def test_full_tree_gate_pass(full):
    stats, tmp = full
    g = stats["gate_G1"]
    assert g["verdict"] == "PASS" and g["pass_overall"] and g["pass_bowl"] and g["ci_lower_clears"]
    assert g["enough_seeds"] and g["complete"] and not g["provisional"]
    assert g["bowl"]["n_episodes"] == N_BOWL
    assert "**G1: PASS** (CI lower bounds clear both thresholds)." in (tmp / "out" / "tables.md").read_text()


def test_full_tree_steering(full):
    stats, _ = full
    s = stats["steering"]["O1 ho_0.0__wrong"]
    assert s["n_runs"] == 6 and s["n_runs_with_goal_matrix"] == 6
    assert s["donor_reached"]["k"] == pytest.approx(N_BOWL, abs=1e-3)
    assert s["true_success"]["k"] == pytest.approx(N_WINE, abs=1e-3)
    assert s["neither"]["k"] == pytest.approx(N_DRAWER + N_OTHER, abs=1e-3)
    assert s["both"]["k"] == 0 and s["donor_only"]["k"] == pytest.approx(N_BOWL, abs=1e-3)
    # donor reached at step 80 >= switch step 0
    assert s["donor_reached_after_switch"]["k"] == pytest.approx(N_BOWL, abs=1e-3)
    assert s["true_success_wrong_minus_correct"]["diff_k"] == pytest.approx(N_WINE - 44, abs=1e-3)
    assert s["donor_reached_under_correct_code"] is None  # no goal matrix recorded in the correct cell
    stove = s["per_true_task"]["put the bowl on the stove"]
    assert stove["donor"] == "put the bowl on the plate"
    assert stove["n"] == 5 * 6 and stove["donor_reached"] == 30 and stove["true_success"] == 0
    rack = s["per_true_task"]["put the wine bottle on the rack"]
    assert rack["true_success"] == 4 * 6 and rack["donor_reached"] == 0 and rack["neither"] == 0
    stove_on = s["per_true_task"]["turn on the stove"]
    assert stove_on["neither"] == 5 * 6
    s0 = stats["steering"]["O0 ho_0.2__wrong"]
    assert s0["donor_reached"]["k"] == 0 and s0["neither"]["k"] == 44


def test_steering_controls_with_goal_matrix_everywhere(tmp_path, donors):
    """Launcher records the goal matrix on all O cells and on B handover cells: controls become available."""
    def donor_reached(arm, cell, task):
        if cell.endswith("__wrong"):
            return arm == "O1" and task in A.BOWL
        return arm == "B1" and task == "put the bowl on the stove"  # 5 accidental donor hits per run

    sha = hashlib.sha256(Path(donors).read_bytes()).hexdigest()
    root = tmp_path / "eval"
    for arm in ("B1", "O1"):
        for ts in (0, 1, 2):
            for cell in A.expected_cells(arm):
                write_run(root, arm, ts, cell, 42, donor_sha=sha, donor_reached=donor_reached,
                          goal_matrix=cell.startswith("ho"))
    stats = analyze(root, tmp_path / "out", donors)
    assert stats["warnings"] == []
    s = stats["steering"]["O1 ho_0.0__wrong"]
    assert s["donor_reached_under_correct_code"]["k"] == 0
    assert s["donor_reached_matched_B_arm"]["k"] == pytest.approx(5, abs=1e-3)
    assert s["donor_reached_wrong_minus_correct"]["diff_k"] == pytest.approx(N_BOWL, abs=1e-3)
    assert stats["steering"]["O0 ho_0.0__wrong"]["donor_reached_matched_B_arm"] is None  # no B0 runs


def test_donor_goal_held_at_reset_is_not_steering(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("O1",), train_seeds=(0,), eval_seeds=(42,))
    path = run_dir(root, "O1", 0, "ho_0.0__wrong", 42) / "result.json"
    r = json.loads(path.read_text())
    for e in r["episodes"]:
        g = e["goal_first_step"]
        if e["task_name"] in A.BOWL:
            g[A.PREREGISTERED_DONORS[e["task_name"]]] = -1
        e["goal_first_step"] = {k.upper().replace(" ", "_"): v for k, v in g.items()}  # BDDL-style keys
    lost = next(e for e in r["episodes"] if e["task_name"] == "turn on the stove")
    lost.pop("goal_first_step")
    path.write_text(json.dumps(r))
    stats = analyze(root, tmp_path / "out", donors)
    s = stats["steering"]["O1 ho_0.0__wrong"]
    assert s["n_runs_with_goal_matrix"] == 1
    assert s["donor_reached"]["k"] == 0 and s["neither"]["k"] == pytest.approx(44 * (44 - N_WINE - 1) / 43)
    assert s["donor_reached"]["episode_coverage"] == pytest.approx(43 / 44, abs=1e-4)
    assert not s["donor_reached"]["complete"]
    assert s["true_success"]["complete"]
    assert any("held at reset" in w for w in stats["warnings"])
    assert not any("not a goal_first_step key" in w for w in stats["warnings"])


def test_full_tree_cfg_and_null(full):
    stats, _ = full
    cfg = stats["cfg"]["O0 ho_0.0"]
    assert list(cfg) == ["1", "2", "3"] and cfg["1"]["cell"] == "ho_0.0" and cfg["1"]["minus_w1"] is None
    assert cfg["2"]["level"]["pct"] == 100
    assert cfg["2"]["minus_w1"]["diff_k"] == pytest.approx(44 - N_BOWL, abs=1e-3)
    assert cfg["3"]["minus_w1"]["diff_k"] == 0
    nul = stats["null"]["O1 null vs B1 @ ho_0.0"]
    assert nul["null"]["k"] == pytest.approx(N_WINE, abs=1e-3)
    assert nul["null_minus_baseline"]["diff_pp"] == 0
    assert nul["correct_minus_null"]["diff_k"] == pytest.approx(44 - N_WINE, abs=1e-3)
    assert stats["null"]["O0 null vs B0 @ ho_0.2"]["null_minus_baseline"]["diff_pp"] == 0


def test_bootstrap_resamples_training_seeds_and_episodes():
    boot = A.Bootstrap(4000, 0)
    point, lo, hi, p = boot.summarize(np.array([[1.0] * 44, [0.0] * 44]))
    assert point == 0.5 and lo == 0.0 and hi == 1.0  # seed-level resampling: replicates in {0, .5, 1}
    point, lo, hi, p = boot.summarize(np.array([[1.0] * 22 + [0.0] * 22]))
    assert point == 0.5 and 0.3 < lo < 0.45 and 0.55 < hi < 0.7  # episode-level resampling
    assert boot.summarize(np.full((2, 44), np.nan)) is None
    a = A.Bootstrap(500, 7).summarize(np.random.default_rng(0).random((3, 44)))
    b = A.Bootstrap(500, 7).summarize(np.random.default_rng(0).random((3, 44)))
    assert a == b  # fixed RNG


def test_nested_episode_resampling_option():
    M = np.random.default_rng(3).integers(0, 2, size=(3, 44)).astype(float)
    crossed = A.Bootstrap(4000, 0, "crossed").summarize(M)
    nested = A.Bootstrap(4000, 0, "nested").summarize(M)
    assert crossed[0] == nested[0] == M.mean()
    assert nested[1] < M.mean() < nested[2]
    with pytest.raises(ValueError):
        A.Bootstrap(10, 0, "other")


def test_trim_mean_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    for x in ([1, 2, 3], [1, 2, 3, 10], [5, 1, 9, 2, 7, 3, 8, 4]):
        assert A.trim_mean(x) == pytest.approx(scipy_stats.trim_mean(x, 0.25))


# ------------------------------------------------------------------------- gate logic
def test_gate_fails_when_bowl_family_below_80(tmp_path, donors):
    weak = ("put the bowl on the stove", "put the bowl on the plate")

    def success(arm, cell, task):
        if arm == "O1" and cell == "ho_0.0":
            return task not in weak  # 34/44 overall (77%), bowl 5/15 (33%)
        return default_success(arm, cell, task)

    root = build_tree(tmp_path / "eval", donors, arms=("O1",), success=success)
    g = analyze(root, tmp_path / "out", donors)["gate_G1"]
    assert g["overall"]["k"] == pytest.approx(34, abs=1e-3) and g["bowl"]["k"] == pytest.approx(5, abs=1e-3)
    assert g["bowl"]["n_episodes"] == N_BOWL == 15
    assert g["pass_overall"] and not g["pass_bowl"] and g["verdict"] == "FAIL" and g["ci_upper_below"]


def test_gate_fails_when_overall_below_70(tmp_path, donors):
    def success(arm, cell, task):
        return task in A.BOWL if (arm, cell) == ("O1", "ho_0.0") else default_success(arm, cell, task)

    root = build_tree(tmp_path / "eval", donors, arms=("O1",), success=success)
    g = analyze(root, tmp_path / "out", donors)["gate_G1"]
    assert g["pass_bowl"] and not g["pass_overall"] and g["verdict"] == "FAIL"


def test_gate_not_evaluated_without_o1(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("B0",))
    stats = analyze(root, tmp_path / "out", donors)
    assert stats["gate_G1"]["verdict"] == "NOT EVALUATED"
    assert "**NOT EVALUATED** (O1 ho_0.0 has no data)." in (tmp_path / "out" / "tables.md").read_text()


def test_gate_provisional_on_partial_data_and_stdout_matches_tables(tmp_path, donors, capsys):
    weak = ("put the bowl on the stove", "put the bowl on the plate")

    def success(arm, cell, task):
        return task not in weak if (arm, cell) == ("O1", "ho_0.0") else default_success(arm, cell, task)

    root = build_tree(tmp_path / "eval", donors, arms=("O1",), success=success)
    d = run_dir(root, "O1", 1, "ho_0.0", 43)
    (d / "result.json").unlink()
    d.rmdir()
    d.with_name(d.name + ".log").unlink()
    stats = A.main(["--eval-root", str(root), "--out", str(tmp_path / "o"), "--donors", str(donors),
                    "--bootstrap", "500", "--train-seeds", "0", "1", "2", "--eval-seeds", "42", "43"])
    g = stats["gate_G1"]
    assert g["n_train_seeds"] == 3 and not g["complete"] and g["provisional"]
    assert g["verdict"] == "PROVISIONAL FAIL" and g["pass_overall"] and not g["pass_bowl"]
    assert "partial data" in g["qualifiers"]
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("G1: "))
    assert line == "G1: " + A.gate_summary(g) and "partial data" in line
    md = (tmp_path / "o" / "tables.md").read_text()
    assert f"**G1: {g['verdict']}** ({'; '.join(g['qualifiers'])})." in md
    assert line[len("G1: PROVISIONAL FAIL "):] in md  # same qualifiers in both
    assert "were inferred from the tree" not in out and "were inferred from the tree" not in md


def test_gate_provisional_with_one_training_seed(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("O1",), train_seeds=(0,), eval_seeds=(42,))
    g = analyze(root, tmp_path / "out", donors)["gate_G1"]
    assert g["complete"] and g["n_train_seeds"] == 1 and g["verdict"] == "PROVISIONAL PASS"
    assert g["pass_overall"] and g["pass_bowl"]
    assert "**G1: PROVISIONAL PASS**" in (tmp_path / "out" / "tables.md").read_text()


# ------------------------------------------------------------------------- missing data
def test_missing_incomplete_and_failed_runs_are_reported(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("B0", "B1", "O1"))
    # absent: the whole eval-seed directory and log of O1 seed 1 ho_0.2 eval 43
    d = run_dir(root, "O1", 1, "ho_0.2", 43)
    (d / "result.json").unlink()
    d.rmdir()
    d.with_name(d.name + ".log").unlink()
    # incomplete: 40 of 44 episodes, evaluation_complete false
    write_run(root, "B0", 0, "sw_0.4", 42, n=40)
    # failed: no result.json, partial progress file, traceback in the log
    d = run_dir(root, "B1", 2, "ho_0.1", 42)
    (d / "result.json").unlink()
    (d / "episode_results.json").write_text(json.dumps({"episodes": [{}] * 7, "requested_episodes": 44}))
    d.with_name(d.name + ".log").write_text("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n")
    stats = analyze(root, tmp_path / "out", donors)

    miss = {(p["arm"], p["train_seed"], p["cell"], p["eval_seed"]): p for p in stats["missing"]}
    absent = miss[("O1", 1, "ho_0.2", 43)]
    assert absent["status"] == "absent" and not absent["used_in_stats"]
    inc = miss[("B0", 0, "sw_0.4", 42)]
    assert inc["status"] == "incomplete" and "40/44" in inc["detail"] and inc["used_in_stats"]
    failed = miss[("B1", 2, "ho_0.1", 42)]
    assert failed["status"] == "failed" and "7/44" in failed["detail"] and "RuntimeError" in failed["detail"]
    o0 = [p for p in stats["missing"] if p["arm"] == "O0"]
    assert len(o0) == 14 * 3 * 2 and all(p["status"] == "absent" for p in o0)
    c = stats["completeness"]
    assert c["missing_runs"] == 2 + 14 * 3 * 2 and c["incomplete_runs_used"] == 1
    assert "O1/ho_0.2" in c["partial_cells"] and "B0/sw_0.4" in c["partial_cells"]

    L = stats["levels"]
    # computed on what exists, flagged partial
    assert L["O1"]["ho_0.2"]["n_runs"] == 5 and not L["O1"]["ho_0.2"]["complete"]
    assert L["O1"]["ho_0.2"]["pct"] == 100
    assert L["B0"]["sw_0.4"]["n_runs"] == 6 and not L["B0"]["sw_0.4"]["complete"]
    assert L["O1"]["ho_0.4"]["complete"]
    assert L["O0"]["ho_0.0"] is None
    C = stats["contrasts"]
    assert not C["code O0-B0"]["ho_0.0"]["available"] and C["code O0-B0"]["ho_0.0"]["missing"] == ["O0/ho_0.0"]
    assert C["code O1-B1"]["ho_0.2"]["available"] and not C["code O1-B1"]["ho_0.2"]["complete"]
    assert C["code O1-B1"]["ho_0.2"]["diff_k"] == pytest.approx(44 - N_WINE, abs=1e-3)

    md = (tmp_path / "out" / "tables.md").read_text()
    top = md.split("## Gate G1")[0]
    assert "**O0**: no runs at all (84 expected runs absent)" in top
    assert "O1 train_seed_1 ho_0.2: eval seeds 43 absent" in top
    assert "B0 train_seed_0 sw_0.4 eval_seed_42: **incomplete** (40/44 episodes; evaluation_complete is false)" in top
    assert "B1 train_seed_2 ho_0.1 eval_seed_42: **failed**" in top
    assert " †" in md  # partial cells are marked


def test_missing_training_seed_is_expected_from_other_arms(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("B0", "B1"))
    build_tree(root, donors, arms=("O1",), train_seeds=(0, 1))
    stats = analyze(root, tmp_path / "out", donors)
    o1 = {(p["train_seed"], p["cell"]) for p in stats["missing"] if p["arm"] == "O1"}
    assert {ts for ts, _ in o1} == {2} and len(o1) == 14
    e = stats["contrasts"]["code O1-B1"]["ho_0.0"]
    assert e["train_seeds"] == [0, 1] and e["dropped_unpaired_train_seeds"] == [2] and not e["complete"]
    g = stats["gate_G1"]
    assert g["n_train_seeds"] == 2 and not g["enough_seeds"] and g["provisional"]
    assert g["verdict"] == "PROVISIONAL PASS" and g["pass_overall"] and g["pass_bowl"]
    assert "only 2 training seed(s); the plan requires 3" in g["qualifiers"]


def test_explicit_seed_lists(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("B0",), train_seeds=(0,), eval_seeds=(42,))
    stats = analyze(root, tmp_path / "out", donors, train_seeds=[0, 5], eval_seeds=[42, 43])
    c = stats["completeness"]
    assert c["train_seeds"] == [0, 5] and c["eval_seeds"] == [42, 43] and not c["train_seeds_inferred"]
    assert c["expected_runs"] == (6 * 2 + 14 * 2) * 2 * 2 and c["complete_runs"] == 6
    assert c["seed_warning"] is None
    assert "were inferred from the tree" not in (tmp_path / "out" / "tables.md").read_text()


def test_unpaired_seed_values_fall_back_to_index_pairing(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("B1",), train_seeds=(0,))
    build_tree(root, donors, arms=("O1",), train_seeds=(7,))
    stats = analyze(root, tmp_path / "out", donors, train_seeds=None)
    e = stats["contrasts"]["code O1-B1"]["ho_0.0"]
    assert e["available"] and e["paired_by"].startswith("sorted index")
    assert "‡" in (tmp_path / "out" / "tables.md").read_text()


# ------------------------------------------------------------------------- consistency warnings
def test_condition_and_text_mismatches_are_warned(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("O1",), train_seeds=(0,), eval_seeds=(42,))
    write_run(root, "O1", 0, "ho_0.0__wrong", 42, mode="correct",
              donor_sha=hashlib.sha256(Path(donors).read_bytes()).hexdigest())
    write_run(root, "O1", 0, "ho_0.2__null", 42, task_code=False)
    write_run(root, "O1", 0, "ho_0.2__wrong", 42, donor_sha="0" * 64,
              policy_text_override=lambda task: task)  # policy got the TRUE task in a wrong cell
    stats = analyze(root, tmp_path / "out", donors)
    w = "\n".join(stats["warnings"])
    assert "task_code.mode='correct' but cell 'ho_0.0__wrong' implies 'wrong'" in w
    assert "ho_0.2__null/eval_seed_42/result.json: no task_code block" in w
    assert "donor_map_sha256 differs" in w
    assert "wrong-code episode received the TRUE task in 44 episodes" in w
    assert "Consistency warnings" in (tmp_path / "out" / "tables.md").read_text()


def test_legacy_results_without_new_fields(tmp_path, donors):
    """Older evaluator output: no task_code block, policy_task_text or goal_first_step."""
    root = tmp_path / "eval"
    for ts in (0, 1, 2):
        for es in (42, 43):
            for cell in ("ho_0.2", "ho_0.0__wrong"):
                d = run_dir(root, "O1", ts, cell, es)
                d.mkdir(parents=True)
                r = make_result("O1", ts, cell, es, task_code=False, goal_matrix=False)
                for e in r["episodes"]:
                    e.pop("policy_task_text")
                (d / "result.json").write_text(json.dumps(r))
    stats = analyze(root, tmp_path / "out", donors)
    assert stats["levels"]["O1"]["ho_0.2"]["pct"] == 100
    s = stats["steering"]["O1 ho_0.0__wrong"]
    assert s["true_success"]["k"] == pytest.approx(N_WINE, abs=1e-3)
    assert s["donor_reached"] is None and s["n_runs_with_goal_matrix"] == 0
    w = "\n".join(stats["warnings"])
    assert "no task_code block; the ho_0.0__wrong condition cannot be verified" in w
    assert not any("ho_0.2/" in x for x in stats["warnings"])  # plain cells need no task_code block


# ------------------------------------------------------------------------- donor map and cells
def test_donor_map_loading(tmp_path):
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps({"_comment": "x", **A.PREREGISTERED_DONORS}))
    m, info = A.load_donor_map(flat)
    assert dict(m) == dict(A.PREREGISTERED_DONORS) and info["warnings"] == [] and info["source"] == "file"
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"donors": dict(A.PREREGISTERED_DONORS)}))
    assert dict(A.load_donor_map(nested)[0]) == dict(A.PREREGISTERED_DONORS)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({t: t for t in A.INSTRUCTIONS}))
    assert any("derangement" in w for w in A.load_donor_map(bad)[1]["warnings"])
    m, info = A.load_donor_map(tmp_path / "absent.json")
    assert dict(m) == dict(A.PREREGISTERED_DONORS) and "not found" in info["warnings"][0]
    repo_file = REPO / "configs" / "phase2" / "wrong_task_donors.json"
    if repo_file.is_file():
        m, info = A.load_donor_map(repo_file)
        assert dict(m) == dict(A.PREREGISTERED_DONORS) and info["warnings"] == []


def test_preregistered_donor_map_is_a_derangement():
    m = A.PREREGISTERED_DONORS
    assert set(m) == set(A.INSTRUCTIONS) == set(m.values()) and all(k != v for k, v in m.items())
    # pre-registered: one bowl-object cycle plate -> cabinet -> top-drawer-bowl -> stove -> plate (it crosses
    # the bowl and drawer families) and three swaps
    cycle = ["put the bowl on the plate", "put the bowl on top of the cabinet",
             "open the top drawer and put the bowl inside", "put the bowl on the stove"]
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        assert m[a] == b
    for a, b in (("put the wine bottle on the rack", "put the wine bottle on top of the cabinet"),
                 ("turn on the stove", "push the plate to the front of the stove"),
                 ("open the middle drawer of the cabinet", "put the cream cheese in the bowl")):
        assert m[a] == b and m[b] == a


def test_families_match_preregistered_endpoints():
    assert list(A.FAMILIES) == ["bowl", "wine", "drawer", "others"]
    assert set(A.FAMILIES["bowl"]) == {"put the bowl on the plate", "put the bowl on the stove",
                                       "put the bowl on top of the cabinet"}
    assert set(A.FAMILIES["drawer"]) == {"open the middle drawer of the cabinet",
                                         "open the top drawer and put the bowl inside"}
    assert sorted(t for f in A.FAMILIES.values() for t in f) == sorted(COUNTS) == list(A.INSTRUCTIONS)
    assert {f: sum(COUNTS[t] for t in ts) for f, ts in A.FAMILIES.items()} == dict(bowl=15, wine=9, drawer=8,
                                                                                 others=12)


def test_cell_names():
    assert A.parse_cell("ho_0.2__cfg2") == dict(kind="ho", frac=0.2, base="ho_0.2", condition="correct",
                                                 cfg_weight=2.0)
    assert A.parse_cell("ho_0.0__wrong")["condition"] == "wrong"
    assert A.parse_cell("sw_0.4")["kind"] == "sw" and A.parse_cell("bogus") is None
    assert A.fmt_weight(2.0) == "2" and A.fmt_weight(1.5) == "1.5"
    assert A.code_cells() == ("ho_0.0__wrong", "ho_0.0__null", "ho_0.0__cfg2", "ho_0.0__cfg3",
                              "ho_0.2__wrong", "ho_0.2__null", "ho_0.2__cfg2", "ho_0.2__cfg3")
    assert A.normalize_instruction('["put the bowl on the plate", "x"]') == "put the bowl on the plate"
    assert A.normalize_instruction(b"Put_the_bowl  on the PLATE ") == "put the bowl on the plate"
    assert A.normalize_instruction(None) is None


def test_extra_cells_are_reported_and_analysed(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("O1",), train_seeds=(0,), eval_seeds=(42,))
    write_run(root, "O1", 0, "ho_0.0__cfg1.5", 42, donor_sha=None)
    write_run(root, "B0", 0, "ho_0.3", 42)
    (root / "notes").mkdir()
    stats = analyze(root, tmp_path / "out", donors)
    assert stats["completeness"]["extra_cells"] == ["B0/ho_0.3", "O1/ho_0.0__cfg1.5"]
    assert list(stats["cfg"]["O1 ho_0.0"]) == ["1", "1.5", "2", "3"]
    assert stats["cfg"]["O1 ho_0.0"]["1.5"]["level"]["pct"] == 100
    assert stats["levels"]["B0"]["ho_0.3"]["pct"] == 0
    assert any(p.startswith("notes/") for p in stats["completeness"]["ignored_paths"])
    md = (tmp_path / "out" / "tables.md").read_text()
    assert "## Extra cells" in md and "w=1.5" in md


def test_empty_eval_root(tmp_path, donors):
    stats = analyze(tmp_path / "nothing", tmp_path / "out", donors)
    assert stats["completeness"]["expected_runs"] == 0 and stats["gate_G1"]["verdict"] == "NOT EVALUATED"
    assert any("no runs found" in w for w in stats["warnings"])
    assert "**No runs found.**" in (tmp_path / "out" / "tables.md").read_text()


def test_cli_writes_outputs(tmp_path, donors, capsys):
    root = build_tree(tmp_path / "eval", donors, arms=("B0",), train_seeds=(0,), eval_seeds=(42,))
    A.main(["--eval-root", str(root), "--out", str(tmp_path / "o"), "--donors", str(donors),
            "--bootstrap", "200", "--seed", "3"])
    stats = json.loads((tmp_path / "o" / "stats.json").read_text())
    assert stats["meta"]["bootstrap"] == 200 and stats["meta"]["seed"] == 3
    md = (tmp_path / "o" / "tables.md").read_text()
    assert md.startswith("# Phase 2")
    out = capsys.readouterr().out
    assert "G1: NOT EVALUATED (O1 ho_0.0 has no data)" in out
    warning = stats["completeness"]["seed_warning"]
    assert warning.startswith("Warning: training seeds [0] and eval seeds [42] were inferred from the tree")
    assert warning in out.splitlines() and f"**{warning}**" in md


def test_policy_ineligible_episodes_are_counted_and_kept(tmp_path, donors):
    root = build_tree(tmp_path / "eval", donors, arms=("O1",), train_seeds=(0,), eval_seeds=(42, 43))
    path = run_dir(root, "O1", 0, "ho_0.0", 43) / "result.json"
    r = json.loads(path.read_text())
    for e in r["episodes"][:3]:  # expert prefix solved the task: not credited to the policy
        e.update(policy_eligible=False, success=False, success_before_handover=True)
    r["success_count"] = sum(e["success"] for e in r["episodes"])
    path.write_text(json.dumps(r))
    path = run_dir(root, "O1", 0, "ho_0.2", 42) / "result.json"
    r = json.loads(path.read_text())
    for e in r["episodes"]:
        e.pop("policy_eligible")  # older evaluator output: absent means eligible
    path.write_text(json.dumps(r))
    stats = analyze(root, tmp_path / "out", donors)
    e = stats["levels"]["O1"]["ho_0.0"]
    assert e["policy_ineligible_episodes"] == 3 and e["episode_rollouts"] == 88
    assert e["policy_ineligible_per_run"] == {"0": {"42": 0, "43": 3}}
    assert e["n_episodes"] == 44 and e["k"] == pytest.approx(44 - 1.5, abs=1e-3)  # intent-to-treat: all 44 kept
    assert stats["levels"]["O1"]["ho_0.2"]["policy_ineligible_episodes"] == 0
    cells = stats["policy_ineligible"]["episodes_per_cell"]
    assert cells["O1/ho_0.0"] == 3 and cells["O1/ho_0.2"] == 0 and stats["warnings"] == []
    md = (tmp_path / "out" / "tables.md").read_text()
    top = md.split("## Gate G1")[0]
    assert "cells with policy-ineligible episodes" in top
    assert "- O1 ho_0.0: 3 of 88 episode rollouts (train 0 / eval 43: 3)" in top
    assert A.INELIGIBLE_CONVENTION in top and "O1 ho_0.2:" not in top


def test_full_tree_has_no_ineligible_warning_and_states_pairing(full):
    stats, tmp = full
    md = (tmp / "out" / "tables.md").read_text()
    assert "policy-ineligible" not in md
    assert md.count(A.PAIRING_NOTE) == 1
    assert all(v == 0 for v in stats["policy_ineligible"]["episodes_per_cell"].values())
    assert "drawer = open the middle drawer of the cabinet; open the top drawer and put the bowl inside." in md


# ------------------------------------------------------------------------- real evaluator output
TWIN = REPO / "reports" / "twin_eval_20261202" / "runs" / "twin_no_memory_helios"


@pytest.mark.skipif(not (TWIN / "ho_0.2" / "seed_42" / "result.json").is_file(), reason="twin runs not present")
def test_real_twin_runs_reproduce_conclusion(tmp_path, donors):
    """The helios twin (CONCLUSION.md: HO 20% 34.3, HO 40% 33.0, SW 0.2 37.7, SW 0.4 40.3) placed as B1."""
    root = tmp_path / "eval"
    for cell in ("ho_0.2", "ho_0.4", "sw_0.2", "sw_0.4"):
        for s in (42, 43, 44):
            d = run_dir(root, "B1", 42, cell, s)
            d.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(TWIN / cell / f"seed_{s}", d)
    stats = analyze(root, tmp_path / "out", donors)
    L = stats["levels"]["B1"]
    got = [round(L[c]["k"], 1) for c in ("ho_0.2", "ho_0.4", "sw_0.2", "sw_0.4")]
    assert got == [34.3, 33.0, 37.7, 40.3]
    assert L["ho_0.2"]["per_run_k"] == {"42": {"42": 33, "43": 35, "44": 35}}
    assert stats["warnings"] == []
    assert {(p["arm"], p["cell"]) for p in stats["missing"] if p["arm"] == "B1"} == {("B1", "ho_0.0"), ("B1", "ho_0.1")}
    assert sum(stats["families"]["B1"]["ho_0.2"][f]["n_episodes"] for f in A.FAMILIES) == 44
