"""Seed ensemble (camlog.ensemble) on tiny synthetic prediction files: no dataset, no model, no GPU."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from camlog import ensemble as ens
from camlog.classes import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def _row(i: int, gold: str, probs: np.ndarray) -> dict:
    order = np.argsort(-probs, kind="stable")
    return {"item_id": f"C{i:03d}__curve", "clip_id": f"C{i:03d}", "gold": gold, "accept": [gold],
            "pred": CLASSES[order[0]], "top2": [CLASSES[order[0]], CLASSES[order[1]]],
            "probs": {c: round(float(p), 4) for c, p in zip(CLASSES, probs, strict=True)}}


def _runs(tmp_path: Path, n_log: int = 12, n_neg: int = 4, seed: int = 0) -> Path:
    """Five seed runs with recorded dev and test predictions (Dirichlet probabilities, random gold)."""
    rng = np.random.default_rng(seed)
    golds = [CLASSES[k] for k in rng.integers(0, len(CLASSES) - 1, n_log)] + ["not_log"] * n_neg
    for run in ens.SEEDS5:
        d = tmp_path / "model" / run
        d.mkdir(parents=True)
        for split in ("dev", "test"):
            rows = [_row(i, g, rng.dirichlet(np.ones(len(CLASSES)))) for i, g in enumerate(golds)]
            (d / f"preds_real_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _onehot_rows(golds: list[str], preds: list[str]) -> list[dict]:
    return [_row(i, g, np.eye(len(CLASSES))[CLASSES.index(p)]) for i, (g, p) in enumerate(zip(golds, preds,
                                                                                              strict=True))]


def test_ensemble_is_the_mean_probability_and_its_argmax() -> None:
    a = np.zeros(len(CLASSES))
    a[[0, 1]] = [0.6, 0.4]
    b = np.zeros(len(CLASSES))
    b[[0, 1, 2]] = [0.0, 0.5, 0.5]
    rows = ens.ensemble_rows([[_row(0, CLASSES[1], a)], [_row(0, CLASSES[1], b)]])
    assert rows[0]["probs"][CLASSES[0]] == pytest.approx(0.3)
    assert rows[0]["probs"][CLASSES[1]] == pytest.approx(0.45)
    assert rows[0]["pred"] == CLASSES[1] and rows[0]["top2"] == [CLASSES[1], CLASSES[0]]
    assert rows[0]["margin"] == pytest.approx(0.15)


def test_ensemble_tie_goes_to_the_first_class() -> None:
    p = np.zeros(len(CLASSES))
    p[[2, 5]] = 0.5
    assert ens.ensemble_rows([[_row(0, "not_log", p)]] * 3)[0]["pred"] == CLASSES[2]


def test_ensemble_refuses_misaligned_runs() -> None:
    p = np.full(len(CLASSES), 1 / len(CLASSES))
    with pytest.raises(ValueError, match="same clips"):
        ens.ensemble_rows([[_row(0, CLASSES[0], p)], [_row(1, CLASSES[0], p)]])
    with pytest.raises(ValueError, match="same clips"):
        ens.ensemble_rows([[_row(0, CLASSES[0], p)], [_row(0, CLASSES[1], p)]])


def test_score_seed_means_and_ensembles_by_hand() -> None:
    """Two Log clips and one not-Log clip with one-hot seeds: every system's accuracy is countable by hand."""
    g = [CLASSES[0], CLASSES[1], "not_log"]
    w = CLASSES[3]
    per_seed = {
        ens.SEEDS5[0]: _onehot_rows(g, [g[0], w, "not_log"]),
        ens.SEEDS5[1]: _onehot_rows(g, [g[0], w, "not_log"]),
        ens.SEEDS5[2]: _onehot_rows(g, [w, g[1], "not_log"]),
        ens.SEEDS5[3]: _onehot_rows(g, [w, g[1], w]),
        ens.SEEDS5[4]: _onehot_rows(g, [w, g[1], "not_log"]),
    }
    res = ens.score(per_seed, b=200)
    S = res["systems"]
    assert S["specialist:seeds3"]["log_acc"][0] == pytest.approx((2 / 3 + 1 / 3) / 2)
    assert S["specialist:seeds5"]["log_acc"][0] == pytest.approx((2 / 5 + 3 / 5) / 2)
    assert S["specialist:ens3"]["log_acc"][0] == pytest.approx(0.5)       # clip 0 right (2 of 3), clip 1 wrong
    assert S["specialist:ens5"]["log_acc"][0] == pytest.approx(0.5)       # clip 0: 3 votes for w, clip 1: right
    assert S["specialist:ens5"]["notlog_recall"][0] == pytest.approx(1.0)
    assert res["seed_band"]["log_acc"] == {"min": 0.5, "max": 0.5, "values": [0.5] * 5}
    assert res["seed_band"]["notlog_recall"]["min"] == pytest.approx(0.0)       # seed 3 misses the not-Log clip
    pair = res["pairs"]["specialist:ens5 - specialist:seeds3"]
    assert pair["diff"] == pytest.approx(0.0)
    assert set(res["pairs"]) == {" - ".join(p) for p in ens.PAIRS}


def _res(diff: float, lo: float, diff5: float, r5: float, r3: float) -> dict:
    return {"pairs": {" - ".join(ens.PRIMARY): {"diff": diff, "lo": lo},
                      "specialist:ens5 - specialist:seeds5": {"diff": diff5}},
            "systems": {"specialist:ens5": {"notlog_recall": [r5]}, "specialist:seeds3": {"notlog_recall": [r3]}}}


@pytest.mark.parametrize(("args", "met"), [
    ((0.03, 0.005, 0.01, 0.95, 0.97), True),
    ((0.03, -0.005, 0.01, 0.95, 0.97), False),     # (a) CI includes 0
    ((0.03, 0.005, -0.01, 0.95, 0.97), False),     # (b) below the 5-seed mean
    ((0.03, 0.005, 0.01, 0.90, 0.97), False),      # (c) recall guard
    ((0.03, 0.005, 0.01, 0.92, 0.97), True),       # exactly at the guard
])
def test_criterion(args: tuple, met: bool) -> None:
    assert ens.criterion(_res(*args))["met"] is met


def test_run_dev_and_its_table_on_synthetic_runs(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    rng = np.random.default_rng(1)
    rows = ens.read_preds(runs / "model" / ens.SEEDS5[0], "dev")
    golds = np.array([r["gold"] for r in rows])
    for run in ens.SEEDS5:                       # full-precision cache whose argmax equals the recorded answers
        p = ens.prob_matrix(ens.read_preds(runs / "model" / run, "dev"))
        out = runs / "analysis" / "calibration" / run
        out.mkdir(parents=True)
        np.savez(out / "real_dev.npz", item_id=np.array([r["item_id"] for r in rows]), gold=golds,
                 z=np.log(np.maximum(p, 1e-6)) + rng.normal(0, 1e-9, p.shape), mismatch_vs_recorded=0)
    temps = tmp_path / "calibration.json"
    temps.write_text(json.dumps({"runs": {r: {"T": 2.0} for r in ens.SEEDS5}}))
    res = ens.run_dev(runs, temps, b=200)
    assert res["calibration"]["n"] == len(rows)
    assert res["recorded_vs_full_mismatch"] <= res["systems"]["specialist:ens5"]["near_ties"]
    md = ens.render_dev(json.loads(json.dumps(res)))
    assert "ensemble of seeds 0-4" in md and "test slice is not read" in md


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd, check=True,
                   capture_output=True)


def test_test_command_needs_a_committed_preregistration_and_runs_once(tmp_path: Path) -> None:
    runs = _runs(tmp_path / "runs")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    prereg = repo / "preregistration_ensemble.md"
    prereg.write_text("plan\n")
    out = tmp_path / "out" / "test"
    with pytest.raises(SystemExit, match="commit the preregistration"):
        ens.run_test(runs, prereg, out, [])                  # untracked
    _git(repo, "add", prereg.name)
    _git(repo, "commit", "-q", "-m", "prereg")
    prereg.write_text("plan, edited\n")
    with pytest.raises(SystemExit, match="commit the preregistration"):
        ens.run_test(runs, prereg, out, [])                  # local changes
    prereg.write_text("plan\n")
    argv = ["test", "--runs", str(runs), "--prereg", str(prereg), "--out", str(out),
            "--table", str(tmp_path / "t.md"), "--stats", str(tmp_path / "s.json")]
    assert ens.main(argv) == 0
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["log"]["prereg_commit"] and len(res["log"]["inputs"]) == 5
    assert set(res["criterion"]) == {"a_primary_ci_above_0", "b_above_5seed_mean", "c_notlog_guard", "met"}
    assert (tmp_path / "s.json").read_text() == out.with_suffix(".json").read_text()
    assert (tmp_path / "t.md").read_text() == ens.render_test(res)
    with pytest.raises(SystemExit, match="runs once"):
        ens.main(argv)


def test_recorded_dev_table_matches_its_stats() -> None:
    """docs/tables/ensemble_dev.md is the rendering of docs/stats/ensemble_dev.json (no dataset needed)."""
    stats = ROOT / "docs" / "stats" / "ensemble_dev.json"
    table = ROOT / "docs" / "tables" / "ensemble_dev.md"
    assert table.read_text() == ens.render_dev(json.loads(stats.read_text()))


def test_recorded_test_table_matches_its_stats() -> None:
    """docs/tables/ensemble_test.md is the rendering of docs/stats/ensemble_test.json (the single test evaluation)."""
    stats = json.loads((ROOT / "docs" / "stats" / "ensemble_test.json").read_text())
    assert (ROOT / "docs" / "tables" / "ensemble_test.md").read_text() == ens.render_test(stats)
    assert stats["criterion"] == ens.criterion(stats)
