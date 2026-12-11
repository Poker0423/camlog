"""scripts/permutation_check.py: sign-flip p-values on the test report's clip scores, on a tiny synthetic runs/."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from camlog import analysis

ROOT = Path(__file__).resolve().parents[1]
CURVES = ("sony_slog3", "arri_logc3", "dji_dlog")


def _script():
    spec = importlib.util.spec_from_file_location("permutation_check", ROOT / "scripts" / "permutation_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["permutation_check"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_runs(root: Path, n: int = 40) -> Path:
    """Opus (3 arms x 2 orders), the formula baseline and 3 specialist seeds on n Log clips + 2 not-Log clips."""
    rng = np.random.default_rng(0)
    clips = [(f"C{i:03d}", CURVES[i % 3]) for i in range(n)] + [("N000", "not_log"), ("N001", "not_log")]

    def guess(gold: str, p: float) -> str:
        return gold if rng.random() < p else "apple_log"

    agent = [dict(model="claude-opus-5-5", tier=f"cc_{arm}", clip_id=c, task="curve", gold={"primary": g},
                  accept_ids=[g], choice_id=guess(g, p), top2_ids=[], error=None, rotation=r)
             for arm, p in (("view", 0.1), ("full", 0.3), ("expert", 0.6)) for c, g in clips for r in (0, 1)]
    _write(root / "test" / "test__opus_med.jsonl", agent)
    _write(root / "test" / "test__formula.jsonl",
           [dict(clip_id=c, task="curve", gold={"primary": g}, accept_ids=[g], choice_id=guess(g, 0.1))
            for c, g in clips])
    for s in ("camera_both", "camera_both_s1", "camera_both_s2"):
        _write(root / "model" / s / "preds_real_test.jsonl",
               [dict(clip_id=c, gold=g, accept=[g], pred=guess(g, 0.3), top2=[], probs=[]) for c, g in clips])
    return root


def reference(runs: Path, path: Path) -> Path:
    """The docs/stats/test.json the script compares against, written by camlog.analysis from the same runs."""
    curve, absent = analysis.load_agent(runs / "test" / "test__opus_med.jsonl")
    curve["formula:formula"] = analysis.load_formula(runs / "test" / "test__formula.jsonl")
    curve.update(analysis.load_specialist([runs / "model" / s for s in ("camera_both", "camera_both_s1",
                                                                         "camera_both_s2")], "test"))
    path.write_text(json.dumps(analysis.analyse(curve, absent, 500, 0, analysis.DEFAULT_PAIRS)))
    return path


def test_run_rebuilds_the_report_differences_and_adds_holm_adjusted_sign_flip_p(tmp_path):
    pc = _script()
    runs = fake_runs(tmp_path / "runs")
    ref = reference(runs, tmp_path / "test.json")
    res = pc.run(runs, 2000, 0, test_json=ref)
    pairs = json.loads(ref.read_text())["pairs"]
    assert list(res["pairs"]) == list(pairs) and len(pairs) == 9 and res["n_log"] == 40
    for key, row in res["pairs"].items():
        assert row["diff"] == pairs[key]["diff"] and row["p_boot"] == pairs[key]["p"]
        assert 0 < row["p_perm"] <= 1
    assert [r["p_perm_holm"] for r in res["pairs"].values()] == analysis.holm(
        [r["p_perm"] for r in res["pairs"].values()])
    assert res["pairs"]["opus:expert - opus:view"]["p_perm"] < 0.01      # 0.6 vs 0.1 accuracy on 40 clips
    md = pc.render(res)
    assert md.count("\n| `") == 9 and "0.0000" not in md


def test_run_refuses_inputs_that_do_not_match_the_report(tmp_path):
    pc = _script()
    runs = fake_runs(tmp_path / "runs")
    ref = reference(runs, tmp_path / "test.json")
    data = json.loads(ref.read_text())
    data["pairs"]["opus:full - opus:view"]["diff"] += 0.01
    ref.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="inputs do not match"):
        pc.run(runs, 100, 0, test_json=ref)


def test_fmt_p_never_prints_zero():
    pc = _script()
    assert pc.fmt_p(0.00001) == "< 0.0001" and pc.fmt_p(0.0317) == "0.0317"


def test_committed_permutation_table_is_consistent_with_the_test_report():
    committed = json.loads((ROOT / "docs" / "stats" / "permutation_test.json").read_text())
    pairs = json.loads((ROOT / "docs" / "stats" / "test.json").read_text())["pairs"]
    assert list(committed["pairs"]) == list(pairs)
    for key, row in committed["pairs"].items():
        assert row["diff"] == pairs[key]["diff"] and row["p_boot_holm"] == pairs[key]["p_holm"]
    rows = list(committed["pairs"].values())
    assert [r["p_perm_holm"] for r in rows] == analysis.holm([r["p_perm"] for r in rows])
    # the conclusion the report draws at the 5 % level is the same under both tests
    assert all((r["p_boot_holm"] < 0.05) == (r["p_perm_holm"] < 0.05) for r in rows)


def test_run_reads_the_sol_records_next_to_the_opus_ones(tmp_path):
    pc = _script()
    runs = fake_runs(tmp_path / "runs")
    opus = [json.loads(line) for line in (runs / "test" / "test__opus_med.jsonl").read_text().splitlines()]
    sol = [dict(r, model="gpt-6.2-sol", tier=r["tier"].replace("cc_", "cx_")) for r in opus
           if r["rotation"] == 0 and (r["tier"] != "cc_view" or r["clip_id"] < "C010")]    # view unfinished
    _write(runs / "test" / "test__sol_med.jsonl", sol)
    curve, absent = analysis.agent_calls(opus + sol)
    curve.pop("sol:view")
    curve["formula:formula"] = analysis.load_formula(runs / "test" / "test__formula.jsonl")
    curve.update(analysis.load_specialist([runs / "model" / s for s in pc.SEEDS], "test"))
    ref = analysis.analyse(curve, absent, 500, 0, analysis.DEFAULT_PAIRS)
    (tmp_path / "test.json").write_text(json.dumps(ref))
    res = pc.run(runs, 500, 0, test_json=tmp_path / "test.json")
    assert len(res["pairs"]) == 12 and "sol:expert - opus:expert" in res["pairs"]
    assert "Holm over the same 12 tests" in pc.render(res)
