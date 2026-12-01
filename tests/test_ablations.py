"""Specialist ablations on tiny synthetic fixtures: temperature scaling / ECE (camlog.calibration), the seed-spread
table (scripts/seed_spread.py) and the data-scaling table (scripts/data_scaling.py). No data, no GPU."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from camlog import calibration as cal
from camlog.synth.render import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- calibration
def sample(n: int, t_true: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits that are over-confident by t_true: labels drawn from softmax(z / t_true)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3, (n, len(CLASSES)))
    p = cal.softmax(z, t_true)
    y = np.array([rng.choice(len(CLASSES), p=pi) for pi in p])
    return z, y


def test_fit_temperature_recovers_the_true_temperature_and_minimises_nll():
    z, y = sample(4000, 2.5)
    t = cal.fit_temperature(z, y)
    assert t == pytest.approx(2.5, rel=0.08)
    assert cal.nll(z, y, t) <= min(cal.nll(z, y, t * 0.9), cal.nll(z, y, t * 1.1))
    # the answers never change, only the confidence
    assert np.array_equal(cal.softmax(z, t).argmax(1), z.argmax(1))


def test_fit_temperature_returns_a_bound_when_the_optimum_is_outside():
    z = np.array([[5.0, 0.0], [5.0, 0.0]])
    assert cal.fit_temperature(z, np.array([0, 0]), 0.5, 4.0) == pytest.approx(0.5, rel=1e-3)  # always right


def test_ece_and_reliability_on_a_hand_computed_case():
    conf = np.array([0.95, 0.95, 0.15, 0.15])
    correct = np.array([1.0, 0.0, 0.0, 0.0])
    bins = cal.reliability(conf, correct)
    assert [(b["lo"], b["n"], b["acc"]) for b in bins] == [(0.1, 2, 0.0), (0.9, 2, 0.5)]
    assert cal.ece(conf, correct) == pytest.approx(0.5 * 0.15 + 0.5 * 0.45)
    assert cal.ece(np.array([1.0]), np.array([1.0])) == 0.0                     # conf 1 falls in the last bin
    lo_hi = cal.ece_ci(conf, correct, b=200)
    assert lo_hi[1] <= lo_hi[2]


def test_temperature_scaling_lowers_ece_of_overconfident_logits():
    z, y = sample(3000, 3.0, seed=1)
    p0, p1 = cal.softmax(z), cal.softmax(z, cal.fit_temperature(z, y))
    e = [cal.ece(p.max(1), (p.argmax(1) == y).astype(float)) for p in (p0, p1)]
    assert e[1] < e[0] / 2


def test_loo_probs_fit_on_the_other_clips():
    z, y = sample(30, 2.0, seed=2)
    p, ts = cal.loo_probs(z, y)
    assert p.shape == z.shape and len(ts) == 30
    assert np.allclose(p.sum(1), 1)
    i = 3
    assert ts[i] == pytest.approx(cal.fit_temperature(np.delete(z, i, 0), np.delete(y, i)))


@pytest.mark.parametrize("spec", [("real_test", "splits/x.jsonl"), ("held", "splits/real_test.jsonl")])
def test_logits_refuses_the_test_slice(spec):
    with pytest.raises(SystemExit, match="test slice"):
        cal.check_not_test(*spec)


def write_cache(cache: Path, runs: list[str], sets: dict[str, int]) -> None:
    for k, run in enumerate(runs):
        (cache / run).mkdir(parents=True)
        for j, (name, n) in enumerate(sets.items()):
            z, y = sample(n, 2.0, seed=10 * k + j)
            gold = [CLASSES[i] for i in y]
            gold[0] = "dji_dlogm"                                                 # no class: dropped
            np.savez(cache / run / f"{name}.npz", item_id=np.array([f"c{i}" for i in range(n)]),
                     gold=np.array(gold), z=z, mismatch_vs_recorded=0)


def test_analyse_render_and_figure_from_a_cache(tmp_path):
    runs = ["camera_both", "camera_both_s1"]
    write_cache(tmp_path, runs, {"real_dev": 40, "synth_scene": 60})
    res = cal.analyse(tmp_path, runs)
    assert set(res["runs"]) == set(runs) and res["fit_set"] == "real_dev"
    dev = res["runs"]["camera_both"]["sets"]["real_dev"]
    assert dev["n"] == 39 and dev["dropped_no_class"] == 1 and "after_loo" in dev
    assert res["runs"]["camera_both"]["T"] > 1
    assert res["summary"]["synth_scene"]["after"]["mean"] < res["summary"]["synth_scene"]["before"]["mean"]
    text = cal.render(res)
    assert "real_dev (LOO)" in text and "D-Log M" in text and "equal the recorded" in text
    pytest.importorskip("matplotlib")
    cal.figure(res, tmp_path / "figs")
    assert {p.name for p in (tmp_path / "figs").iterdir()} == {"calibration.png", "calibration.svg"}


def test_analyse_refuses_a_cached_test_set_and_needs_dev(tmp_path):
    write_cache(tmp_path / "a", ["camera_both"], {"real_dev": 20, "real_test": 20})
    with pytest.raises(SystemExit, match="test-slice"):
        cal.analyse(tmp_path / "a", ["camera_both"])
    write_cache(tmp_path / "b", ["camera_both"], {"synth_scene": 20})
    with pytest.raises(SystemExit, match="real_dev"):
        cal.analyse(tmp_path / "b", ["camera_both"])


# ---------------------------------------------------------------- seed spread / data scaling fixtures
def summary(k: int, n: int, k_neg: int | None = None, n_neg: int = 0) -> dict:
    """A camlog.train.summarise block with rates rounded to 4 decimals, as metrics.json stores them."""
    out = {"n_log": n, "n_not_log": n_neg, "acc": round(k / n, 4), "top2": round(min(n, k + 3) / n, 4),
           "macro_acc": round(k / n, 4), "per_class": {"sony_slog3": f"{k}/{n}"}}
    if n_neg:
        out["not_log_detected"] = round(k_neg / n_neg, 4)
    return out


def metrics(k: int, synth: float = 0.45, test: bool = True, crop_subset: dict | None = None) -> dict:
    m = {"args": {"steps": 20000}, "synth_val": {a: {"acc": synth} for a in ("camera", "exposure", "formula")},
         "real_dev": summary(k, 65, 18, 19), "synth_scene": summary(k + 100, 550, 48, 50),
         "reencode": summary(k + 3, 66, 11, 12), "real_chart": summary(k % 30, 30)}
    if test:
        m["real_test"] = summary(42 + k - 13, 265, 55, 58)
    if crop_subset:
        m["crop_subset"] = crop_subset
    return m


def write_runs(root: Path, ks: list[int]) -> None:
    for run, k in zip(_script("seed_spread").RUNS, ks, strict=True):
        (root / "model" / run).mkdir(parents=True)
        (root / "model" / run / "metrics.json").write_text(json.dumps(metrics(k, 0.4 + k / 1000)))


def test_seed_spread_exact_fractions_mean_sd_and_check(tmp_path):
    ss = _script("seed_spread")
    assert ss.exact({"n_log": 265, "acc": 0.1585}, "acc") == 42 / 265              # prints 0.158, not 0.159
    assert ss.exact({"per_class": {"a": "1/2", "b": "0/4"}}, "macro_acc") == 0.25
    write_runs(tmp_path, [13, 12, 13, 14, 15])
    res = ss.analyse(ss.load(tmp_path))
    acc = res["sets"]["real_test"]["acc"]
    want = np.array([42, 41, 42, 43, 44]) / 265
    assert acc["values"] == pytest.approx(list(want)) and acc["sd"] == pytest.approx(want.std(ddof=1))
    assert acc["min"] == pytest.approx(41 / 265) and acc["max"] == pytest.approx(44 / 265)
    assert res["sets"]["real_test"]["acc_headline_seeds"] == pytest.approx(want[:3].mean())
    assert "not_log_detected" not in res["sets"]["real_chart"]
    text = ss.render(res)
    assert "| real_test | 265 / 58 | Log acc | 0.160 |" in text and "seeds 0-2" in text
    table, stats = tmp_path / "t.md", tmp_path / "s.json"
    args = ["--runs", str(tmp_path), "--table", str(table), "--stats", str(stats)]
    assert ss.main(args + ["--check"]) == 1
    assert ss.main(args) == 0 and ss.main(args + ["--check"]) == 0
    table.write_text(table.read_text() + "drift")
    assert ss.main(args + ["--check"]) == 1


def test_data_scaling_rows_band_and_test_guard(tmp_path):
    ds = _script("data_scaling")
    write_runs(tmp_path, [13, 12, 13, 14, 15])
    for run, frac, k in (("scale_25", 0.25, 9), ("scale_50", 0.5, 11)):
        sub = {"n_crops": int(100 * frac), "n_panoramas": int(8 * frac), "of_crops": 100, "of_panoramas": 8}
        (tmp_path / "model" / run).mkdir(parents=True)
        (tmp_path / "model" / run / "metrics.json").write_text(json.dumps(metrics(k, test=False, crop_subset=sub)))
    res = ds.analyse(*ds.load(tmp_path))
    assert [r["fraction"] for r in res["rows"]] == [0.25, 0.5, 1.0]
    assert [r["n_panoramas"] for r in res["rows"]] == [2, 4, 8]
    assert res["rows"][0]["real_dev"]["acc"][0] == pytest.approx(9 / 65)
    lo, hi = res["rows"][0]["real_dev"]["acc"][1:]
    assert lo < 9 / 65 < hi
    assert res["band_100"]["real_dev"]["max"] == pytest.approx(15 / 65)
    assert "| 25% (2) | 25 |" in ds.render(res)
    table, stats = tmp_path / "t.md", tmp_path / "s.json"
    args = ["--runs", str(tmp_path), "--table", str(table), "--stats", str(stats), "--figures", str(tmp_path / "f")]
    pytest.importorskip("matplotlib")
    assert ds.main(args) == 0 and ds.main(args + ["--check"]) == 0
    assert {p.name for p in (tmp_path / "f").iterdir()} == {"data_scaling.png", "data_scaling.svg"}

    m = json.loads((tmp_path / "model" / "scale_25" / "metrics.json").read_text())
    m["real_test"] = summary(40, 265)
    (tmp_path / "model" / "scale_25" / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="test slice"):
        ds.analyse(*ds.load(tmp_path))
