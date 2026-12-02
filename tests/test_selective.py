"""Selective prediction (camlog.selective) on tiny synthetic probability arrays: no dataset, no model."""
import json

import numpy as np
import pytest

from camlog import selective as sel

CLASSES = ["a", "b", "c", "not_log"]


def _preds(rng: np.random.Generator, n: int, S: int = 3, sharp: float = 1.0) -> sel.Preds:
    """Random seed probabilities over CLASSES with gold drawn from the seed-mean (a calibrated toy model)."""
    probs = rng.dirichlet(np.full(len(CLASSES), sharp), size=(S, n))
    gold = np.array([rng.choice(len(CLASSES), p=p) for p in probs.mean(0)])
    accept = np.eye(len(CLASSES), dtype=bool)[gold]
    return sel.Preds([f"c{i}" for i in range(n)], CLASSES, probs, accept, gold)


# ---------------------------------------------------------------- scores
def test_confidence_scores_on_hand_made_ensemble():
    agree = np.array([[[0.7, 0.2, 0.1, 0.0]]] * 3)                      # 3 identical seeds, 1 clip
    s = sel.confidence_scores(agree)
    assert s["msp"][0] == pytest.approx(0.7)
    assert s["margin"][0] == pytest.approx(0.5)
    assert s["neg_vote_entropy"][0] == pytest.approx(0.0)
    assert s["neg_mutual_info"][0] == pytest.approx(0.0, abs=1e-9)
    split = np.array([[[1.0, 0, 0, 0]], [[0, 1.0, 0, 0]], [[0, 0, 1.0, 0]]])  # every seed votes differently
    d = sel.confidence_scores(split)
    assert d["neg_vote_entropy"][0] == pytest.approx(-np.log(3))
    assert d["neg_mutual_info"][0] == pytest.approx(-np.log(3), abs=1e-6)  # all entropy is disagreement
    assert d["msp"][0] < s["msp"][0]


def test_remove_class_renormalises_or_keeps_mass():
    p = np.array([[[0.5, 0.3, 0.2, 0.0], [0.1, 0.1, 0.4, 0.4]]])
    r = sel.remove_class(p, np.array([0, 2]))
    assert r[0, 0, 0] == 0 and r[0, 1, 2] == 0
    np.testing.assert_allclose(r.sum(-1), 1.0)
    np.testing.assert_allclose(r[0, 0], [0, 0.6, 0.4, 0])
    raw = sel.remove_class(p, np.array([0, 2]), renorm=False)
    np.testing.assert_allclose(raw[0, 0], [0, 0.3, 0.2, 0])
    assert sel.probe_scores(p, np.array([0, 2]), "raw")["msp"][0] == pytest.approx(0.3)
    assert sel.probe_scores(p, np.array([0, 2]), "renorm")["msp"][0] == pytest.approx(0.6)


def test_remove_class_with_all_mass_on_the_removed_class_gives_zeros_not_nan():
    p = np.array([[[1.0, 0.0, 0.0], [0.2, 0.5, 0.3]]])             # seed stored 1.0000 for the removed class
    r = sel.remove_class(p, np.array([0, 1]))
    assert not np.isnan(r).any()
    np.testing.assert_allclose(r[0, 0], [0, 0, 0])
    np.testing.assert_allclose(r[0, 1], [0.4, 0, 0.6])
    assert sel.probe_scores(p, np.array([0, 1]), "renorm")["msp"][0] == 0.0     # abstains under any threshold


# ---------------------------------------------------------------- risk-coverage
def test_aurc_by_hand_and_perfect_scorer_equals_oracle():
    correct = np.array([1, 1, 0, 0])
    conf = np.array([4.0, 3.0, 2.0, 1.0])
    cov, acc = sel.risk_coverage(conf, correct)
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(1 - acc, [0, 0, 1 / 3, 1 / 2])
    assert sel.aurc(conf, correct) == pytest.approx((1 / 3 + 1 / 2) / 4)
    assert sel.aurc(conf, correct) == pytest.approx(sel.oracle_aurc(correct))
    assert sel.aurc(-conf, correct) > sel.aurc(np.zeros(4), correct) > sel.aurc(conf, correct)


def test_constant_scorer_is_flat_and_random_scorer_matches_error_rate():
    rng = np.random.default_rng(0)
    correct = rng.random(4000) < 0.3
    cov, acc = sel.risk_coverage(np.ones(4000), correct)          # all tied: expected tie-breaking
    np.testing.assert_allclose(acc, correct.mean())
    assert sel.aurc(np.ones(4000), correct) == pytest.approx(1 - correct.mean())
    assert sel.aurc(rng.random(4000), correct) == pytest.approx(1 - correct.mean(), abs=0.03)


# ---------------------------------------------------------------- reject option
def test_calibrate_threshold_reaches_target_coverage():
    conf = np.arange(1, 11) / 10
    t = sel.calibrate_threshold(conf, 0.8)
    assert t == pytest.approx(0.3) and (conf >= t).mean() == pytest.approx(0.8)
    assert (conf >= sel.calibrate_threshold(conf, 0.9)).mean() == pytest.approx(0.9)
    assert sel.calibrate_threshold(np.full(10, 0.5), 0.8) == 0.5  # ties: answer everything rather than fewer
    rng = np.random.default_rng(1)
    for n in (7, 33, 84):
        c = rng.random(n)
        for target in (0.8, 0.9):
            t = sel.calibrate_threshold(c, target)
            assert (c >= t).mean() >= target
            assert (c > t).mean() < target                        # and t is the largest such threshold


def test_auroc_extremes():
    assert sel.auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert sel.auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert sel.auroc(np.ones(5), np.ones(7)) == 0.5


# ---------------------------------------------------------------- conformal
def test_conformal_quantile_and_aps_scores():
    s = np.arange(1, 10) / 10                                    # n = 9
    assert sel.conformal_quantile(s, 0.1) == pytest.approx(0.9)   # ceil(10 * 0.9) = 9th smallest
    assert sel.conformal_quantile(s, 0.2) == pytest.approx(0.8)
    assert sel.conformal_quantile(s[:5], 0.1) == np.inf          # too few points for the guarantee
    np.testing.assert_allclose(sel.nonconformity(np.array([[0.2, 0.5, 0.3]]), "aps"), [[1.0, 0.5, 0.8]])
    np.testing.assert_allclose(sel.nonconformity(np.array([[0.2, 0.5, 0.3]]), "lac"), [[0.8, 0.5, 0.7]])


@pytest.mark.parametrize("method", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_conformal_coverage_on_synthetic_data(method, alpha):
    rng = np.random.default_rng(2)
    covs, sizes = [], []
    for _ in range(20):
        cal, test = _preds(rng, 200, S=1), _preds(rng, 500, S=1)
        sets, _ = sel.conformal_sets(cal.probs[0], cal.gold, test.probs[0], alpha, method)
        covs.append(sets[np.arange(500), test.gold].mean())
        sizes.append(sets.sum(1).mean())
    assert 1 - alpha - 0.01 <= np.mean(covs) <= 1 - alpha + 0.03       # valid, and not trivially all classes
    assert np.mean(sizes) < len(CLASSES)


def test_beta_interval_brackets_nominal_coverage():
    lo, hi = sel.beta_coverage_interval(65, 0.1)
    assert lo < 0.9 < hi and hi - lo > 0.05                      # 65 calibration clips: wide spread


# ---------------------------------------------------------------- end to end
def test_analyse_calibrates_on_dev_only():
    rng = np.random.default_rng(4)
    dev, test = _preds(rng, 40), _preds(rng, 60)
    other = _preds(np.random.default_rng(5), 60)
    r1, r2 = sel.analyse(dev, test, B=20), sel.analyse(dev, other, B=20)
    for s in sel.SCORES:
        for t in ("0.8", "0.9"):
            assert r1["selective"][s][t]["threshold"] == r2["selective"][s][t]["threshold"]
            assert r1["selective"][s][t]["dev_coverage"][0] >= float(t)
    for m in ("lac", "aps"):
        for a in ("0.1", "0.2"):
            assert r1["conformal"][m][a]["qhat"] == r2["conformal"][m][a]["qhat"]
    rc = r1["risk_coverage"]["msp"]
    assert rc["aurc_oracle"][0] <= rc["aurc"][0]
    lo, mid, hi = rc["aurc"][1], rc["aurc"][0], rc["aurc"][2]
    assert lo <= mid <= hi


def _write_run(d, preds: sel.Preds, seed: int, split: str) -> None:
    d.mkdir(exist_ok=True)
    rows = [dict(clip_id=c, gold=CLASSES[g], accept=[CLASSES[g]], pred=CLASSES[int(p.argmax())],
                 top2=[CLASSES[i] for i in np.argsort(-p)[:2]],
                 probs=dict(zip(CLASSES, p.round(4).tolist(), strict=True)))
            for c, g, p in zip(preds.clips, preds.gold, preds.probs[seed], strict=True)]
    (d / f"preds_real_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cli_writes_report(tmp_path):
    rng = np.random.default_rng(6)
    dev, test = _preds(rng, 30), _preds(rng, 50)
    runs = [tmp_path / f"seed{i}" for i in range(3)]
    for i, d in enumerate(runs):
        _write_run(d, dev, i, "dev")
        _write_run(d, test, i, "test")
    out = tmp_path / "out" / "sel"
    sel.main(["--specialist", *map(str, runs), "--boot", "20", "--out", str(out),
              "--stats-dir", str(tmp_path / "stats")])
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["n_test_log"] + res["n_test_notlog"] == 50 and res["runs"] == ["seed0", "seed1", "seed2"]
    assert "Risk-coverage" in out.with_suffix(".md").read_text()
    assert (tmp_path / "stats" / "sel.md").exists()
    with pytest.raises(SystemExit):
        sel.main(["--specialist", str(runs[0]), "--cal-split", "test", "--out", str(out)])
