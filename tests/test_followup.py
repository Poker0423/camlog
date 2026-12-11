"""camlog.followup on tiny synthetic records: generalisation per subset, effort pairing, cost ratios, traces."""
import json

import numpy as np
import pytest

from camlog import analysis, followup

CURVES = ["sony_slog3", "arri_logc3", "dji_dlog", "canon_clog3"]


def record(clip: str, gold: str, pred: str, arm: str = "full", rot: int = 0, effort: str = "medium",
           task: str = "curve", cost: float = 0.1, tools: int = 3, latency: float = 20.0, out_tokens: int = 1000,
           attempts: int = 1) -> dict:
    """The fields of a camlog.agent_cli record that the analysis reads."""
    return dict(model="claude-opus-5-5", tier=f"cc_{arm}", task=task, clip_id=clip, rotation=rot, n_rotations=2,
                gold={"primary": gold}, accept_ids=[gold], choice_id=pred, top2_ids=[pred], error=None,
                effort=effort, frames_mode="single", latency_s=latency, attempts=attempts,
                tool_calls=["view_frame"] * tools, usage={"input_tokens": 10, "output_tokens": out_tokens},
                cost_usd_equiv=cost, transport="claude-code-cli", parse_status="json")


def test_majority_names_a_unique_top_curve_and_reports_ties():
    assert followup.majority(["a"] * 3 + ["b"] + ["not_log"] * 9) == dict(curve="a", acc=0.75, n_tied=1)
    m = followup.majority(["a", "b", "c", "not_log"])
    assert m["curve"] is None and m["acc"] == pytest.approx(1 / 3) and m["n_tied"] == 3


def test_cluster_ci_resamples_groups():
    x = np.array([1.0, 1.0, 0.0, 0.0, 1.0, np.nan])
    groups = ["s1", "s1", "s2", "s2", "s3", "s3"]
    m, lo, hi = followup.cluster_ci(x, groups, 2000, np.random.default_rng(0))
    assert m == pytest.approx(0.6) and 0.0 <= lo < m < hi <= 1.0
    same = followup.cluster_ci(np.array([1.0, 0.0, 1.0, 0.0]), ["a", "a", "b", "b"], 500, np.random.default_rng(0))
    assert same == [0.5, 0.5, 0.5]                         # every group has mean 0.5: no between-group spread


def test_paired_ratio_uses_shared_calls_and_resamples_clips():
    b = {("curve", f"c{i}", r): 1.0 + i for i in range(10) for r in (0, 1)}
    a = {k: 2 * v for k, v in b.items()}
    a[("curve", "extra", 0)] = 100.0                       # only in a: ignored
    r = followup.paired_ratio(a, b, 1000, np.random.default_rng(0))
    assert r["ratio"] == pytest.approx(2) and r["lo"] == pytest.approx(2) and r["hi"] == pytest.approx(2)
    assert r["n_calls"] == 20
    assert followup.paired_ratio({}, b, 10, np.random.default_rng(0)) is None


def _items(tmp_path):
    rows = []
    for i in range(12):                    # a chart-like subset: Log only, one dominant curve
        g = "arri_logc3" if i < 6 else ("sony_slog3", "dji_dlog", "canon_clog3")[i % 3]
        rows.append(dict(task="curve", clip_id=f"RC{i}", gold={"primary": g}, meta={"subset": "real_chart"}))
    for i in range(16):                    # a reencode-like subset: 4 scenes x 4 curves, plus 2 not-Log
        rows.append(dict(task="curve", clip_id=f"RE{i}", gold={"primary": CURVES[i % 4]},
                         meta={"subset": "reencode", "variant": f"from_{i // 4}", "scene_source": f"S{i // 4}"}))
    rows += [dict(task="curve", clip_id=f"RN{i}", gold={"primary": "not_log"},
                  meta={"subset": "reencode", "variant": "rec709", "scene_source": f"S{i}"}) for i in range(2)]
    p = tmp_path / "ann.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return followup.load_items([p])


def test_generalisation_scores_each_subset_on_its_own_clips(tmp_path):
    items = _items(tmp_path)
    recs, spec, formula = [], [], []
    for c, it in items.items():
        g = it["gold"]
        for rot in (0, 1):
            recs.append(record(c, g, g, arm="expert", rot=rot))                 # always right
            recs.append(record(c, g, "sony_slog3" if g != "sony_slog3" else "dji_dlog", arm="full", rot=rot))
        spec.append(dict(clip=c, gold=g, accept=[g], pred=g if c.endswith(("0", "2")) else "not_log",
                         top2=[], err=False, rot=0, probs=[]))
        formula.append(dict(clip=c, gold=g, accept=[g], pred="canon_clog3", top2=[], err=False, rot=0))
    res = followup.generalisation(recs, formula, {"specialist:seeds": spec}, items, B=300, seed=0)
    chart, reenc = res["subsets"]["real_chart"], res["subsets"]["reencode"]
    assert chart["n_log"] == 12 and chart["n_notlog"] == 0 and reenc["n_log"] == 16 and reenc["n_notlog"] == 2
    assert list(chart["systems"]["opus:expert"]["log_acc"]) == [1.0, 1.0, 1.0]
    assert chart["systems"]["opus:expert"]["notlog_recall"] is None             # no not-Log clip in the subset
    assert chart["majority"] == dict(curve="arri_logc3", acc=0.5, n_tied=1) and chart["n_log_off_majority"] == 6
    assert chart["systems"]["opus:full"]["acc_off_majority"] == 0.0
    assert reenc["majority"]["curve"] is None and reenc["n_scenes"] == 4
    assert "acc_off_majority" not in reenc["systems"]["opus:full"]
    assert reenc["systems"]["opus:expert"]["log_acc_scene_ci"] == [1.0, 1.0, 1.0]
    assert reenc["systems"]["opus:expert"]["by_variant"]["rec709"] == dict(n=2, metric="notlog_recall", value=1.0)
    d = reenc["pairs"]["opus:expert - opus:full"]
    assert d["diff"] > 0 and "scene_ci" in d and "p_holm" in d
    assert res["efforts"] == ["medium"] and res["frames_modes"] == ["single"]
    tu = chart["tool_use"]["opus:full"]
    assert tu["n_calls"] == 24 and tu["mean_tool_calls"] == 3 and tu["tools"]["view_frame"] == dict(mean=3, share=1)
    md = followup.render_generalisation(res)
    assert "## real_chart: 12 Log, 0 not-Log clips" in md and "scene-cluster CI (4 scenes)" in md
    assert "(any of 4 tied curves)" in md


def _effort_runs(drop_high: int = 0) -> dict[str, list[dict]]:
    rng = np.random.default_rng(1)
    clips = [(f"R{i}", CURVES[i % 4] if i < 16 else "not_log") for i in range(20)]
    runs = {}
    for eff, p_right, cost in (("medium", 0.3, 0.1), ("high", 0.5, 0.2)):
        recs = []
        for arm in ("view", "full"):
            for c, g in clips:
                for rot in (0, 1):
                    pred = g if rng.random() < p_right else "sony_slog3"
                    recs.append(record(c, g, pred, arm=arm, rot=rot, effort=eff, cost=cost))
                    if g != "not_log":
                        recs.append(record(c, g, "sony_slog3", arm=arm, rot=rot, effort=eff, task="curve_absent",
                                           cost=cost))
        runs[eff] = recs
    if drop_high:                                   # a partial high run: the first clips' curve calls are missing
        gone = {f"R{i}" for i in range(drop_high)}
        runs["high"] = [r for r in runs["high"] if not (r["clip_id"] in gone and r["task"] == "curve")]
    return runs


def test_effort_pairs_each_arm_against_the_reference_on_shared_questions():
    res = followup.effort(_effort_runs(), B=300, seed=0)
    assert list(res["systems"]) == ["medium:view", "high:view", "medium:full", "high:full"]
    assert set(res["pairs"]) == {"high:view - medium:view", "high:full - medium:full"}
    d = res["pairs"]["high:view - medium:view"]
    assert d["n_questions"] == 32 and "p_holm" in d and d["n"] == 16
    r = res["ratios"]["high:full"]
    assert r["cost_usd_equiv"]["ratio"] == pytest.approx(2) and r["tool_calls"]["ratio"] == pytest.approx(1)
    assert res["usage"]["high:full"]["n_records"] == 72 and res["total_cost_usd"]["medium:view"] == pytest.approx(7.2)
    md = followup.render_effort(res)
    assert "## Paired against medium effort" in md and "high:full / medium:full" in md

    partial = followup.effort(_effort_runs(drop_high=4), B=300, seed=0)
    assert partial["pairs"]["high:view - medium:view"]["n_questions"] == 24     # 12 shared Log clips x 2 orders
    assert partial["pairs"]["high:view - medium:view"]["n"] == 12


def test_effort_refuses_a_run_holding_another_effort():
    runs = _effort_runs()
    runs["high"][0]["effort"] = "medium"
    with pytest.raises(SystemExit, match="labelled high"):
        followup.effort(runs, B=10)


def test_parse_runs_orders_by_effort_and_rejects_unknown_levels():
    assert list(followup.parse_runs(["high=b.jsonl", "low=a.jsonl"])) == ["low", "high"]
    with pytest.raises(SystemExit):
        followup.parse_runs(["turbo=x.jsonl"])


def _trace(path, version="2.1.0", api_ms=12000, thinking=300, final=True):
    lines = [dict(type="system", subtype="init", claude_code_version=version), dict(type="assistant")]
    if final:
        lines.append(dict(type="result", duration_ms=api_ms + 1000, duration_api_ms=api_ms, num_turns=4,
                          total_cost_usd=0.1, is_error=False,
                          modelUsage={"claude-opus-5-5": dict(thinkingTokens=thinking, outputTokens=900)}))
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def test_traces_summarise_model_time_and_thinking_tokens(tmp_path):
    for eff, api, th in (("medium", 10000, 200), ("high", 15000, 600)):
        d = tmp_path / eff
        d.mkdir()
        for i in range(6):
            _trace(d / f"claude-opus-5-5__view__R{i}__curve__r0.jsonl", api_ms=api, thinking=th)
        _trace(d / "claude-opus-5-5__view__R9__curve__r1.jsonl", final=False)      # unfinished: skipped
    res = followup.traces({"medium": tmp_path / "medium", "high": tmp_path / "high"}, B=200, seed=0)
    assert res["versions"] == {"medium": {"2.1.0": 6}, "high": {"2.1.0": 6}}
    assert res["systems"]["high:view"]["n"] == 6 and res["systems"]["high:view"]["api_s"]["median"] == 15
    r = res["ratios"]["high:view"]
    assert r["api_s"]["ratio"] == pytest.approx(1.5) and r["thinking"]["ratio"] == pytest.approx(3)
    assert "model time" in followup.render_traces(res)


def test_figures_render_both_studies(tmp_path):
    pytest.importorskip("matplotlib")
    items = _items(tmp_path)
    recs = [record(c, it["gold"], it["gold"], arm=a) for c, it in items.items() for a in ("view", "expert")]
    gen = followup.generalisation(recs, [], {}, items, B=100, seed=0)
    eff = followup.effort(_effort_runs(), B=100, seed=0)
    out = tmp_path / "figs"
    written = followup.figures(json.loads(json.dumps(gen)), json.loads(json.dumps(eff)), out)
    assert [p.name for p in written] == ["generalisation.png", "effort_test.png"]
    assert {p.name for p in out.iterdir()} == {f"{n}.{e}" for n in ("generalisation", "effort_test")
                                               for e in ("png", "svg")}


def test_analyse_handles_a_subset_without_not_log_clips():
    calls = [dict(clip=f"c{i}", gold="sony_slog3", accept=["sony_slog3"], pred="sony_slog3", top2=[], err=False,
                  rot=0) for i in range(5)]
    res = analysis.analyse({"opus:view": calls}, {}, 100, 0, [])
    assert res["n_notlog"] == 0 and res["systems"]["opus:view"]["notlog_recall"] is None
    assert "| - |" in analysis.render(res, "t")
