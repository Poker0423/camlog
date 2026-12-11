"""camlog.analysis on synthetic per-clip calls: bootstrap, paired test, confusion and the full report."""
import json
from collections import Counter

import numpy as np
import pytest

from camlog import analysis


def call(clip: str, gold: str, pred: str | None, rot: int = 0, top2: list | None = None) -> dict:
    return dict(clip=clip, gold=gold, accept=[gold], pred=pred, top2=top2 or [], err=pred is None, rot=rot)


def test_family_groups_curves_by_vendor():
    assert analysis.family("sony_slog3") == "sony" and analysis.family("not_log") == "not_log"
    assert analysis.family(None) == "none"


def test_paired_bootstrap_detects_a_clear_difference():
    rng = np.random.default_rng(0)
    a, b = np.ones(30), np.zeros(30)
    d = analysis.paired(a, b, 2000, rng)
    assert d["diff"] == 1 and d["lo"] == d["hi"] == 1
    assert d["p"] == pytest.approx(1 / 2000) and d["a_only"] == 30 and d["b_only"] == 0 and d["n"] == 30


def test_paired_bootstrap_finds_no_difference_between_identical_systems():
    a = np.random.default_rng(1).integers(0, 2, 40).astype(float)
    d = analysis.paired(a, a.copy(), 1000, np.random.default_rng(0))
    assert d["diff"] == 0 and d["lo"] == d["hi"] == 0 and d["p"] == 1.0


def test_paired_bootstrap_covers_the_true_difference_and_skips_missing_clips():
    rng = np.random.default_rng(2)
    b = rng.integers(0, 2, 200).astype(float)
    a = np.where(rng.random(200) < 0.3, 1.0, b)                                 # a fixes ~30 % of clips
    a[:10] = np.nan
    d = analysis.paired(a, b, 4000, np.random.default_rng(0))
    assert d["n"] == 190
    assert d["lo"] < d["diff"] < d["hi"] and d["lo"] > 0 and d["p"] < 0.01
    assert d["diff"] == pytest.approx(np.nanmean(a - b))


def test_holm_adjustment_matches_the_step_down_rule():
    # sorted p: 0.01 * 4, 0.02 * 3, 0.03 * 2 (raised to the running max), 0.5 * 1; returned in input order
    assert analysis.holm([0.5, 0.01, 0.03, 0.02]) == pytest.approx([0.5, 0.04, 0.06, 0.06])
    assert analysis.holm([0.4, 0.6]) == [0.8, 0.8]                             # monotone and capped at 1
    assert analysis.holm([0.9, 0.9]) == [1.0, 1.0] and analysis.holm([]) == []
    p = np.random.default_rng(0).random(9).tolist()
    adj = analysis.holm(p)
    assert all(q >= r for q, r in zip(adj, p, strict=True))                    # never below the raw p
    assert all(q <= min(1.0, 9 * r) for q, r in zip(adj, p, strict=True))     # never above Bonferroni


def test_sign_flip_matches_the_exact_permutation_distribution():
    # five clips all +1: |mean| >= 1 only when every sign agrees, 2 of 2^5 sign patterns -> exact p = 1/16
    d = analysis.sign_flip(np.ones(5), np.zeros(5), 25000, np.random.default_rng(0))   # > one 10 000 chunk
    assert d["diff"] == 1 and d["n"] == 5 and d["n_perm"] == 25000
    assert d["p"] == pytest.approx(1 / 16, abs=0.005)


def test_sign_flip_identical_systems_give_p_one_and_missing_clips_are_skipped():
    a = np.random.default_rng(1).integers(0, 2, 40).astype(float)
    assert analysis.sign_flip(a, a.copy(), 500, np.random.default_rng(0))["p"] == 1.0
    b = a.copy()
    b[:4] = np.nan
    assert analysis.sign_flip(a, b, 10, np.random.default_rng(0))["n"] == 36


def test_sign_flip_agrees_with_the_bootstrap_on_a_clear_and_a_null_difference():
    rng = np.random.default_rng(2)
    b = rng.integers(0, 2, 200).astype(float)
    a = np.where(rng.random(200) < 0.3, 1.0, b)
    assert analysis.sign_flip(a, b, 4000, np.random.default_rng(0))["p"] < 0.01
    noise = rng.integers(0, 2, 200).astype(float)
    assert analysis.sign_flip(noise, rng.permutation(noise), 4000, np.random.default_rng(0))["p"] > 0.05


def test_boot_ci_of_a_constant_is_degenerate():
    idx = np.random.default_rng(0).integers(0, 5, (100, 5))
    assert analysis.boot_ci(np.full(5, 0.4), idx) == pytest.approx((0.4, 0.4, 0.4))


def test_clip_scores_average_over_rotations():
    calls = [call("c1", "sony_slog3", "sony_slog3", 0), call("c1", "sony_slog3", "sony_venice", 1),
             call("c2", "arri_logc3", "arri_logc4", 0, ["arri_logc4", "arri_logc3"])]
    s = analysis.clip_scores(calls, ["c1", "c2", "c3"])
    assert s["correct"][:2].tolist() == [0.5, 0.0] and np.isnan(s["correct"][2])
    assert s["top2"][1] == 1.0 and s["family"].tolist()[:2] == [1.0, 1.0]


def test_confusion_and_recall():
    calls = [call("a", "sony_slog3", "sony_slog3"), call("b", "sony_slog3", "arri_logc3"),
             call("c", "sony_slog3", "arri_logc3"), call("d", "arri_logc3", None), call("e", "not_log", "dji_dlog")]
    conf = analysis.confusion(calls)
    assert conf[("sony_slog3", "arri_logc3")] == 2 and conf[("arri_logc3", "ERR")] == 1
    assert analysis.per_curve_recall(calls) == {"sony_slog3": pytest.approx(1 / 3), "arri_logc3": 0.0,
                                                "not_log": 0.0}
    top = analysis.top_confusions(calls)
    assert top[0] == ("sony_slog3", "arri_logc3", 2, pytest.approx(2 / 3))
    assert all(g != "not_log" for g, *_ in top)                                 # negatives are not confusions


def test_pred_bias_and_rotation_consistency():
    calls = [call(f"c{i}", "sony_slog3", "arri_logc3" if i < 3 else "sony_slog3", rot=i % 2) for i in range(4)]
    b = analysis.pred_bias(calls)
    assert b["top_share"] == 0.75 and b["n_distinct"] == 2 and b["entropy_bits"] == pytest.approx(0.8113, abs=1e-4)
    assert analysis.rotation_consistency(calls) is None                         # one call per clip
    rot = [call("x", "sony_slog3", "sony_slog3", 0), call("x", "sony_slog3", "sony_slog3", 1),
           call("y", "sony_slog3", "sony_slog3", 0), call("y", "sony_slog3", "dji_dlog", 1)]
    assert analysis.rotation_consistency(rot) == 0.5


def test_expert_vs_specialist_splits_disagreements():
    expert = [call("a", "sony_slog3", "sony_slog3"), call("b", "sony_slog3", "sony_slog3"),
              call("c", "sony_slog3", "dji_dlog"), call("d", "arri_logc3", "dji_dlog")]
    spec = [call("a", "sony_slog3", "sony_slog3"), call("b", "sony_slog3", "arri_logc3"),
            call("c", "sony_slog3", "sony_slog3"), call("d", "arri_logc3", "canon_clog3")]
    v = analysis.expert_vs_specialist(expert, spec)
    assert v == dict(n=4, agree_rate=0.25, acc_when_agree=1.0, n_disagree=3, disagree_expert_right=1,
                     disagree_specialist_right=1, disagree_both_wrong=1)


def test_sort_key_orders_baselines_then_arms():
    names = ["opus:expert", "opus:view", "specialist:seeds", "formula:formula", "opus:full"]
    assert sorted(names, key=analysis.sort_key) == ["formula:formula", "specialist:seeds", "opus:view",
                                                    "opus:full", "opus:expert"]


# ---------------------------------------------------------------- end to end on synthetic run files
CURVES = ["sony_slog3", "arri_logc3", "dji_dlog", "canon_clog3"]


def synthetic_runs(tmp_path, n_clips: int = 24):
    """Agent, formula-baseline and specialist files for n Log clips + 4 not-Log clips with a known pattern."""
    rng = np.random.default_rng(0)
    clips = [(f"R{i:03d}", CURVES[i % 4]) for i in range(n_clips)] + [(f"N{i}", "not_log") for i in range(4)]

    def agent_rec(model, arm, clip, gold, pred, rot, task="curve"):
        return {"model": model, "tier": f"cc_{arm}", "clip_id": clip, "task": task, "rotation": rot,
                "gold": {"primary": gold}, "accept_ids": [gold], "choice_id": pred, "top2_ids": [pred, gold],
                "error": None}

    agent = []
    for clip, gold in clips:
        for rot in (0, 1):
            for arm, p_right in (("view", 0.3), ("full", 0.6), ("expert", 0.9)):
                pred = gold if rng.random() < p_right else ("not_log" if gold != "not_log" else "sony_slog3")
                agent.append(agent_rec("claude-opus-5-5", arm, clip, gold, pred, rot))
            if gold != "not_log":
                agent.append(agent_rec("claude-opus-5-5", "full", clip, "undetermined",
                                       "undetermined" if rot else gold, rot, task="curve_absent"))
    agent.append({**agent[0], "dry_run": True})                                    # ignored
    (tmp_path / "agent.jsonl").write_text("".join(json.dumps(r) + "\n" for r in agent))
    formula = [{"clip_id": c, "task": "curve", "gold": {"primary": g}, "accept_ids": [g],
                "choice_id": "sony_slog3", "top2_ids": None, "error": None} for c, g in clips]
    (tmp_path / "formula.jsonl").write_text("".join(json.dumps(r) + "\n" for r in formula))
    for seed in ("camera_both", "camera_both_s1"):
        d = tmp_path / seed
        d.mkdir()
        rows = [{"clip_id": c, "gold": g, "accept": [g], "pred": g if rng.random() < 0.7 else "dji_dlog",
                 "top2": [g, "dji_dlog"], "probs": {g: 0.7, "dji_dlog": 0.3}} for c, g in clips]
        (d / "preds_real_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return clips


def test_main_writes_json_and_markdown_reports(tmp_path, capsys):
    clips = synthetic_runs(tmp_path)
    out = tmp_path / "analysis" / "test"
    analysis.main(["--agent", str(tmp_path / "agent.jsonl"), "--formula", str(tmp_path / "formula.jsonl"),
                   "--specialist", str(tmp_path / "camera_both"), str(tmp_path / "camera_both_s1"),
                   "--boot", "300", "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["n_log"] == 24 and res["n_notlog"] == 4 and res["n_clips"] == len(clips)
    assert set(res["systems"]) == {"opus:view", "opus:full", "opus:expert", "formula:formula",
                                   "specialist:camera_both", "specialist:camera_both_s1", "specialist:seeds"}
    f = res["systems"]["formula:formula"]
    assert f["log_acc"][0] == pytest.approx(6 / 24) and f["bias"]["top_share"] == 1.0
    assert f["notlog_recall"][0] == 0
    acc = {s: res["systems"][f"opus:{s}"]["log_acc"] for s in ("view", "full", "expert")}
    assert acc["view"][0] < acc["full"][0] < acc["expert"][0]
    assert all(lo <= m <= hi for m, lo, hi in acc.values())
    assert res["systems"]["opus:full"]["absent"]["abstain"] == 0.5
    assert res["systems"]["opus:full"]["rotation_consistency"] is not None
    assert "vs_specialist" in res["systems"]["opus:expert"]
    assert res["pairs"]["opus:expert - opus:view"]["diff"] > 0
    assert "opus:view - formula:formula" in res["pairs"] and "sol:full - sol:view" not in res["pairs"]
    pairs = list(res["pairs"].values())
    assert [d["p_holm"] for d in pairs] == pytest.approx(analysis.holm([d["p"] for d in pairs]))
    md = out.with_suffix(".md").read_text()
    assert "| p (Holm) |" in md
    for heading in ("## Accuracy on Log clips", "## Paired differences", "## Abstention probe",
                    "## Recall per gold curve", "vs the specialist it was offered"):
        assert heading in md
    assert md in capsys.readouterr().out


def test_main_can_restrict_to_the_clips_of_a_split(tmp_path):
    synthetic_runs(tmp_path)
    keep = tmp_path / "keep.jsonl"
    keep.write_text("".join(json.dumps({"clip_id": c}) + "\n" for c in ("R000", "R001", "R002", "R003", "N0")))
    out = tmp_path / "sub"
    analysis.main(["--agent", str(tmp_path / "agent.jsonl"), "--boot", "100", "--only-clips", str(keep),
                   "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["n_log"] == 4 and res["n_notlog"] == 1
    golds = Counter()
    for cell, n in res["systems"]["opus:view"]["confusion"].items():
        golds[cell.split("|")[0]] += n
    assert golds == {"sony_slog3": 2, "arri_logc3": 2, "dji_dlog": 2, "canon_clog3": 2, "not_log": 2}  # 2 orders


# ---------------------------------------------------------------- usage: coverage, latency, tool calls, tokens
def test_tokens_normalises_both_cli_conventions():
    claude = {"input_tokens": 6, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 900,
              "output_tokens": 50, "output_tokens_details": {"thinking_tokens": 20}}
    codex = {"input_tokens": 1000, "cached_input_tokens": 900, "output_tokens": 50, "reasoning_output_tokens": 20}
    assert analysis.tokens(claude) == dict(input=1006, cached=900, output=50, reasoning=20)
    assert analysis.tokens(codex) == dict(input=1000, cached=900, output=50, reasoning=20)
    exported = {k: v for k, v in claude.items() if k != "output_tokens_details"}    # nested part dropped
    assert analysis.tokens(exported)["reasoning"] is None
    assert analysis.tokens(None) == dict(input=None, cached=None, output=None, reasoning=None)


def usage_rec(clip, task, rot, *, latency=10.0, attempts=1, tools=("view_frame",), error=None, cost=None,
              model="gpt-6.2-sol", tier="cx_full", n_rot=1):
    return {"model": model, "tier": tier, "clip_id": clip, "task": task, "rotation": rot, "n_rotations": n_rot,
            "latency_s": latency, "attempts": attempts, "tool_calls": list(tools), "error": error,
            "parse_status": "json", "choice_id": "sony_slog3", "transport": "codex-cli", "cost_usd_equiv": cost,
            "usage": {"input_tokens": 1000, "cached_input_tokens": 500, "output_tokens": 40}}


def test_usage_stats_reports_shortfall_retries_and_waits_instead_of_hiding_them():
    clips, log = {"A", "B", "N"}, {"A", "B"}
    recs = [usage_rec("A", "curve", 0, latency=10, tools=["view_frame", "frame_stats"]),
            usage_rec("B", "curve", 0, latency=30, attempts=2),              # retried: not in latency
            usage_rec("N", "curve", 0, latency=9000),                        # usage-cap pause: a wait
            usage_rec("A", "curve_absent", 0, latency=20, error="boom"),     # B's curve_absent is missing
            usage_rec("Z", "curve", 0)]                                      # clip outside the analysis
    u = analysis.usage_stats(recs, clips, log)["sol:full"]
    assert u["calls"] == {"curve": {"got": 3, "expected": 3}, "curve_absent": {"got": 1, "expected": 2}}
    assert u["errors"] == 1 and u["retried"] == 1 and u["waited"] == 1 and u["duplicates"] == 0
    assert u["latency_s"]["n"] == 2 and u["latency_s"]["median"] == 15
    assert u["tool_calls"]["max"] == 2 and u["tool_mix"] == {"view_frame": 1.0, "frame_stats": 0.25}
    assert u["input_tokens"]["median"] == 1000 and u["n_cost"] == 0 and u["cost_usd"] is None
    md = analysis.render_usage({"sol:full": u})
    assert "| sol:full | codex-cli | 1 / 1 | 3 / 3 | 1 / 2 | 0 | 1 |" in md and "not recorded" in md


def test_main_rotation_filter_and_usage_tables(tmp_path):
    synthetic_runs(tmp_path)
    out = tmp_path / "r0"
    analysis.main(["--agent", str(tmp_path / "agent.jsonl"), "--boot", "100", "--rotation", "0", "--usage",
                   "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["systems"]["opus:view"]["n_calls"] == 28                       # one order: one call per clip
    assert res["systems"]["opus:view"]["rotation_consistency"] is None
    u = res["usage"]["opus:full"]
    assert u["rotations"] == [0] and u["calls"]["curve"] == {"got": 28, "expected": 28}
    assert u["calls"]["curve_absent"] == {"got": 24, "expected": 24}
    md = out.with_suffix(".md").read_text()
    assert "option order 0 only" in md and "## Coverage of the agent runs" in md


# ---------------------------------------------------------------- resumed runs and several input files (round 2)
def record(clip: str, choice: str | None, rot: int = 0, tier: str = "cc_full", error: str | None = None) -> dict:
    return dict(model="claude-opus-5-5", tier=tier, clip_id=clip, task="curve", gold={"primary": "sony_slog3"},
                accept_ids=["sony_slog3"], choice_id=choice, top2_ids=[], error=error, rotation=rot)


def test_a_retried_call_is_scored_once_by_its_latest_record():
    recs = [record(f"C{i}", "sony_slog3") for i in range(4)]
    recs.insert(1, record("C3", None, error="timeout"))           # failed first, retried on resume (appended later)
    curve, _ = analysis.agent_calls(recs)
    assert len(curve["opus:full"]) == 4 and all(c["pred"] == "sony_slog3" for c in curve["opus:full"])
    assert analysis.latest_records([*recs, dict(recs[0], dry_run=True)]) == [r for r in recs if not r["error"]]


def test_main_pools_one_system_split_over_several_files(tmp_path):
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    p1.write_text("".join(json.dumps(record(f"C{i}", "sony_slog3")) + "\n" for i in range(8)))
    p2.write_text("".join(json.dumps(record(f"C{i}", "arri_logc3")) + "\n" for i in range(8, 10)))
    analysis.main(["--agent", str(p1), str(p2), "--boot", "50", "--out", str(tmp_path / "r")])
    res = json.loads((tmp_path / "r.json").read_text())
    assert res["n_clips"] == 10 and res["systems"]["opus:full"]["log_acc"][0] == pytest.approx(0.8)


def test_specialist_runs_with_the_same_name_are_refused(tmp_path):
    with pytest.raises(ValueError, match="distinct names"):
        analysis.load_specialist([tmp_path / "v1" / "camera_both", tmp_path / "v2" / "camera_both"], "test")


def test_paired_needs_shared_clips():
    with pytest.raises(ValueError, match="share no"):
        analysis.paired(np.array([1.0, np.nan]), np.array([np.nan, 0.0]), 10, np.random.default_rng(0))


# ---------------------------------------------------------------- a second model: agreement, prior, unfinished arms
def test_model_agreement_matches_calls_on_clip_and_option_order():
    opus = [call("a", "sony_slog3", "sony_slog3", 0), call("a", "sony_slog3", "dji_dlog", 1),
            call("b", "arri_logc3", "sony_slog3", 0), call("c", "dji_dlog", "dji_dlog", 0),
            call("n", "not_log", "not_log", 0)]                                    # not-Log clips are left out
    sol = [call("a", "sony_slog3", "sony_slog3", 0), call("b", "arri_logc3", "arri_logc3", 0),
           call("c", "dji_dlog", "canon_clog3", 0), call("n", "not_log", "not_log", 0)]
    g = analysis.model_agreement(sol, opus)                         # opus order 1 has no Sol partner: ignored
    assert g == dict(n=3, rotations=[0], agree_rate=pytest.approx(1 / 3), acc_when_agree=1.0, both_right=1,
                     a_only_right=1, b_only_right=1, both_wrong=0)
    assert analysis.model_agreement(sol, [call("z", "dji_dlog", "dji_dlog", 0)]) is None


def test_model_pairs_pairs_the_same_arm_of_different_models_only():
    names = ["formula:formula", "specialist:seeds", "opus:view", "opus:full", "opus:expert", "sol:full",
             "sol:expert"]
    assert analysis.model_pairs(names) == [("sol:full", "opus:full"), ("sol:expert", "opus:expert")]


def test_main_excludes_an_unfinished_system_and_reports_prior_and_agreement(tmp_path):
    synthetic_runs(tmp_path)
    recs = [json.loads(line) for line in (tmp_path / "agent.jsonl").read_text().splitlines()]
    sol = [dict(r, model="gpt-6.2-sol", tier=r["tier"].replace("cc_", "cx_")) for r in recs
           if r["rotation"] == 0 and not r.get("dry_run") and (r["tier"] != "cc_view" or "R" <= r["clip_id"] < "R010")]
    (tmp_path / "sol.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sol))
    out = tmp_path / "both"
    args = ["--agent", str(tmp_path / "agent.jsonl"), str(tmp_path / "sol.jsonl"), "--boot", "100"]
    analysis.main([*args, "--exclude", "sol:view", "--out", str(out)])
    res = json.loads(out.with_suffix(".json").read_text())
    assert "sol:view" not in res["systems"] and res["excluded"] == {"sol:view": {"curve_clips": 10,
                                                                                 "absent_clips": 0}}
    assert not any("sol:view" in k for k in res["pairs"]) and "sol:expert - opus:expert" in res["pairs"]
    g = res["agreement"]["sol:full ~ opus:full"]
    assert g["rotations"] == [0] and g["n"] == 24 and g["agree_rate"] == 1.0   # Sol copies Opus's order 0
    assert res["gold_prior_share"] == 0.25                                    # every 4th Log clip is S-Log3
    s = res["systems"]["opus:view"]
    assert s["log_undetermined"][0] == 0 and 0 <= s["log_prior"][1] <= s["log_prior"][0] <= s["log_prior"][2]
    md = out.with_suffix(".md").read_text()
    assert "Not scored (incomplete run): sol:view (`curve` answers for 10 of 28 clips" in md
    assert "## Prior and abstention on Log clips" in md and "| sol:full ~ opus:full | 24 | 1.000 |" in md
    with pytest.raises(SystemExit):                                           # a typo must not pass silently
        analysis.main([*args, "--exclude", "sol:veiw", "--out", str(out)])
