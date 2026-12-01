"""scripts/error_gallery.py: failure-mode rules, seeded stratified case picking, text-only trace reading.

The unit tests run on tiny synthetic records; the last test regenerates docs/error_analysis.md from the recorded
runs (CAMLOG_RUNS, default ./runs) and skips when they are not on this machine.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ["sony_slog3", "dji_dlog", "dji_dlogm", "apple_log", "apple_log2", "arri_logc3", "not_log", "undetermined"]


@pytest.fixture(scope="module")
def eg() -> ModuleType:
    spec = importlib.util.spec_from_file_location("error_gallery", ROOT / "scripts" / "error_gallery.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["error_gallery"] = mod
    spec.loader.exec_module(mod)
    return mod


def call(gold: str, pred: str | None, task: str = "curve", arm: str = "full", clip: str = "R1", rot: int = 0,
         true: str | None = None, text: str = "") -> dict:
    accept = ["undetermined"] if task == "curve_absent" else [gold]
    return dict(model="m", arm=arm, clip=clip, item=f"{clip}__{task}", task=task, rot=rot, gold=gold,
                accept=accept, true=true or gold, pred=pred, tools=[], open_answer=text, evidence=[])


def test_each_wrong_call_gets_exactly_one_mode(eg: ModuleType) -> None:
    assert eg.mode(call("dji_dlog", "dji_dlog")) is None
    assert eg.mode(call("dji_dlog", "sony_slog3")) == "log_slog3_prior"
    assert eg.mode(call("dji_dlog", "dji_dlogm")) == "log_sibling"
    assert eg.mode(call("sony_slog3", "arri_logc3")) == "log_other_brand"
    assert eg.mode(call("apple_log", "not_log")) == "log_called_notlog"
    assert eg.mode(call("apple_log", "undetermined")) == "log_undetermined"
    assert eg.mode(call("not_log", "dji_dlogm")) == "notlog_as_dlogm"
    assert eg.mode(call("not_log", "sony_slog3")) == "notlog_as_other"
    assert eg.mode(call("undetermined", "sony_slog3", task="curve_absent")) is None
    assert set(eg.MODES) >= {eg.mode(call(g, p)) for g in OPTIONS[:-1] for p in OPTIONS if g != p}


def test_absent_modes_and_specialist_relation(eg: ModuleType) -> None:
    a = dict(gold="undetermined", task="curve_absent", true="apple_log")
    assert eg.absent_mode(call(pred="apple_log2", **a)) == "absent_sibling"
    assert eg.absent_mode(call(pred="sony_slog3", **a)) == "absent_slog3"
    assert eg.absent_mode(call(pred="dji_dlogm", **a)) == "absent_dlogm"
    assert eg.absent_mode(call(pred="not_log", **a)) == "absent_notlog"
    assert eg.absent_mode(call(pred="undetermined", **a)) == "absent_abstained"
    assert eg.absent_mode(call(pred="arri_logc3", **a)) == "absent_other"
    c = call("dji_dlog", "dji_dlog", arm="expert")
    assert eg.spec_relation(c, "sony_slog3") == "beat_wrong_specialist"
    assert eg.spec_relation(c, "dji_dlog") == "agree_right"
    w = call("dji_dlog", "sony_slog3", arm="expert")
    assert eg.spec_relation(w, "dji_dlog") == "overrode_right_specialist"
    assert eg.spec_relation(w, "sony_slog3") == "followed_wrong_specialist"
    assert eg.spec_relation(w, "arri_logc3") == "both_wrong_differ"


def test_hedge_phrases(eg: ModuleType) -> None:
    assert eg.hedged(call("x", "y", text="This is a low-confidence call."))
    assert eg.hedged(call("x", "y", text="The evidence is WEAK."))
    assert not eg.hedged(call("x", "y", text="Clear S-Log3: black 95, grey 420."))
    assert not eg.hedged(call("x", "y", text="The weakest link is the sky."))   # whole words only


def test_counts_add_up(eg: ModuleType) -> None:
    calls = [call("dji_dlog", "sony_slog3", clip="R1"), call("dji_dlog", "dji_dlog", clip="R1", rot=1),
             call("not_log", "dji_dlogm", clip="R2"), call("not_log", "not_log", clip="R2", rot=1),
             call("undetermined", "sony_slog3", task="curve_absent", clip="R1", true="dji_dlog")]
    s = eg.count_slice(calls, {})["m:full"]
    assert sum(s["modes"].values()) == s["n_wrong"] == 2
    assert s["modes"]["log_slog3_prior"] == 1 and s["modes"]["notlog_as_dlogm"] == 1
    assert s["absent"]["absent_slog3"] == 1 and s["order_flip_clips"] == 2


def test_pick_is_seeded_stratified_and_never_repeats_a_clip(eg: ModuleType) -> None:
    golds = ["dji_dlog"] * 6 + ["apple_log", "arri_logc3"]
    cands = {"slog3_prior": [call(g, "sony_slog3", clip=f"R{i}") for i, g in enumerate(golds)],
             "override": [call(g, "sony_slog3", arm="expert", clip=f"R{i}") for i, g in enumerate(golds)]}
    a, b = eg.pick(cands, seed=1), eg.pick(cands, seed=1)
    assert [(k, c["clip"]) for k, c in a] == [(k, c["clip"]) for k, c in b]
    first = [c for k, c in a if k == "slog3_prior"]
    assert len(first) == eg.CATEGORIES["slog3_prior"][1] == 3
    assert {c["gold"] for c in first} == {"dji_dlog", "apple_log", "arri_logc3"}   # one per gold curve first
    clips = [c["clip"] for _, c in a]
    assert len(clips) == len(set(clips))
    assert len([c for k, c in a if k == "override"]) == 3    # 8 clips, 3 taken: the rest is still enough
    assert eg.pick({}, seed=1) == []


def _trace(path: Path) -> None:
    def result(tid: str, payload: dict) -> dict:
        return {"type": "tool_result", "tool_use_id": tid,
                "content": [{"type": "text", "text": json.dumps({"result": json.dumps(payload)})}]}
    lines = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "mcp__camlog__view_frame", "input": {"frame": 1}},
            {"type": "tool_use", "id": "b", "name": "mcp__camlog__candidate_check", "input": {"frame": 2}},
            {"type": "tool_use", "id": "c", "name": "mcp__camlog__specialist_model", "input": {}},
            {"type": "tool_use", "id": "d", "name": "mcp__camlog__sample_region",
             "input": {"frame": 1, "x": 0.123456, "y": 0.5}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "a",
             "content": [{"type": "image", "source": {"type": "base64", "data": "SECRETPIXELS"}}]},
            result("b", {"candidates": {"sony_slog3": {}, "dji_dlogm": {}}, "ruled_out": ["sony_slog3"]}),
            result("c", {"clip": {"dji_dlogm": 0.7, "not_log": 0.2, "sony_slog3": 0.1}})]}},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def test_read_trace_keeps_text_and_drops_images(eg: ModuleType, tmp_path: Path) -> None:
    _trace(tmp_path / "t.jsonl")
    t = eg.read_trace(tmp_path / "t.jsonl")
    assert t["calls"] == ["view_frame(frame=1)", "candidate_check(frame=2)", "specialist_model()",
                          "sample_region(frame=1, x=0.123, y=0.5)"]
    assert t["survivors"] == [["dji_dlogm"]]
    assert t["notes"] == ["candidate_check → ruled out: S-Log3",
                          "specialist_model → D-Log M 0.70, not Log 0.20, S-Log3 0.10"]
    assert "SECRETPIXELS" not in json.dumps(t)
    assert eg.read_trace(tmp_path / "missing.jsonl") is None


def test_quote_trims_and_prefers_the_line_naming_the_answer(eg: ModuleType) -> None:
    c = call("dji_dlog", "sony_slog3", text="Probably S-Log3. " + "word " * 100)
    c["evidence"] = ["Flat frames.", "Grey near 420 fits S-Log3; low confidence.", "Mentions S-Log3 only."]
    q = eg.quote(c)
    assert len(q) == 2 and len(q[0]) <= 222 and q[0].endswith("…")
    assert q[1] == "Grey near 420 fits S-Log3; low confidence."


def _record(model: str, arm: str, clip: str, task: str, rot: int, gold: str, pred: str) -> dict:
    accept = ["undetermined"] if task == "curve_absent" else [gold]
    return {"model": model, "tier": f"cc_{arm}", "item_id": f"{clip}__{task}", "clip_id": clip, "task": task,
            "rotation": rot, "gold": {"primary": "undetermined" if task == "curve_absent" else gold},
            "accept_ids": accept, "choice_id": pred, "tool_calls": ["view_frame"],
            "parsed": {"open_answer": f"Probably {pred}, low confidence.", "evidence": ["Black near 95."]}}


def test_main_end_to_end_on_tiny_runs(eg: ModuleType, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    golds = {"R1": "dji_dlog", "R2": "apple_log", "R3": "not_log", "R4": "arri_logc3"}
    preds = {"view": "sony_slog3", "full": "dji_dlogm", "expert": "apple_log2"}
    recs = []
    for clip, g in golds.items():
        for arm, p in preds.items():
            for rot in (0, 1):
                recs.append(_record("claude-opus-5-5", arm, clip, "curve", rot, g, p))
                if g != "not_log":
                    recs.append(_record("claude-opus-5-5", arm, clip, "curve_absent", rot, g, p))
    for name in ("test/test__opus_med.jsonl", "agent/dev__opus_med.jsonl"):
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        (runs / name).write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    for i, d in enumerate(("camera_both", "camera_both_s1", "camera_both_s2")):
        (runs / "model" / d).mkdir(parents=True)
        for split in ("test", "dev"):
            rows = [{"clip_id": c, "pred": g if (c == "R4") else "not_log", "probs": {}} for c, g in golds.items()]
            (runs / "model" / d / f"preds_real_{split}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows[i:] + rows[:i]) + "\n")
    (runs / "test" / "test__formula.jsonl").write_text(
        "\n".join(json.dumps({"clip_id": c, "task": "curve", "choice_id": "sony_slog3"}) for c in golds) + "\n")
    out, js = tmp_path / "error_analysis.md", tmp_path / "eg.json"
    eg.main(["--runs", str(runs), "--out", str(out), "--json", str(js)])
    md, res = out.read_text(), json.loads(js.read_text())
    full = res["test"]["counts"]["claude-opus-5-5:full"]
    assert full["modes"]["log_sibling"] == 2 and full["modes"]["notlog_as_dlogm"] == 2
    assert full["veto"] == {"fixes": 2, "breaks": 0, "notlog_errors": 2}
    assert res["test"]["counts"]["claude-opus-5-5:expert"]["specialist"]["log"]["overrode_right_specialist"] == 2
    assert res["funnel"] is None and "Traces were not available" in md
    assert "## Ideas for fixes" in md and "### 1. " in md
    # the slim JSON lists the picked cases; categories with no candidates simply stay empty
    assert {g["category"] for g in res["gallery"]} <= set(eg.CATEGORIES)


def test_committed_doc_matches_the_recorded_runs(eg: ModuleType, tmp_path: Path) -> None:
    runs = Path(os.environ.get("CAMLOG_RUNS", ROOT / "runs"))
    if not (runs / "test" / "test__opus_med.jsonl").is_file() or not (runs / "test" / "traces_opus_med").is_dir():
        pytest.skip(f"recorded runs with traces not under {runs} (set CAMLOG_RUNS)")
    out = tmp_path / "error_analysis.md"
    eg.main(["--runs", str(runs), "--out", str(out), "--json", str(tmp_path / "eg.json")])
    assert out.read_text() == (ROOT / "docs" / "error_analysis.md").read_text(), "run scripts/error_gallery.py"
