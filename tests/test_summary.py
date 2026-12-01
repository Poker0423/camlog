"""camlog.summary over a fabricated runs/ tree (model metrics + agent records)."""
import json

from camlog import summary


def make_runs(root) -> None:
    m = root / "runs" / "model" / "camera_both"
    m.mkdir(parents=True)
    m.joinpath("metrics.json").write_text(json.dumps({
        "synth_val": {a: {"acc": v} for a, v in (("formula", 0.99), ("exposure", 0.95), ("camera", 0.9))},
        "real_dev": {"acc": 0.41, "top2": 0.6, "macro_acc": 0.38, "not_log_detected": 0.8},
        "synth_scene": {"acc": 0.97}}))
    a = root / "runs" / "agent"
    a.mkdir(parents=True)

    def rec(item, rot, gold, correct, task="curve", choice="sony_slog3", error=None, tools=("view_frame",)):
        return {"model": "claude-opus-5-5", "effort": "high", "tier": "cc_full", "item_id": item, "rotation": rot,
                "task": task, "gold": {"primary": gold}, "correct": correct, "top2_hit": True,
                "choice_id": choice, "tool_calls": list(tools), "error": error}

    recs = [rec("A", 0, "sony_slog3", False), rec("A", 0, "sony_slog3", True),       # latest record wins
            rec("B", 0, "arri_logc3", False, tools=("view_frame", "frame_stats", "candidate_check")),
            rec("N", 0, "not_log", True, choice="not_log"),
            rec("X", 0, "dji_dlog", False, task="curve_absent", choice="undetermined"),
            rec("C", 0, "sony_slog3", None, error="timeout")]                          # errors are skipped
    a.joinpath("dev__opus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    a.joinpath("test__opus.jsonl").write_text(json.dumps(rec("Z", 0, "sony_slog3", True)) + "\n")   # not dev


def test_models_table_has_one_row_per_run(tmp_path):
    make_runs(tmp_path)
    rows = [line for line in summary.models(tmp_path) if line.startswith("| camera_both")]
    assert rows == ["| camera_both | 0.99 / 0.95 / 0.90 | 0.41 | 0.6 | 0.38 | 0.8 | 0.97 |"]


def test_agents_table_scores_dev_records_only(tmp_path):
    make_runs(tmp_path)
    rows = [line for line in summary.agents(tmp_path) if line.startswith("| claude-opus-5-5")]
    # Log clips A (right, latest record) and B (wrong); one not-Log clip detected; one abstention out of one
    assert rows == ["| claude-opus-5-5 | high | cc_full | 0.500 | 1.000 | 1.000 | 1.000 | 4 | 1.500 |"]


def test_main_prints_both_sections_for_a_given_root(tmp_path, capsys):
    make_runs(tmp_path)
    assert summary.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "## Specialist model" in out and "## Agent arms on the dev slice" in out and "camera_both" in out
