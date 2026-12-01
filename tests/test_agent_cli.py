"""camlog.agent_cli with fake backends: prompt building, transcript parsing, records and resume keys.

No real CLI is called: the Claude Code / Codex executables are replaced by a small Python script that prints a
canned transcript, and the end-to-end runs replace the backend call itself.
"""
import json
import stat
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from cameralogbench import taxonomy
from cameralogbench.eval import prompts, runner

from camlog import agent_cli, toolloop, usage_guard

ANSWER = '{"choice": "A", "top2": ["A", "B"], "confidence": 0.6}'
OPTIONS = list(taxonomy.OPTION_SET_CURVE_EXT2)


@pytest.fixture()
def bench(tmp_path):
    """One clip with three webp frames and its `curve` item, in the benchmark layout."""
    root = tmp_path / "data"
    rel = [f"frames/real/C0/p{q}.webp" for q in (25, 50, 75)]
    for i, r in enumerate(rel):
        (root / r).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / r), np.full((18, 32, 3), 60 + 40 * i, np.uint8))
    item = {"item_id": "C0__curve", "clip_id": "C0", "task": "curve", "options": OPTIONS,
            "input": {"image_webp": rel[1], "frames_webp": rel, "frame_positions": ["p25", "p50", "p75"]},
            "gold": {"primary": "sony_slog3", "accept": ["sony_slog3"]}, "meta": {"subset": "real"}}
    ann = tmp_path / "ann.jsonl"
    ann.write_text(json.dumps(item) + "\n")
    return ann, root


def jobs_of(ann: Path, root: Path, rotations: int = 1) -> list[runner.Job]:
    items = runner.load_items([ann])
    blank = {k: ("", False) for k in ("v5", "ext", "ext2")}
    jobs, warnings = runner.build_jobs(items, ["m"], ["zero_shot"], rotations, root, blank, blank,
                                       runner.clip_option_sets(items), False, frames_mode="k3", effort="high")
    assert not warnings
    return jobs


@pytest.mark.parametrize("arm", agent_cli.ARMS)
def test_user_text_tells_the_model_how_to_reach_the_frames(bench, arm):
    job = jobs_of(*bench)[0]
    text = agent_cli.user_text(job, arm)
    assert text.startswith("The frames are not attached inline. Call the tool view_frame (frame = 1..3)")
    assert "3 frames from the same clip are available" in text and "are attached" not in text
    assert ("specialist_model" in text) == (arm == "expert")
    assert ("candidate_check" in text) == (arm in ("full", "expert"))
    official = prompts.build_user_text("curve", "zero_shot", job.options, None, job.frame_positions)
    assert text.endswith(official[len(prompts.image_clause("zero_shot", job.frame_positions)):])


def test_key_of_is_stable_and_separates_arm_rotation_and_backend(bench, monkeypatch):
    j0, j1 = jobs_of(*bench, rotations=2)
    monkeypatch.setattr(agent_cli, "BACKEND", "claude")
    k = agent_cli.key_of(j0, "view")
    assert k == agent_cli.key_of(j0, "view")
    assert len({k, agent_cli.key_of(j0, "full"), agent_cli.key_of(j1, "view")}) == 3
    monkeypatch.setattr(agent_cli, "BACKEND", "codex")
    assert agent_cli.key_of(j0, "view") != k


# ---------------------------------------------------------------- fake CLI executables
FAKE_CLI = r'''
import json, os, sys
mode = os.environ.get("FAKE_MODE", "ok")
log = {"argv": sys.argv[1:], "cwd_files": sorted(os.listdir("."))}
if os.path.exists("mcp.json"):
    log["mcp"] = json.load(open("mcp.json"))
if "exec" in sys.argv:                                   # codex
    log["stdin"] = sys.stdin.read()
    open(os.environ["FAKE_LOG"], "w").write(json.dumps(log))
    if mode == "error":
        print(json.dumps({"type": "error", "message": "usage limit reached"}))
        sys.exit(1)
    status = "failed" if mode == "toolerr" else "completed"
    print(json.dumps({"type": "item.completed", "item": {"type": "mcp_tool_call", "tool": "view_frame",
                                                           "status": status}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 3}}))
    open(sys.argv[sys.argv.index("-o") + 1], "w").write(os.environ["FAKE_ANSWER"])
    sys.exit(0)
open(os.environ["FAKE_LOG"], "w").write(json.dumps(log))
status = "failed" if mode == "mcpfail" else "connected"
print(json.dumps({"type": "system", "subtype": "init", "mcp_servers": [{"name": "camlog", "status": status}]}))
print("not json: a stray log line")
if mode != "noview":
    print(json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "mcp__camlog__view_frame", "input": {"frame": 1}}]}}))
print(json.dumps({"type": "user", "message": {"content": [
    {"type": "tool_result", "is_error": mode == "toolerr"}]}}))
if mode == "noresult":
    sys.exit(3)
print(json.dumps({"type": "result", "result": "" if mode == "sessionerr" else os.environ["FAKE_ANSWER"],
                  "is_error": mode == "sessionerr", "usage": {"input_tokens": 11}, "stop_reason": "end_turn",
                  "num_turns": 2, "total_cost_usd": 0.01}))
'''


@pytest.fixture()
def fake_cli(tmp_path, monkeypatch):
    """Point CAMLOG_CLAUDE / CAMLOG_CODEX at the fake script; returns a reader for what it was called with."""
    exe = tmp_path / "bin" / "fake_cli"
    exe.parent.mkdir()
    exe.write_text(f"#!{sys.executable}\n{FAKE_CLI}")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "fake_log.json"
    monkeypatch.setattr(agent_cli, "CLAUDE", str(exe))
    monkeypatch.setattr(agent_cli, "CODEX", str(exe))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("FAKE_ANSWER", ANSWER)
    monkeypatch.setenv("CAMLOG_CKPT", "")
    return lambda: json.loads(log.read_text())


def test_call_claude_parses_the_stream_and_isolates_the_session(fake_cli, bench, tmp_path):
    frames = jobs_of(*bench)[0].image_paths
    trace = tmp_path / "tr" / "t.jsonl"
    out = agent_cli.call_claude("the question", frames, "full", "claude-x", "high", 60, trace)
    assert out["error"] is None and out["raw"] == ANSWER
    assert out["tools"] == ["view_frame"] and out["turns"] == 2 and out["cost"] == 0.01
    assert trace.is_file()
    seen = fake_cli()
    argv = seen["argv"]
    assert argv[-1] == "the question" and argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--allowedTools") + 1] == "mcp__camlog" and "--strict-mcp-config" in argv
    assert argv[argv.index("--effort") + 1] == "high" and argv[argv.index("--model") + 1] == "claude-x"
    env = seen["mcp"]["mcpServers"]["camlog"]["env"]
    assert env["CAMLOG_ARM"] == "full" and env["CAMLOG_FRAMES"].split("|") == [str(p.resolve()) for p in frames]
    assert seen["cwd_files"] == ["mcp.json"]                                    # an empty private directory


@pytest.mark.parametrize(("mode", "error"), [
    ("noview", "model answered without viewing a frame"), ("toolerr", "1 tool call(s) failed"),
    ("mcpfail", "mcp server failed to start"), ("noresult", "no result (exit 3)"),
    ("sessionerr", "session error"),
])
def test_call_claude_turns_infrastructure_faults_into_errors(fake_cli, bench, monkeypatch, mode, error):
    monkeypatch.setenv("FAKE_MODE", mode)
    out = agent_cli.call_claude("q", jobs_of(*bench)[0].image_paths, "view", "m", None, 60, None)
    assert out["raw"] is None and out["error"].startswith(error)


def test_call_codex_parses_events_and_disables_builtin_tools(fake_cli, bench):
    out = agent_cli.call_codex("the question", jobs_of(*bench)[0].image_paths, "measure", "gpt-x", None, 60, None)
    assert out["error"] is None and out["raw"] == ANSWER and out["tools"] == ["view_frame"] and out["turns"] == 1
    seen = fake_cli()
    argv = seen["argv"]
    assert argv[:2] == ["exec", "--model"] and 'model_reasoning_effort="medium"' in argv
    assert all(f in argv for f in ("shell_tool", "browser_use", "multi_agent"))
    assert seen["stdin"].endswith("the question") and seen["stdin"].startswith(prompts.SYSTEM_PROMPT)
    assert any('CAMLOG_ARM="measure"' in a for a in argv)


@pytest.mark.parametrize(("mode", "error"), [("error", "codex exit 1: usage limit reached"),
                                             ("toolerr", "1 tool call(s) failed")])
def test_call_codex_errors(fake_cli, bench, monkeypatch, mode, error):
    monkeypatch.setenv("FAKE_MODE", mode)
    out = agent_cli.call_codex("q", jobs_of(*bench)[0].image_paths, "view", "m", "low", 60, None)
    assert out["raw"] is None and out["error"].startswith(error)


def test_call_claude_timeout(fake_cli, bench, monkeypatch, tmp_path):
    slow = tmp_path / "bin" / "slow"
    slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(10)\n")
    slow.chmod(0o755)
    monkeypatch.setattr(agent_cli, "CLAUDE", str(slow))
    out = agent_cli.call_claude("q", jobs_of(*bench)[0].image_paths, "view", "m", None, 0.3, None)
    assert out["error"] == "timeout after 0.3s"


# ---------------------------------------------------------------- end-to-end runs with a fake backend call
class FakeBackend:
    """Records each call and answers with the given errors first, then a valid answer."""

    def __init__(self, errors: tuple[str, ...] = ()) -> None:
        self.calls: list[dict] = []
        self.errors = list(errors)

    def __call__(self, prompt, frames, arm, model, effort, timeout, trace_path) -> dict:
        self.calls.append(dict(prompt=prompt, frames=frames, arm=arm, model=model, effort=effort))
        if self.errors:
            return dict(raw=None, usage={}, error=self.errors.pop(0), finish_reason=None, tools=[])
        return dict(raw=ANSWER, usage={"input_tokens": 1}, error=None, finish_reason="end_turn",
                    tools=["view_frame"], turns=2, cost=0.0)


def run_main(bench, out: Path, *extra: str) -> list[dict]:
    ann, root = bench
    agent_cli.main(["--annotations", str(ann), "--data-root", str(root), "--model", "m", "--effort", "high",
                    "--tasks", "curve", "--rotations", "2", "--workers", "2", "--run-tag", "t", "--out", str(out),
                    *extra])
    return [json.loads(line) for line in out.read_text().splitlines()]


@pytest.fixture()
def backend(monkeypatch):
    monkeypatch.setattr(agent_cli, "BACKEND", "claude")              # main() sets the global; restore it after
    fake = FakeBackend()
    monkeypatch.setattr(agent_cli, "call_claude", fake)
    return fake


def test_main_writes_scored_records_and_resumes(bench, backend, tmp_path):
    out = tmp_path / "runs" / "dev.jsonl"
    recs = run_main(bench, out, "--no-guard", "--arms", "view", "full")
    assert len(recs) == len(backend.calls) == 2 * 2                              # 2 rotations x 2 arms
    assert {r["tier"] for r in recs} == {"cc_view", "cc_full"}
    jobs = {(j.rotation, j.item["item_id"]): j for j in jobs_of(*bench, rotations=2)}
    for r in recs:
        assert r["error"] is None and r["parse_status"] == "json" and r["choice_id"] == r["options"][0]
        assert r["correct"] == (r["choice_id"] == "sony_slog3")
        assert r["request_hash"] == agent_cli.key_of(jobs[(r["rotation"], r["item_id"])], r["tier"][3:])
        assert r["tool_calls"] == ["view_frame"] and r["image_paths"][0] == "frames/real/C0/p25.webp"
        assert r["request_params"] == {"backend": "claude-code-cli", "effort": "high", "arm": r["tier"][3:]}
    assert all(c["effort"] == "high" and c["prompt"].startswith("The frames are not attached") for c in backend.calls)

    assert len(run_main(bench, out, "--no-guard", "--arms", "view", "full")) == 4    # resume: nothing re-run
    assert len(backend.calls) == 4
    run_main(bench, out, "--no-guard", "--arms", "view", "measure")                  # only the new arm runs
    assert len(backend.calls) == 6 and {c["arm"] for c in backend.calls[4:]} == {"measure"}


def test_errors_are_retried_and_failed_records_rerun_on_resume(bench, backend, tmp_path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(agent_cli.time, "sleep", sleeps.append)
    backend.errors = ["rate limit hit (429)", "mcp server failed to start", "boom", "boom"]
    out = tmp_path / "dev.jsonl"
    recs = run_main(bench, out, "--no-guard", "--arms", "view", "--retries", "1", "--limit-wait", "7",
                    "--workers", "1")
    # job 1: rate limit -> sleep --limit-wait, retry fails -> error record; job 2: other error -> sleep 20 s, same
    assert sleeps[:2] == [7, 20] and sum(r["error"] is not None for r in recs) == 2
    assert all(r["attempts"] == 2 for r in recs)
    recs = run_main(bench, out, "--no-guard", "--arms", "view", "--retries", "0")
    assert [r["error"] for r in recs[2:]] == [None, None]                       # the failed jobs were re-run


def test_usage_guard_is_consulted_before_each_call(bench, backend, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(usage_guard, "wait_for_budget", lambda be, model, force: seen.append((be, model, force)))
    run_main(bench, tmp_path / "dev.jsonl", "--arms", "view")
    assert seen == [("claude", "m", False)] * 2


@pytest.mark.parametrize(("backend_name", "tier"), [("codex", "cx_full"), ("openai", "os_full")])
def test_other_backends_get_their_own_tier_and_prompt(bench, monkeypatch, tmp_path, backend_name, tier):
    monkeypatch.setattr(agent_cli, "BACKEND", "claude")
    fake = FakeBackend()
    monkeypatch.setattr(agent_cli, "call_codex", fake)
    monkeypatch.setattr(toolloop, "call_openai", fake)
    monkeypatch.setattr(usage_guard, "wait_for_budget", lambda *a: pytest.fail("guard must not run"))
    extra = ["--no-guard"] if backend_name == "codex" else []
    recs = run_main(bench, tmp_path / "dev.jsonl", "--backend", backend_name, "--arms", "full", *extra)
    assert {r["tier"] for r in recs} == {tier} and len(fake.calls) == 2
    official = fake.calls[0]["prompt"].startswith(prompts.image_clause("zero_shot", ["p25", "p50", "p75"]))
    assert official == (backend_name == "openai")                    # openai attaches frames inline

