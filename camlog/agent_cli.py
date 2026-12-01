"""Run CameraLogBench questions through a headless Claude Code session (subscription login, no API key).

Each question is one isolated session: no built-in tools, no settings, and a private MCP server
(``camlog.mcp_server``) that exposes only the frames of that question. Arms:

  view     the model can only look at the frames               (no-tools control)
  measure  + frame_stats, sample_region, find_patches          (pixel measurement)
  full     + curve_table, candidate_check, decode_region       (measurement + vendor formulas)
  expert   + specialist_model (set CAMLOG_CKPT)                (the trained classifier as a tool)

Questions, option rotations, answer parsing and scoring are the official ones (``cameralogbench.eval``):
the output file is in the official runner's record format and is scored with ``cameralogbench.eval.score``.
The tier label is ``cc_<arm>``. The file is append-only and resumable.

    python -m camlog.agent_cli --annotations splits/real_dev.jsonl --data-root data/CameraLogBench \
        --model claude-opus-5-5 --effort high --arms view full --tasks curve curve_absent \
        --rotations 2 --workers 4 --out runs/agent/dev__opus.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cameralogbench.eval import prompts, runner

from camlog import usage_guard

CLAUDE = os.environ.get("CAMLOG_CLAUDE", "claude")
ARMS = ("view", "measure", "full", "expert")
LIMIT_MARKERS = ("usage limit", "rate limit", "limit reached", "overloaded", "529", "429", "try again later")

_ACCESS = {
    "view": "The frames are not attached inline. Call the tool view_frame (frame = 1..{n}) to look at each frame "
            "before answering.",
    "measure": "The frames are not attached inline. Call the tool view_frame (frame = 1..{n}) to look at each frame. "
               "You also have measurement tools that read the same files: frame_stats (percentiles, black floor, "
               "highlight plateau, histogram), sample_region (eyedropper) and find_patches. Use them: measure "
               "before you answer instead of estimating code values by eye.",
    "full": "The frames are not attached inline. Call the tool view_frame (frame = 1..{n}) to look at each frame. "
            "You also have measurement tools that read the same files: frame_stats (percentiles, black floor, "
            "highlight plateau, histogram), sample_region (eyedropper), find_patches, curve_table (published key "
            "code values of each curve), candidate_check (decodes the frame with every candidate formula and tests "
            "physical consistency) and decode_region. Use them: measure before you answer instead of estimating "
            "code values by eye.",
}


_ACCESS["expert"] = _ACCESS["full"].replace(
    " and decode_region.", ", decode_region and specialist_model (a classifier trained on synthetic renders "
    "only; a hint to cross-check, not an oracle).")


def user_text(job: runner.Job, arm: str) -> str:
    """The official zero_shot question with the 'attached frame' clause replaced by how to reach the frames."""
    n = len(job.image_paths or [])
    pos = job.frame_positions if n > 1 else None
    text = prompts.build_user_text(job.item["task"], "zero_shot", job.options, None, pos)
    clause = prompts.image_clause("zero_shot", pos)
    assert text.startswith(clause)
    head = _ACCESS[arm].format(n=n)
    if n > 1:
        head += " " + clause.replace("are attached", "are available")
    return head + text[len(clause):]


def call_claude(prompt: str, frames: list[Path], arm: str, model: str, effort: str | None, timeout: int,
                trace_path: Path | None) -> dict:
    """One headless session. -> dict(raw, usage, error, finish_reason, tools, turns, cost)."""
    work = Path(tempfile.mkdtemp(prefix="camlog_q_"))
    try:
        cfg = {"mcpServers": {"camlog": {
            "command": sys.executable, "args": ["-m", "camlog.mcp_server"],
            "env": {"CAMLOG_FRAMES": "|".join(str(Path(p).resolve()) for p in frames), "CAMLOG_ARM": arm,
                    "CAMLOG_CKPT": os.environ.get("CAMLOG_CKPT", "")}}}}
        (work / "mcp.json").write_text(json.dumps(cfg))
        cmd = [CLAUDE, "-p", "--model", model, "--system-prompt", prompts.SYSTEM_PROMPT, "--tools", "",
               "--mcp-config", "mcp.json", "--strict-mcp-config", "--allowedTools", "mcp__camlog",
               "--permission-mode", "dontAsk", "--no-session-persistence", "--setting-sources", "",
               "--output-format", "stream-json", "--verbose"]
        if effort:
            cmd += ["--effort", effort]
        cmd.append(prompt)
        try:
            p = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return dict(raw=None, usage={}, error=f"timeout after {timeout}s", finish_reason=None, tools=[])
        tools, result, mcp_ok, tool_errors = [], None, None, 0
        for line in p.stdout.splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("type")
            if t == "system" and d.get("subtype") == "init":
                mcp_ok = all(s.get("status") == "connected" for s in d.get("mcp_servers") or [{}])
            elif t == "assistant":
                for c in d.get("message", {}).get("content", []):
                    if c.get("type") == "tool_use":
                        tools.append(c.get("name", "").replace("mcp__camlog__", ""))
            elif t == "user":
                content = d.get("message", {}).get("content", [])
                for c in content if isinstance(content, list) else []:
                    if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("is_error"):
                        tool_errors += 1
            elif t == "result":
                result = d
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(p.stdout)
        if result is None:
            return dict(raw=None, usage={}, error=f"no result (exit {p.returncode}): {(p.stderr or p.stdout)[-300:]}",
                        finish_reason=None, tools=tools)
        if mcp_ok is False:
            return dict(raw=None, usage={}, error="mcp server failed to start", finish_reason=None, tools=tools)
        raw = result.get("result")
        err = None
        if result.get("is_error") or not raw:
            err = f"session error: {str(raw)[:300]}"
        elif tool_errors:
            err = f"{tool_errors} tool call(s) failed"  # infrastructure fault, never a scored answer
        elif "view_frame" not in tools:
            err = "model answered without viewing a frame"
        return dict(raw=None if err else raw, usage=result.get("usage") or {}, error=err,
                    finish_reason=result.get("stop_reason") or result.get("subtype"), tools=tools,
                    turns=result.get("num_turns"), cost=result.get("total_cost_usd"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


CODEX = os.environ.get("CAMLOG_CODEX", "codex")
CODEX_PATH = os.environ.get("CAMLOG_CLI_PATH", "")
# built-in Codex tools that could reach the filesystem, the web or other agents; MCP tools still work
CODEX_DISABLE = ("shell_tool", "unified_exec", "view_image", "apps", "plugins", "browser_use", "browser_use_external",
                 "computer_use", "in_app_browser", "skill_search", "tool_suggest", "remote_plugin", "goals",
                 "image_generation", "multi_agent", "sleep_tool")


def call_codex(prompt: str, frames: list[Path], arm: str, model: str, effort: str | None, timeout: int,
               trace_path: Path | None) -> dict:
    """One `codex exec` session (ChatGPT login) with the same MCP server and no shell/file/web tools."""
    work = Path(tempfile.mkdtemp(prefix="camlog_cx_"))
    try:
        env_toml = "{" + ",".join(f'{k}="{v}"' for k, v in {
            "CAMLOG_FRAMES": "|".join(str(Path(p).resolve()) for p in frames), "CAMLOG_ARM": arm,
            "CAMLOG_CKPT": os.environ.get("CAMLOG_CKPT", "")}.items()) + "}"
        cmd = [CODEX, "exec", "--model", model, "-c", f'model_reasoning_effort="{effort or "medium"}"',
               "-c", 'cli_auth_credentials_store="file"', "-c", 'approval_policy="never"',
               "-c", 'web_search="disabled"',
               "-c", 'mcp_servers.camlog.default_tools_approval_mode="approve"',
               "-c", f'mcp_servers.camlog.command="{sys.executable}"',
               "-c", 'mcp_servers.camlog.args=["-m","camlog.mcp_server"]',
               "-c", f"mcp_servers.camlog.env={env_toml}",
               "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only", "--color", "never",
               "--ignore-user-config", "--ignore-rules", "--json", "-o", "last.txt"]
        for f in CODEX_DISABLE:
            cmd += ["--disable", f]
        cmd.append("-")
        env = dict(os.environ)
        if CODEX_PATH:
            env["PATH"] = CODEX_PATH + ":" + env.get("PATH", "")
        try:
            p = subprocess.run(cmd, cwd=work, input=prompts.SYSTEM_PROMPT + "\n\n" + prompt, capture_output=True,
                               text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return dict(raw=None, usage={}, error=f"timeout after {timeout}s", finish_reason=None, tools=[])
        tools, usage, tool_errors, errors, turns = [], {}, 0, [], 0
        for line in p.stdout.splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t, it = d.get("type"), d.get("item") or {}
            if t == "item.completed" and it.get("type") == "mcp_tool_call":
                tools.append(str(it.get("tool", "")).replace("mcp__camlog__", ""))
                tool_errors += it.get("status") == "failed"
            elif t == "turn.completed":
                usage, turns = d.get("usage") or {}, turns + 1
            elif t in ("error", "turn.failed"):
                errors.append(str(d.get("message") or d.get("error") or d)[:300])
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(p.stdout)
        raw = (work / "last.txt").read_text() if (work / "last.txt").is_file() else ""
        err = None
        if errors or p.returncode != 0 or not raw.strip():
            tail = " | ".join(errors) or (p.stderr or "")[-300:]
            err = f"codex exit {p.returncode}: {tail}"
        elif tool_errors:
            err = f"{tool_errors} tool call(s) failed"
        elif "view_frame" not in tools:
            err = "model answered without viewing a frame"
        return dict(raw=None if err else raw, usage=usage, error=err, finish_reason="completed" if not err else None,
                    tools=tools, turns=turns, cost=None)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_one(job: runner.Job, arm: str, a: argparse.Namespace) -> dict:
    t0 = time.time()
    prompt = user_text(job, arm)
    trace = None
    if a.traces:
        trace = Path(a.traces) / f"{job.model}__{arm}__{job.item['item_id']}__r{job.rotation}.jsonl"
    if a.backend == "openai":
        from camlog import toolloop
        call = toolloop.call_openai
        n = len(job.image_paths or [])
        prompt = prompts.build_user_text(job.item["task"], "zero_shot", job.options, None,
                                         job.frame_positions if n > 1 else None)
    else:
        call = call_codex if a.backend == "codex" else call_claude
    resp, attempt, force = None, 0, False
    while True:
        attempt += 1
        if a.guard and a.backend != "openai":
            usage_guard.wait_for_budget(a.backend, job.model, force)
        resp = call(prompt, job.image_paths or [], arm, job.model, job.effort, a.timeout, trace)
        if not resp["error"] or attempt > a.retries:
            break
        limited = any(m in resp["error"].lower() for m in LIMIT_MARKERS)
        force = limited                       # re-read usage now: the guard then sleeps until the reset
        wait = 60 if (limited and a.guard) else (a.limit_wait if limited else 20 * attempt)
        print(f"[retry {attempt}] {job.item['item_id']} {arm}: {resp['error'][:120]} -> sleep {wait}s", flush=True)
        time.sleep(wait)
    resp["attempts"] = attempt
    transport = {"codex": "codex-cli", "claude": "claude-code-cli", "openai": "openai-chat-tools"}[a.backend]
    resp["transport"] = transport
    params = {"backend": transport, "effort": job.effort, "arm": arm}
    rec = runner.make_record(job, a.run_tag, resp, params, round(time.time() - t0, 2), Path(a.data_root))
    rec["tier"] = f"{ {'codex': 'cx', 'claude': 'cc', 'openai': 'os'}[a.backend] }_{arm}"
    rec["request_hash"] = key_of(job, arm)
    rec["tool_calls"] = resp.get("tools")
    rec["turns"] = resp.get("turns")
    rec["cost_usd_equiv"] = resp.get("cost")
    return rec


BACKEND = "claude"


def key_of(job: runner.Job, arm: str) -> str:
    return runner.sha1_text("|".join([job.model, arm, job.item["item_id"], str(job.rotation), str(job.k),
                                      ",".join(job.options), job.image_sha1, str(job.effort),
                                      prompts.PROMPT_VERSION, "cc1", BACKEND]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--backend", default="claude", choices=["claude", "codex", "openai"],
                    help="openai = function-calling loop over an OpenAI-compatible endpoint (camlog.toolloop)")
    ap.add_argument("--no-guard", dest="guard", action="store_false", help="skip the usage guard")
    ap.add_argument("--arms", nargs="+", default=["view", "full"], choices=ARMS)
    ap.add_argument("--tasks", nargs="+", default=["curve", "curve_absent"])
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--frames", default="k3", choices=["single", "k3"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips")
    ap.add_argument("--item-ids", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--limit-wait", type=int, default=1800, help="sleep after a usage/rate-limit error")
    ap.add_argument("--run-tag", default=time.strftime("%Y%m%d"))
    ap.add_argument("--traces", help="directory for the raw session transcripts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    global BACKEND
    BACKEND = a.backend

    data_root = Path(a.data_root)
    items = runner.select_items(runner.load_items([Path(p) for p in a.annotations]), a.tasks, a.limit, a.item_ids)
    blank = collections.defaultdict(lambda: ("", False))
    jobs, warnings = runner.build_jobs(items, [a.model], ["zero_shot"], a.rotations, data_root, blank, blank,
                                       runner.clip_option_sets(items), False, frames_mode=a.frames,
                                       effort=a.effort)
    for w in warnings:
        print("WARNING", w)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        for line in out.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("error"):
                done.add(r.get("request_hash"))
    # interleave the arms question by question, so a run cut short still compares the arms on the same items
    todo = [(j, arm) for j in jobs for arm in a.arms if key_of(j, arm) not in done]
    print(f"{len(items)} items, {len(jobs)} jobs x {len(a.arms)} arms; {len(todo)} to run, "
          f"{len(jobs) * len(a.arms) - len(todo)} already done", flush=True)
    lock, n_ok, n_err, t0 = threading.Lock(), 0, 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex, out.open("a", encoding="utf-8") as f:
        futs = [ex.submit(run_one, j, arm, a) for j, arm in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += rec["error"] is None
                n_err += rec["error"] is not None
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} ok={n_ok} err={n_err} elapsed={time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
