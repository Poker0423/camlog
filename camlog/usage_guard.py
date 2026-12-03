"""Subscription-usage guard for unattended agent runs on Claude Code and Codex logins.

Before every model call the agent runner asks ``wait_for_budget(backend, model)``. It reads the plan usage
without spending quota through an external reader script (``CAMLOG_USAGE_PY``; none ships with camlog), caches it
for a few minutes, and blocks while a cap is reached, until that window resets. Runs that do not need the guard
pass ``--no-guard`` to ``camlog.agent_cli``.

The reader is a Python file loaded by path that defines ``claude_usage()`` and ``astra_usage()`` (the Codex
login). Each returns a dict of windows ``{"used": percent, "resets": unix time}``: ``session`` and ``week`` (and
``week_fable``) for Claude, ``5h`` and ``week`` (and an optional ``limit_reached`` flag) for Codex. For Claude,
``claude -p /usage`` gives these numbers; for Codex, the app-server rate-limit endpoint does.

Caps (environment variables, percent of the window):
  CAMLOG_CLAUDE_SESSION_CAP  default 72   (keeps about a quarter of the 5-hour session for interactive use;
                                           3 points margin because several workers spend between two checks)
  CAMLOG_CLAUDE_WEEK_CAP     default 50   (all-models weekly)
  CAMLOG_FABLE_WEEK_CAP      default 30   (Fable weekly bucket)
  CAMLOG_CODEX_CAP           default 98   (5-hour and weekly windows)
CAMLOG_CAPS_FILE (JSON, re-read on every check) overrides these caps at run time without restarting long runs;
a value may be a list [[until_epoch, cap], ..., [null, cap]] to switch caps at given times.
If usage cannot be read (including when no reader is configured), Claude calls wait (fail safe) and Codex calls
proceed (their own limit errors stop them).

CAMLOG_GUARD_OFF_UNTIL=<unix time>: until then the Claude caps are lifted to 99 % (for a window in which the
plan may be used up); a window that is really exhausted is still waited out instead of failing every call.

Paths (environment variables):
  CAMLOG_USAGE_PY     the usage reader script (required for the guard to let Claude calls through)
  CAMLOG_USAGE_CACHE  JSON cache of the last reading, shared by all workers (default:
                      ~/.cache/camlog/usage_cache.json)
  CAMLOG_STATUS       a progress log that pauses are appended to (default: none, pauses go to stderr)
  CAMLOG_CAPS_FILE    the run-time caps file above (default: none)
  CAMLOG_USAGE_TTL    seconds a cached reading stays valid (default 180)
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import sys
import time
from pathlib import Path


def _env_path(name: str) -> Path | None:
    """The path in environment variable ``name``, or None if it is unset or empty."""
    value = os.environ.get(name, "")
    return Path(value) if value else None


USAGE_PY = os.environ.get("CAMLOG_USAGE_PY", "")
CACHE = _env_path("CAMLOG_USAGE_CACHE") or Path.home() / ".cache" / "camlog" / "usage_cache.json"
STATUS = _env_path("CAMLOG_STATUS")
TTL = int(os.environ.get("CAMLOG_USAGE_TTL", "180"))
CAPS = {"claude_session": int(os.environ.get("CAMLOG_CLAUDE_SESSION_CAP", "72")),
        "claude_week": int(os.environ.get("CAMLOG_CLAUDE_WEEK_CAP", "50")),
        "fable_week": int(os.environ.get("CAMLOG_FABLE_WEEK_CAP", "30")),
        "codex": int(os.environ.get("CAMLOG_CODEX_CAP", "98"))}
CAPS_FILE = _env_path("CAMLOG_CAPS_FILE")


def _cap(name: str) -> int:
    """Cap for ``name``: the run-time caps file (re-read on every check) wins over the environment defaults.
    A list value [[until_epoch, cap], ..., [null, cap]] switches caps at given times (e.g. at a weekly reset)."""
    try:
        v = json.loads(CAPS_FILE.read_text()).get(name) if CAPS_FILE else None
    except (OSError, ValueError):
        v = None
    if isinstance(v, list):
        now = time.time()
        v = next((c for until, c in v if until is None or now < until), None)
    return int(v) if v is not None else CAPS[name]


def _module():
    if not USAGE_PY:
        raise RuntimeError("no usage reader: set CAMLOG_USAGE_PY, or run with --no-guard")
    spec = importlib.util.spec_from_file_location("usage_now", USAGE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(backend: str, force: bool = False) -> dict:
    """Usage of one backend ('claude' or 'codex'), cached for TTL seconds across processes."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(str(CACHE) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cache = json.loads(CACHE.read_text()) if CACHE.is_file() else {}
        ent = cache.get(backend)
        if force or not ent or time.time() - ent["t"] > TTL:
            try:
                mod = _module()
                data = mod.claude_usage() if backend == "claude" else mod.astra_usage()
            except Exception as e:  # noqa: BLE001
                data = {"error": repr(e)[:200]}
            ent = {"t": time.time(), "data": data}
            cache[backend] = ent
            CACHE.write_text(json.dumps(cache))
        return ent["data"]


def blocked(backend: str, model: str, u: dict) -> tuple[str, float] | None:
    """-> (reason, resume epoch) if a cap is reached, else None."""
    now = time.time()
    if "error" in u:
        return (f"usage unreadable: {u['error'][:80]}", now + 600) if backend == "claude" else None
    checks = []
    off = now < float(os.environ.get("CAMLOG_GUARD_OFF_UNTIL", "0") or 0)
    if backend == "claude":
        checks.append(("session", u.get("session"), 99 if off else _cap("claude_session")))
        checks.append(("week", u.get("week"), 99 if off else _cap("claude_week")))
        if "fable" in model:
            checks.append(("week_fable", u.get("week_fable"), 99 if off else _cap("fable_week")))
    else:
        checks.append(("5h", u.get("5h"), _cap("codex")))
        checks.append(("week", u.get("week"), _cap("codex")))
        lr = u.get("limit_reached")
        if lr:
            checks.append(("limit_reached", {"used": 100, "resets": None}, 0))
    for name, w, cap in checks:
        if w and w.get("used") is not None and w["used"] >= cap:
            resets = w.get("resets") or now + 1800
            return f"{backend} {name} {w['used']}% >= cap {cap}%", max(resets + 120, now + 300)
    return None


def note(msg: str) -> None:
    """Append ``msg`` to the progress log ``STATUS`` (stderr if none is set); never raises."""
    line = f"- {time.strftime('%m-%d %H:%M')} {msg}\n"
    if STATUS is None:
        sys.stderr.write(line)
        return
    try:
        with STATUS.open("a") as f:
            f.write(line)
    except OSError:
        pass


def wait_for_budget(backend: str, model: str, force: bool = False) -> None:
    """Block until the backend's usage is under every cap. Logs each pause once (see :func:`note`)."""
    announced = None
    while True:
        b = blocked(backend, model, read(backend, force))
        force = False
        if b is None:
            if announced:
                note(f"USAGE resume {backend}/{model} (was: {announced})")
            return
        reason, resume = b
        if announced != reason:
            nxt = time.strftime('%m-%d %H:%M', time.localtime(resume))
            note(f"USAGE pause {backend}/{model}: {reason}; next check {nxt}")
            announced = reason
        time.sleep(max(60, min(resume - time.time(), 1800)))
        force = True


if __name__ == "__main__":
    for be in ("claude", "codex"):
        u = read(be, force=True)
        print(be, json.dumps(u), "blocked:", blocked(be, "claude-opus-5-5" if be == "claude" else "gpt-6.2-astra", u))
