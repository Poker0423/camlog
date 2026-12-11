"""camlog.usage_guard with fabricated usage readings: cap logic, the guard-off window, caching and waiting.

Every test redirects the cache, the status log and the usage reader into tmp_path, so nothing outside the test
directory is read or written and no CLI is queried.
"""
import json
import time

import pytest

from camlog import usage_guard

FAKE_USAGE_PY = '''
import json, os
def _count():
    p = os.environ["FAKE_USAGE_COUNT"]
    n = int(open(p).read()) + 1 if os.path.exists(p) else 1
    open(p, "w").write(str(n))
def claude_usage():
    _count()
    if os.environ.get("FAKE_USAGE_FAIL"):
        raise RuntimeError("claude not logged in")
    return {"session": {"used": 10, "resets": 1}, "week": {"used": 20, "resets": 2}}
def astra_usage():
    _count()
    return {"5h": {"used": 50, "resets": 3}, "week": {"used": 60, "resets": 4}}
'''


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    usage_py = tmp_path / "usage_now.py"
    usage_py.write_text(FAKE_USAGE_PY)
    monkeypatch.setattr(usage_guard, "USAGE_PY", str(usage_py))
    monkeypatch.setattr(usage_guard, "CACHE", tmp_path / "logs" / "usage_cache.json")
    monkeypatch.setattr(usage_guard, "STATUS", tmp_path / "STATUS.md")
    monkeypatch.setattr(usage_guard, "TTL", 180)
    monkeypatch.setattr(usage_guard, "CAPS", {"claude_session": 72, "claude_week": 50, "fable_week": 30, "codex": 98})
    # The live run-time caps file would override CAPS; point it at a file that does not exist (yet).
    monkeypatch.setattr(usage_guard, "CAPS_FILE", tmp_path / "caps.json")
    monkeypatch.setenv("FAKE_USAGE_COUNT", str(tmp_path / "count"))
    monkeypatch.delenv("CAMLOG_GUARD_OFF_UNTIL", raising=False)
    monkeypatch.delenv("FAKE_USAGE_FAIL", raising=False)
    return tmp_path


def win(used: float | None, resets: float | None = None) -> dict:
    return {"used": used, "resets": resets}


def test_claude_under_every_cap_is_not_blocked():
    assert usage_guard.blocked("claude", "claude-opus-5-5", {"session": win(71), "week": win(49)}) is None
    assert usage_guard.blocked("claude", "claude-opus-5-5", {"session": win(None), "week": None}) is None


def test_claude_session_cap_blocks_until_the_window_resets():
    resets = time.time() + 3600
    reason, resume = usage_guard.blocked("claude", "claude-opus-5-5", {"session": win(72, resets), "week": win(1)})
    assert reason == "claude session 72% >= cap 72%"
    assert resume == pytest.approx(resets + 120)


def test_unknown_reset_time_waits_half_an_hour():
    now = time.time()
    _, resume = usage_guard.blocked("claude", "claude-opus-5-5", {"session": win(10), "week": win(55)})
    assert now + 1800 + 120 - 5 <= resume <= time.time() + 1800 + 120


def test_fable_bucket_only_applies_to_fable_models():
    u = {"session": win(1), "week": win(1), "week_fable": win(35)}
    assert usage_guard.blocked("claude", "claude-opus-5-5", u) is None
    assert "week_fable" in usage_guard.blocked("claude", "claude-fable-5-2", u)[0]


def test_unreadable_usage_blocks_claude_but_not_codex():
    reason, resume = usage_guard.blocked("claude", "m", {"error": "timeout"})
    assert reason.startswith("usage unreadable") and resume > time.time() + 500
    assert usage_guard.blocked("codex", "m", {"error": "timeout"}) is None


def test_codex_caps_and_limit_reached_flag():
    assert usage_guard.blocked("codex", "gpt", {"5h": win(97), "week": win(97)}) is None
    assert "codex 5h 98%" in usage_guard.blocked("codex", "gpt", {"5h": win(98), "week": win(1)})[0]
    assert "limit_reached" in usage_guard.blocked("codex", "gpt", {"5h": win(1), "week": win(1),
                                                                    "limit_reached": True})[0]


def test_guard_off_window_lifts_claude_caps_to_99(monkeypatch):
    u = {"session": win(90), "week": win(80), "week_fable": win(70)}
    assert usage_guard.blocked("claude", "claude-fable-5-2", u) is not None
    monkeypatch.setenv("CAMLOG_GUARD_OFF_UNTIL", str(time.time() + 3600))
    assert usage_guard.blocked("claude", "claude-fable-5-2", u) is None
    assert usage_guard.blocked("claude", "m", {"session": win(99), "week": win(1)}) is not None   # really exhausted
    assert usage_guard.blocked("codex", "gpt", {"5h": win(98), "week": win(1)}) is not None       # codex unaffected
    monkeypatch.setenv("CAMLOG_GUARD_OFF_UNTIL", str(time.time() - 1))                           # window over
    assert usage_guard.blocked("claude", "claude-fable-5-2", u) is not None


def test_caps_file_overrides_defaults_and_is_reread_on_every_check():
    u = {"session": win(80), "week": win(1)}
    assert usage_guard.blocked("claude", "m", u) is not None                     # default session cap 72
    usage_guard.CAPS_FILE.write_text(json.dumps({"claude_session": 85}))
    assert usage_guard.blocked("claude", "m", u) is None
    usage_guard.CAPS_FILE.write_text(json.dumps({"claude_session": 75}))
    assert usage_guard.blocked("claude", "m", u)[0] == "claude session 80% >= cap 75%"


def test_caps_file_list_switches_caps_at_the_given_times():
    now = time.time()
    u = {"session": win(1), "week": win(60)}
    usage_guard.CAPS_FILE.write_text(json.dumps({"claude_week": [[now + 3600, 90], [None, 55]]}))
    assert usage_guard.blocked("claude", "m", u) is None                         # before the switch: 90
    usage_guard.CAPS_FILE.write_text(json.dumps({"claude_week": [[now - 1, 90], [None, 55]]}))
    assert usage_guard.blocked("claude", "m", u)[0] == "claude week 60% >= cap 55%"
    usage_guard.CAPS_FILE.write_text(json.dumps({"claude_week": [[now - 1, 90]]}))   # all expired: default 50
    assert usage_guard.blocked("claude", "m", u)[0] == "claude week 60% >= cap 50%"


def test_unreadable_caps_file_falls_back_to_defaults():
    usage_guard.CAPS_FILE.write_text("{not json")
    assert usage_guard.blocked("codex", "gpt", {"5h": win(98), "week": win(1)})[0] == "codex 5h 98% >= cap 98%"


def test_read_caches_across_calls_until_the_ttl_expires(isolated, monkeypatch):
    count = isolated / "count"
    assert usage_guard.read("claude")["session"]["used"] == 10
    assert usage_guard.read("claude")["week"]["used"] == 20 and count.read_text() == "1"   # served from cache
    assert usage_guard.read("codex")["5h"]["used"] == 50 and count.read_text() == "2"      # per backend
    usage_guard.read("claude", force=True)
    assert count.read_text() == "3"
    monkeypatch.setattr(usage_guard, "TTL", -1)
    usage_guard.read("claude")
    assert count.read_text() == "4"
    assert set(json.loads(usage_guard.CACHE.read_text())) == {"claude", "codex"}


def test_read_reports_reader_failures_as_an_error_entry(monkeypatch):
    monkeypatch.setenv("FAKE_USAGE_FAIL", "1")
    u = usage_guard.read("claude", force=True)
    assert "claude not logged in" in u["error"]
    assert usage_guard.blocked("claude", "m", u)[0].startswith("usage unreadable")


def test_wait_for_budget_pauses_logs_once_and_resumes(monkeypatch):
    capped, free = {"session": win(80, time.time() + 60), "week": win(1)}, {"session": win(1), "week": win(1)}
    readings = iter([capped, capped, free])
    forced, sleeps = [], []

    def fake_read(backend, force=False):
        forced.append(force)
        return next(readings)

    monkeypatch.setattr(usage_guard, "read", fake_read)
    monkeypatch.setattr(usage_guard.time, "sleep", sleeps.append)
    usage_guard.wait_for_budget("claude", "claude-opus-5-5")
    assert forced == [False, True, True] and len(sleeps) == 2
    assert all(60 <= s <= 1800 for s in sleeps)
    log = usage_guard.STATUS.read_text().splitlines()
    assert len(log) == 2 and "USAGE pause claude/claude-opus-5-5" in log[0] and "USAGE resume" in log[1]


def test_wait_for_budget_returns_at_once_when_free(monkeypatch):
    monkeypatch.setattr(usage_guard, "read", lambda b, force=False: {"session": win(1), "week": win(1)})
    monkeypatch.setattr(usage_guard.time, "sleep", lambda s: pytest.fail("must not sleep"))
    usage_guard.wait_for_budget("claude", "m")
    assert not usage_guard.STATUS.exists()


def test_note_never_raises(monkeypatch, isolated):
    monkeypatch.setattr(usage_guard, "STATUS", isolated)                         # a directory: open() fails
    usage_guard.note("hello")


def test_no_reader_configured_reads_as_an_error_so_claude_waits(monkeypatch):
    monkeypatch.setattr(usage_guard, "USAGE_PY", "")
    u = usage_guard.read("claude", force=True)
    assert "set CAMLOG_USAGE_PY" in u["error"]
    assert usage_guard.blocked("claude", "m", u)[0].startswith("usage unreadable")
    assert usage_guard.blocked("codex", "m", usage_guard.read("codex", force=True)) is None


def test_without_a_caps_file_the_environment_caps_apply(monkeypatch):
    monkeypatch.setattr(usage_guard, "CAPS_FILE", None)
    assert usage_guard.blocked("claude", "m", {"session": win(72), "week": win(1)})[0].endswith("cap 72%")


def test_note_goes_to_stderr_without_a_status_log(monkeypatch, capsys):
    monkeypatch.setattr(usage_guard, "STATUS", None)
    usage_guard.note("USAGE pause claude/m")
    assert "USAGE pause claude/m" in capsys.readouterr().err
