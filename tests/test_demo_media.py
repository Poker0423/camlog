"""The recorded demo (docs/demo/) still shows the current numbers, stays short and stays small.

``scripts/record_demo.py`` fills every benchmark number in the video's captions from docs/stats (through
docs/numbers.yml) and writes them, with their keys, into ``docs/demo/demo_manifest.json``. These tests re-resolve
those keys against the current statistics, so a regenerated table fails here until the video is re-recorded
(``make demo-media``). They also check the caption helper on its own and the length and size limits that
docs/demo/SCRIPT.md promises. No browser, ffmpeg or checkpoint is needed.
"""
from __future__ import annotations

import html
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"
MANIFEST = DEMO / "demo_manifest.json"
MAX_VIDEO_S = 150.0                  # scripts/record_demo.py MAX_SECONDS
MAX_CUT_S = 180.0                    # the narrated cut of docs/demo/SCRIPT.md: video + terminal.gif + end card
TERMINAL_S = 18.1                    # terminal.gif, as reported by scripts/record_terminal.py
MP4_MAX_BYTES = 10 * 1024 * 1024     # scripts/record_demo.py MP4_MAX_BYTES
GIF_MAX_BYTES = 8 * 1024 * 1024      # scripts/record_demo.py GIF_MAX_BYTES


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)     # record_demo's dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


@pytest.fixture(scope="module")
def site() -> ModuleType:
    return _script("build_site")


def _current(site: ModuleType, ref: str) -> str:
    """What a ``key:format`` placeholder gives with today's docs/stats, as plain text (the recorder's rule)."""
    key_map = yaml.safe_load((ROOT / "docs" / "numbers.yml").read_text())
    return html.unescape(site.render("{{num:" + ref + "}}", key_map, {}))


def test_quoted_numbers_match_the_current_stats(manifest: dict, site: ModuleType) -> None:
    quoted = [(s["caption"], ref, text) for s in manifest["shots"] for ref, text in s.get("numbers", {}).items()]
    assert len(quoted) >= 8, "the results part of the video should quote the headline numbers"
    stale = [(ref, text, _current(site, ref)) for _, ref, text in quoted if _current(site, ref) != text]
    assert not stale, f"re-record the demo (make demo-media); (key, in video, now): {stale}"
    for caption, _, text in quoted:
        assert text in caption


def test_video_covers_both_tracks_and_both_models(manifest: dict) -> None:
    keys = {ref.split(":")[0] for s in manifest["shots"] for ref in s.get("numbers", {})}
    assert {"acc_specialist", "acc_opus_expert", "acc_sol_expert", "r0_pair_sol_opus_expert"} <= keys


def test_transcript_caption_matches_the_recorded_trace(manifest: dict) -> None:
    cases = json.loads((ROOT / "docs" / "stats" / "site_traces.json").read_text())["cases"]
    case = next(c for c in cases if c["category"] == manifest["trace_case"])
    caption = next(s["caption"] for s in manifest["shots"] if s["caption"].startswith("Recorded Opus transcript"))
    assert case["specialist"] in caption and case["pred"] in caption
    assert ("correct" if case["correct"] else "wrong") in caption


def test_example_results_are_recorded(manifest: dict) -> None:
    for name, r in manifest["examples"].items():
        assert r["decision"].startswith("Decision: "), name
        assert len(r["top3"]) == 3 and all(0.0 <= p <= 1.0 for _, p in r["top3"]), name
        assert 0 <= r["ruled_out_curves"] <= r["curves_checked"], name


def test_length_and_size(manifest: dict) -> None:
    shots = manifest["shots"]
    assert shots[0]["start_s"] == 0.0
    assert all(a["end_s"] == b["start_s"] for a, b in zip(shots, shots[1:], strict=False))
    assert manifest["duration_s"] == shots[-1]["end_s"] <= MAX_VIDEO_S
    assert manifest["duration_s"] + TERMINAL_S + 10 <= MAX_CUT_S
    assert (DEMO / "demo.mp4").stat().st_size <= MP4_MAX_BYTES
    assert (DEMO / "demo.gif").stat().st_size < GIF_MAX_BYTES


def test_fill_resolves_and_rejects(site: ModuleType) -> None:
    rec = _script("record_demo")
    text, numbers = rec.fill("Opus {{num:acc_opus_expert:ci}}.")
    assert numbers == {"acc_opus_expert:ci": _current(site, "acc_opus_expert:ci")}
    assert text == f"Opus {numbers['acc_opus_expert:ci']}."
    with pytest.raises(KeyError):
        rec.fill("{{link:report_pdf}}")
    with pytest.raises(KeyError):
        rec.fill("{{num:no_such_key:est}}")
    if Path(rec.FONT).is_file():
        with pytest.raises(ValueError, match="px wide"):
            rec.fill("x" * 200)


def test_docs_quote_the_recorded_length(manifest: dict) -> None:
    d = manifest["duration_s"]
    mmss = f"{int(d // 60)}:{round(d % 60):02d}"
    for doc in ("README.md", "docs/cli.md", "scripts/site_template.html", "docs/demo/SCRIPT.md"):
        assert mmss in (ROOT / doc).read_text(), f"{doc} does not give the video length {mmss}"
    assert f"{d:.1f} s" in (DEMO / "SCRIPT.md").read_text()
