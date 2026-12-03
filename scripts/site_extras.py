"""Write the two project-page inputs that do not come from ``camlog.analysis``: curve samples and agent traces.

``scripts/build_site.py`` turns ``docs/stats``, ``docs/tables`` and these two files into ``docs/site/data.json``.
It runs with PyYAML alone (the Pages workflow installs nothing else), so whatever needs the official formulas or
the recorded traces is generated here, once, and committed:

* ``docs/stats/site_curves.json``: every Log curve's 10-bit code value against scene exposure (stops from 18 %
  grey), sampled from the official formulas (``cameralogbench.curves.encode``, the formulas camlog renders its
  training data with), plus each curve's black / grey / clip code values and display name. Reproducible anywhere
  ``cameralogbench`` is installed; ``--check`` compares it.
* ``docs/stats/site_traces.json``: text excerpts of four recorded Claude Opus 5.5 tool-call transcripts from the
  test slice. The cases are not picked here: they are the first case of four categories of the seeded error
  gallery (``docs/stats/error_gallery.json``, written by ``scripts/error_gallery.py``). Only text leaves the
  traces: tool names and arguments, trimmed text tool outputs, the agent's written answer. Frames returned by
  ``view_frame`` (CameraLogBench, CC BY-NC 4.0) are replaced by a note. The traces (about 5 GB) exist only on
  the machine that ran the agents, so this part is skipped, keeping the committed file, when they are absent.

Usage:
    python scripts/site_extras.py --runs runs      # rewrite both files (default: $CAMLOG_RUNS or ./runs)
    python scripts/site_extras.py --check          # exit 1 if site_curves.json is stale
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "docs" / "stats"
CURVES_OUT = STATS / "site_curves.json"
TRACES_OUT = STATS / "site_traces.json"
DEFAULT_RUNS = os.environ.get("CAMLOG_RUNS", "runs")

STOPS = [s / 4 for s in range(-32, 33)]  # -8 .. +8 stops around 18 % grey, quarter-stop steps
# Curves drawn by default on the page: the six with the most test clips plus D-Log M (no Log black level).
SHOWN = ["sony_slog3", "arri_logc3", "arri_logc4", "red_log3g10", "canon_clog3", "dji_dlogm"]
# Gallery categories shown in the trace viewer, in page order; the first case of each is used.
TRACE_CATEGORIES = {
    "slog3_prior": "Measurement tools, no evidence: the S-Log3 default",
    "notlog_dlogm": "Graded footage read as D-Log M",
    "expert_win": "The agent beats the specialist it consulted",
    "override": "The agent overrides a correct specialist",
}
FRAME_NOTE = "[frame image returned to the model; not shown here (CameraLogBench frames are CC BY-NC 4.0)]"
DOC_KEYS = ("explanation", "scale", "region_format")  # constant help texts of the MCP tools
MACHINE_PATH = re.compile(r"(/mnt/|/home/|/root/|/tmp/|[A-Z]:\\)")


def _gallery_module() -> ModuleType:
    """``scripts/error_gallery.py`` (record loader, curve display names, text trimming), imported by path."""
    spec = importlib.util.spec_from_file_location("error_gallery", ROOT / "scripts" / "error_gallery.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- curves
def curve_samples() -> dict[str, Any]:
    """Code value (10-bit, rounded to 0.1) per curve at each exposure in ``STOPS``, held at the curve's clip."""
    from cameralogbench import curves, taxonomy

    eg = _gallery_module()
    out: dict[str, Any] = {"source": "cameralogbench.curves.encode (official formulas); scripts/site_extras.py",
                           "stops": STOPS, "shown": SHOWN, "curves": {}}
    for cid in taxonomy.OPTION_SET_CURVE_EXT2:
        if cid in (taxonomy.NOT_LOG, taxonomy.UNDETERMINED):
            continue
        row = curves.expected_table_row(cid)
        clip_lin = row.get("clip_linear") or math.inf
        code = [round(min(float(curves.encode(cid, min(0.18 * 2 ** s, clip_lin))) * 1023, 1023.0), 1)
                for s in STOPS]
        out["curves"][cid] = {"name": eg.SHORT[cid], "label": taxonomy.option_label(cid), "code": code,
                              "black": row["black"], "grey18": row["grey18"], "clip": row["clip"]}
    out["names"] = {k: v for k, v in eg.SHORT.items() if k is not None}
    return out


# ---------------------------------------------------------------- traces
def _result_text(tool: str, content: Any, eg: ModuleType) -> str:
    """A tool result as one trimmed text line.

    Image blocks become ``FRAME_NOTE``; the specialist's and the formula check's results get the error gallery's
    one-line summaries; other JSON results lose their documentation strings (``DOC_KEYS``) and are shown compactly.
    """
    blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
    if any(b.get("type") == "image" for b in blocks):
        return FRAME_NOTE
    d = eg._tool_result(content)
    if tool in ("specialist_model", "candidate_check"):
        note = eg._tool_note(tool, d)
        if note:
            return note.split(" → ", 1)[1]
    if tool == "frame_stats" and d is not None and "percentiles" in d:  # luma first: what the agent reads off
        d = {"luma": d["percentiles"].get("Y"), "black_floor": d.get("black_floor"), "highlights": d.get("highlights")}
    if d is not None:
        return eg.trim(json.dumps({k: v for k, v in d.items() if k not in DOC_KEYS}, separators=(", ", ": ")), 300)
    return eg.trim(" ".join(b.get("text", "") for b in blocks), 300)


def trace_steps(path: Path, eg: ModuleType) -> list[dict[str, str]]:
    """The tool calls of one trace, in order, each with its trimmed result; the final answer is added separately."""
    steps: list[dict[str, str]] = []
    by_id: dict[str, dict[str, str]] = {}
    for line in path.read_text().splitlines():
        msg = json.loads(line).get("message") or {}
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if b.get("type") == "tool_use":
                args = ", ".join(f"{k}={v}" for k, v in (b.get("input") or {}).items())
                step = {"tool": b["name"].rsplit("__", 1)[-1], "args": args, "result": ""}
                by_id[b["id"]] = step
                steps.append(step)
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in by_id:
                step = by_id[b["tool_use_id"]]
                step["result"] = _result_text(step["tool"], b.get("content"), eg)
    return steps


def trace_cases(runs: Path) -> list[dict[str, Any]] | None:
    """The four trace-viewer cases, or None when the recorded traces are not on this machine."""
    traces = runs / "test" / "traces_opus_med"
    records = runs / "test" / "test__opus_med.jsonl"
    if not traces.is_dir() or not records.is_file():
        return None
    eg = _gallery_module()
    gallery = json.loads((STATS / "error_gallery.json").read_text())["gallery"]
    calls = {(c["clip"], c["arm"], c["rot"], c["task"]): c for c in eg.load_calls(records)}
    cases = []
    for cat, title in TRACE_CATEGORIES.items():
        g = next(g for g in gallery if g["category"] == cat)
        c = calls[(g["clip"], g["arm"], g["rot"], g["task"])]
        steps = trace_steps(eg.trace_path(traces, c), eg)
        case = {
            "category": cat, "title": title, "clip": c["clip"], "arm": c["arm"], "rotation": c["rot"],
            "gold": c["gold"], "pred": c["pred"], "correct": bool(eg.correct(c)),
            "specialist": g["answers"].get("camera_both"), "steps": steps,
            "answer": eg.trim(c["open_answer"], 400), "evidence": [eg.trim(e, 260) for e in c["evidence"][:4]],
            "n_evidence": len(c["evidence"]),
        }
        leak = MACHINE_PATH.search(json.dumps(case))
        if leak:
            raise ValueError(f"{c['item']}: machine path in a trace excerpt near {leak.group(0)!r}")
        cases.append(case)
    return cases


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path(DEFAULT_RUNS),
                    help="experiment outputs with test/traces_opus_med (default: $CAMLOG_RUNS or %(default)s)")
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/stats/site_curves.json is out of date")
    args = ap.parse_args(argv)

    curves_text = _dump(curve_samples())
    if args.check:
        if not CURVES_OUT.is_file() or CURVES_OUT.read_text() != curves_text:
            print(f"{CURVES_OUT}: out of date, run python scripts/site_extras.py", file=sys.stderr)
            return 1
        return 0
    CURVES_OUT.write_text(curves_text)
    cases = trace_cases(args.runs)
    if cases is None:
        print(f"no traces under {args.runs}/test: kept {TRACES_OUT.name}")
    else:
        TRACES_OUT.write_text(_dump({"source": "runs/test/traces_opus_med via docs/stats/error_gallery.json "
                                               "(first case per category); scripts/site_extras.py",
                                     "model": "claude-opus-5-5", "effort": "medium", "cases": cases}))
    print(f"wrote {CURVES_OUT.relative_to(ROOT)}" + ("" if cases is None else f", {TRACES_OUT.relative_to(ROOT)}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
