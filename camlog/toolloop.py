"""A function-calling agent loop over any OpenAI-compatible /chat/completions endpoint (vLLM, OpenAI, ...).

Meant for open-weight models behind an OpenAI-compatible server; no recorded result uses it yet. The same loop is
what the benchmark's reserved ``tools`` tier needs (draft: docs/upstream/tools_tier_pr.md).
The frames are attached inline as in the official ``zero_shot`` tier; the measurement tools of
``camlog.measure`` are offered as functions and executed in-process (they only ever see the frames of the
current question, addressed by number). Arms: view (no tools = the official zero_shot prompt), measure, full,
expert -- the same tool sets as ``camlog.mcp_server``.

Environment: CAMLOG_OPENAI_BASE (default http://127.0.0.1:8000/v1), CAMLOG_OPENAI_KEY (default "EMPTY"),
CAMLOG_CKPT (specialist checkpoint, expert arm), CAMLOG_THINKING (1 = let a hybrid model think; default 0).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from cameralogbench.eval import prompts

from camlog import measure

BASE = os.environ.get("CAMLOG_OPENAI_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
KEY = os.environ.get("CAMLOG_OPENAI_KEY", "EMPTY")
MAX_ROUNDS = int(os.environ.get("CAMLOG_MAX_TOOL_ROUNDS", "12"))
ARMS = ("view", "measure", "full", "expert")

_F = {"type": "integer", "description": "frame number, 1-based"}
_R = {k: {"type": "number", "description": d} for k, d in
      (("x", "left edge, fraction of width 0-1"), ("y", "top edge, fraction of height 0-1"),
       ("w", "width, fraction 0-1"), ("h", "height, fraction 0-1"))}


def _tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = {
    "frame_stats": (1, _tool("frame_stats", "Whole-frame measurements in 10-bit code values (0-1023): per-channel "
                    "percentiles, black floor, highlight maximum / clip plateau, luma histogram, levels of flat "
                    "neutral patches.", {"frame": _F}, ["frame"])),
    "sample_region": (1, _tool("sample_region", "Eyedropper: mean / spread of R, G, B code values (10-bit) inside a "
                      "rectangle given as fractions of the frame, origin top-left.", {"frame": _F, **_R},
                      ["frame", "x", "y", "w", "h"])),
    "find_patches": (1, _tool("find_patches", "Automatically found flat patches across the brightness range and the "
                     "most saturated patches, with region and mean R, G, B code values.", {"frame": _F}, ["frame"])),
    "curve_table": (2, _tool("curve_table", "Published key code values (10-bit) of every candidate Log curve: black, "
                    "18 % grey, 90 % white, clip, code values per stop.", {}, [])),
    "candidate_check": (2, _tool("candidate_check", "Decode the frame with every candidate curve's published formula "
                        "and report physical consistency (shadows below black, negative light, colours outside "
                        "the spectral locus, implied exposure); lists curves that are ruled out.", {"frame": _F},
                        ["frame"])),
    "decode_region": (2, _tool("decode_region", "Decode the mean colour of a rectangle to scene-linear light with one "
                      "candidate curve id (e.g. sony_slog3); gives its level in stops relative to 18 % grey.",
                      {"frame": _F, **_R, "curve": {"type": "string"}}, ["frame", "x", "y", "w", "h", "curve"])),
    "specialist_model": (3, _tool("specialist_model", "A small classifier trained ONLY on synthetic renders of the "
                         "published formulas (never saw real footage). Returns its top class probabilities for the "
                         "clip and each frame. A hint to cross-check, not an oracle.", {}, [])),
}

_HINT = {
    "measure": "You can call measurement tools on these frames (frame_stats, sample_region, find_patches). Measure "
               "code values instead of estimating them by eye.",
    "full": "You can call measurement tools on these frames (frame_stats, sample_region, find_patches) and tools "
            "built on the vendors' published formulas (curve_table, candidate_check, decode_region). Measure code "
            "values instead of estimating them by eye.",
}
_HINT["expert"] = _HINT["full"] + (" A specialist_model tool (a classifier trained on synthetic renders only) is "
                                   "also available as a hint to cross-check.")


def tool_specs(arm: str) -> list[dict]:
    level = ARMS.index(arm)
    return [spec for need, spec in TOOLS.values() if need <= level]


def run_tool(name: str, args: dict, frames: list[str], arm: str) -> str:
    level = ARMS.index(arm)
    if name not in TOOLS or TOOLS[name][0] > level:
        return json.dumps({"error": f"no tool named {name}"})
    try:
        if name == "curve_table":
            out = measure.curve_table()
        elif name == "specialist_model":
            out = measure.specialist(tuple(frames), os.environ["CAMLOG_CKPT"])
        else:
            k = int(args.get("frame", 0))
            if not 1 <= k <= len(frames):
                return json.dumps({"error": f"frame must be between 1 and {len(frames)}"})
            p = frames[k - 1]
            box = [float(args.get(c, 0)) for c in ("x", "y", "w", "h")]
            out = {"frame_stats": lambda: measure.frame_stats(p), "find_patches": lambda: measure.patches(p),
                   "candidate_check": lambda: measure.candidate_check(p),
                   "sample_region": lambda: measure.sample_region(p, *box),
                   "decode_region": lambda: measure.decode_region(p, *box, str(args.get("curve", "")))}[name]()
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"bad arguments: {e}"})
    except Exception as e:  # noqa: BLE001 - never leak paths
        return json.dumps({"error": f"measurement failed ({type(e).__name__})"})
    return json.dumps(out, separators=(",", ":"))


def _post(payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call_openai(user_text: str, frames: list[Path], arm: str, model: str, effort: str | None, timeout: int,
                trace_path: Path | None) -> dict:
    """-> dict(raw, usage, error, finish_reason, tools, turns) like the CLI backends."""
    frames = [str(Path(p).resolve()) for p in frames]
    content = [{"type": "image_url", "image_url": {"url": "data:image/webp;base64," +
                base64.b64encode(Path(p).read_bytes()).decode()}} for p in frames]
    text = user_text if arm == "view" else _HINT[arm] + "\n\n" + user_text
    content.append({"type": "text", "text": text})
    msgs = [{"role": "system", "content": prompts.SYSTEM_PROMPT}, {"role": "user", "content": content}]
    specs = tool_specs(arm) if arm != "view" else []
    base = {"model": model, "max_tokens": 4096, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": os.environ.get("CAMLOG_THINKING", "0") == "1"}}
    used, usage, t_end = [], {"prompt_tokens": 0, "completion_tokens": 0}, time.time() + timeout
    trace = []
    try:
        for rnd in range(MAX_ROUNDS + 1):
            payload = dict(base, messages=msgs)
            if specs:
                payload["tools"] = specs
                payload["tool_choice"] = "auto" if rnd < MAX_ROUNDS else "none"
            r = _post(payload, max(30, int(t_end - time.time())))
            for k in usage:
                usage[k] += (r.get("usage") or {}).get(k, 0)
            msg = r["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            trace.append({"round": rnd, "content": msg.get("content"), "tool_calls": calls})
            if not calls:
                raw = msg.get("content") or ""
                return dict(raw=raw or None, usage=usage, error=None if raw else "empty answer",
                            finish_reason=r["choices"][0].get("finish_reason"), tools=used, turns=rnd + 1)
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except ValueError:
                    args = {}
                used.append(name)
                res = run_tool(name, args if isinstance(args, dict) else {}, frames, arm)
                trace[-1].setdefault("results", []).append(res[:2000])
                msgs.append({"role": "tool", "tool_call_id": c.get("id", name), "content": res})
        return dict(raw=None, usage=usage, error="no final answer", finish_reason=None, tools=used, turns=MAX_ROUNDS)
    except urllib.error.HTTPError as e:
        return dict(raw=None, usage=usage, error=f"http {e.code}: {e.read()[:300]!r}", finish_reason=None, tools=used)
    except Exception as e:  # noqa: BLE001
        return dict(raw=None, usage=usage, error=f"request failed: {e!r}"[:300], finish_reason=None, tools=used)
    finally:
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in trace))
