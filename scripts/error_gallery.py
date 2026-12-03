"""Qualitative error analysis of the recorded agent runs: a failure-mode taxonomy with counts, and a case gallery.

Reads the recorded agent records (``runs/test/test__opus_med.jsonl``, ``runs/agent/dev__*.jsonl``, restored with
``make agent-results``), the specialist's and the formula baseline's predictions on the same clips, and, when
present, the per-call traces (``runs/test/traces_opus_med``; not shipped, about 5 GB). It writes
``docs/error_analysis.md`` and a JSON file with every count.

* **Counts** come only from the records and the prediction files, so they are reproducible from the shipped
  ``results/agent/`` files and agree with ``camlog.analysis`` (``docs/stats/test.md``).
* **Gallery** cases are picked from the same records with a fixed seed, stratified by gold curve, so the
  selection does not depend on the traces either. The traces only add the tool calls with their arguments and
  two tool outputs (the specialist's top 3 and the formula check's ruled-out curves) to each case.
* **Text only.** No frame, image or pixel data from CameraLogBench (CC BY-NC 4.0) is read or written; each case
  quotes the clip id, its gold label and a trimmed quote of the agent's written answer.

    python scripts/error_gallery.py --runs runs --out docs/error_analysis.md --json runs/analysis/error_gallery.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from cameralogbench import curves

ARMS = ("view", "measure", "full", "expert")
ARM_LABEL = {"view": "frames only", "measure": "measurement tools", "full": "measurement tools",
             "expert": "tools + specialist"}
SHORT = {"apple_log": "Apple Log", "apple_log2": "Apple Log 2", "arri_logc3": "LogC3", "arri_logc4": "LogC4",
         "bmd_film_gen5": "BMD Film 5", "canon_clog2": "C-Log2", "canon_clog3": "C-Log3", "dji_dlog": "D-Log",
         "dji_dlogm": "D-Log M", "fuji_flog2": "F-Log2", "fuji_flog2c": "F-Log2 C", "kine_log3": "Kine Log3",
         "nikon_nlog": "N-Log", "red_log3g10": "Log3G10", "sony_slog3": "S-Log3", "not_log": "not Log",
         "undetermined": "undetermined", None: "(no answer)"}
PRIOR = "sony_slog3"      # the curve Opus defaults to without evidence (docs/findings_test.md, finding 4)
NOTLOG_TRAP = "dji_dlogm"  # the curve graded footage is most often mistaken for (finding 6)

# Uncertainty phrases in the agent's written answer. Fixed once from reading a few traces, before any count was
# made, and not tuned afterwards; matching is case-insensitive over `open_answer` + `evidence`.
HEDGE = re.compile(
    r"low confidence|low-confidence|uncertain|not certain|tentative|ambiguous|best guess|inconclusive|"
    r"not conclusive|moderate confidence|only moderate|weak(?:ly)?\b|"
    r"cannot (?:be sure|confirm|tell|distinguish|separate|rule out)|can't (?:tell|distinguish)|"
    r"hard to (?:tell|distinguish|separate)", re.I)

# Primary failure modes: the rules of `mode` are disjoint, so every wrong call gets exactly one and counts add up.
MODES = {
    "log_slog3_prior": "Log clip answered S-Log3 (wrong brand): the no-evidence default",
    "log_sibling": "Log clip answered the right brand's other curve (D-Log / D-Log M, Apple Log / Log 2, ...)",
    "log_called_notlog": "Log clip answered not Log",
    "log_undetermined": "Log clip answered undetermined (the true curve was among the options)",
    "log_other_brand": "Log clip answered another brand's curve (not S-Log3)",
    "notlog_as_dlogm": "graded (not-Log) clip answered D-Log M",
    "notlog_as_other": "graded (not-Log) clip answered another Log curve or undetermined",
}
ABSENT_MODES = {
    "absent_sibling": "the removed curve's sibling (same brand)",
    "absent_slog3": "S-Log3",
    "absent_dlogm": "D-Log M",
    "absent_notlog": "not Log",
    "absent_other": "another curve",
    "absent_abstained": "undetermined (correct)",
}
SPEC_REL = {
    "beat_wrong_specialist": "agent right, specialist wrong (expert-arm win)",
    "overrode_right_specialist": "specialist right, agent overrode it",
    "followed_wrong_specialist": "agent repeated the specialist's wrong answer",
    "both_wrong_differ": "both wrong, different answers",
    "agree_right": "both right",
}
CATEGORIES = {   # gallery category -> (title, number of cases)
    "slog3_prior": ("S-Log3 prior errors", 3),
    "notlog_dlogm": ("Graded not-Log footage answered D-Log M", 2),
    "expert_win": ("Expert arm right where the specialist was wrong", 2),
    "override": ("Specialist right, agent overrode it", 3),
    "abstain": ("Should have abstained: true curve removed, uncertainty written down, answer given anyway", 2),
}


def family(cid: str | None) -> str:
    """Brand of a curve id ('dji_dlogm' -> 'dji'); not_log / undetermined / None are their own family."""
    if cid is None or cid in ("not_log", "undetermined"):
        return str(cid)
    return cid.split("_")[0]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- loading
def load_calls(path: Path) -> list[dict]:
    """One flat dict per recorded agent call (curve and curve_absent), with the written answer kept as text.

    For a curve_absent call, ``true`` is the clip's real curve (the gold of its curve twin); it is not among
    the options, so the correct answer is ``undetermined``.
    """
    recs = [r for r in _jsonl(path) if not r.get("dry_run")]
    curve_gold = {r["clip_id"]: r["gold"]["primary"] for r in recs if r["task"] == "curve"}
    out = []
    for r in recs:
        parsed = r.get("parsed") or {}
        out.append(dict(
            model=r["model"], arm=r["tier"].split("_", 1)[1], clip=r["clip_id"], item=r["item_id"], task=r["task"],
            rot=r.get("rotation", 0), gold=r["gold"]["primary"], accept=list(r["accept_ids"]),
            true=curve_gold.get(r["clip_id"]) if r["task"] == "curve_absent" else r["gold"]["primary"],
            pred=r.get("choice_id"), tools=list(r.get("tool_calls") or []),
            open_answer=str(parsed.get("open_answer") or ""), evidence=[str(e) for e in parsed.get("evidence") or []]))
    return out


def load_preds(path: Path) -> dict[str, dict]:
    """clip -> {'pred', 'probs'} from a specialist preds file or the formula baseline's records."""
    out = {}
    for r in _jsonl(path):
        if r.get("task", "curve") != "curve":
            continue
        out[r["clip_id"]] = dict(pred=r.get("pred", r.get("choice_id")), probs=r.get("probs"))
    return out


def system(c: dict) -> str:
    return f"{c['model']}:{c['arm']}"


# ---------------------------------------------------------------- classification
def correct(c: dict) -> bool:
    return c["pred"] in c["accept"]


def hedged(c: dict) -> bool:
    """True if the agent's written answer contains an uncertainty phrase (``HEDGE``)."""
    return bool(HEDGE.search(c["open_answer"] + " " + " ".join(c["evidence"])))


def mode(c: dict) -> str | None:
    """Primary failure mode of a wrong curve-task call (None if it is right or not a curve-task call)."""
    if c["task"] != "curve" or correct(c):
        return None
    p, g = c["pred"], c["gold"]
    if g == "not_log":
        return "notlog_as_dlogm" if p == NOTLOG_TRAP else "notlog_as_other"
    if p == "not_log":
        return "log_called_notlog"
    if p == "undetermined":
        return "log_undetermined"
    if family(p) == family(g):
        return "log_sibling"
    return "log_slog3_prior" if p == PRIOR else "log_other_brand"


def absent_mode(c: dict) -> str:
    """What a curve_absent call answered when the clip's true curve was not an option."""
    p = c["pred"]
    if p == "undetermined":
        return "absent_abstained"
    if p == "not_log":
        return "absent_notlog"
    if family(p) == family(c["true"]):
        return "absent_sibling"
    return {PRIOR: "absent_slog3", NOTLOG_TRAP: "absent_dlogm"}.get(p, "absent_other")


def spec_relation(c: dict, spec_pred: str | None) -> str:
    """How an expert-arm call relates to the specialist checkpoint it was offered."""
    a, s = correct(c), spec_pred in c["accept"]
    if a and not s:
        return "beat_wrong_specialist"
    if s and not a:
        return "overrode_right_specialist"
    if a:
        return "agree_right"
    return "followed_wrong_specialist" if c["pred"] == spec_pred else "both_wrong_differ"


# ---------------------------------------------------------------- counts over a whole slice
def _sorted_systems(calls: list[dict]) -> list[str]:
    return sorted({system(c) for c in calls}, key=lambda s: (s.split(":")[0], ARMS.index(s.split(":")[1])))


def count_slice(calls: list[dict], spec: dict[str, dict]) -> dict:
    """All taxonomy counts of one slice, per system ('model:arm'). Units are calls (2 option orders per clip)."""
    out = {}
    for name in _sorted_systems(calls):
        cs = [c for c in calls if system(c) == name]
        cur = [c for c in cs if c["task"] == "curve"]
        log = [c for c in cur if c["gold"] != "not_log"]
        neg = [c for c in cur if c["gold"] == "not_log"]
        absent = [c for c in cs if c["task"] == "curve_absent"]
        s = dict(n_curve=len(cur), n_log=len(log), n_notlog=len(neg), n_absent=len(absent),
                 n_wrong=sum(not correct(c) for c in cur),
                 modes={m: sum(mode(c) == m for c in cur) for m in MODES},
                 absent={m: sum(absent_mode(c) == m for c in absent) for m in ABSENT_MODES},
                 absent_top=Counter(c["pred"] for c in absent).most_common(3),
                 sibling_pairs=Counter(f"{c['gold']}>{c['pred']}" for c in cur
                                       if mode(c) == "log_sibling").most_common(4))
        hedge = {}
        for task, group in (("log", log), ("notlog", neg), ("absent", absent)):
            h = [c for c in group if hedged(c)]
            nh = [c for c in group if not hedged(c)]
            hedge[task] = dict(n=len(group), hedged=len(h),
                               acc_hedged=_mean([correct(c) for c in h]), acc_plain=_mean([correct(c) for c in nh]))
        s["hedge"] = hedge
        by_clip = defaultdict(set)
        for c in cur:
            by_clip[c["clip"]].add(c["pred"])
        s["order_flip_clips"] = sum(len(v) > 1 for v in by_clip.values())
        s["n_clips"] = len(by_clip)
        if name.endswith(":expert") and spec:
            rel = {}
            for part, group in (("log", log), ("notlog", neg)):
                rows = [spec_relation(c, spec[c["clip"]]["pred"]) for c in group if c["clip"] in spec]
                rel[part] = {k: rows.count(k) for k in SPEC_REL}
            overrides = Counter(c["pred"] for c in log
                                if c["clip"] in spec and spec_relation(c, spec[c["clip"]]["pred"])
                                == "overrode_right_specialist")
            rel["override_answers"] = overrides.most_common(4)
            # absent probe: the agent answered exactly the specialist's top curve (from the curve question's preds)
            rel["absent_followed"] = sum(c["pred"] == spec.get(c["clip"], {}).get("pred") for c in absent)
            s["specialist"] = rel
        if spec:
            # post-hoc rule "if the specialist answers not Log, answer not Log": calls it would fix / break
            said = [c for c in cur if spec.get(c["clip"], {}).get("pred") == "not_log"]
            s["veto"] = dict(fixes=sum(c["gold"] == "not_log" and not correct(c) for c in said),
                             breaks=sum(c["gold"] != "not_log" and correct(c) for c in said),
                             notlog_errors=sum(c["gold"] == "not_log" and not correct(c) for c in cur))
        out[name] = s
    return out


def _mean(xs: list) -> float | None:
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- gallery selection
def candidates(calls: list[dict], spec: dict[str, dict]) -> dict[str, list[dict]]:
    """Calls that qualify for each gallery category (Opus arms of the given slice)."""
    cur = [c for c in calls if c["task"] == "curve"]
    return {
        "slog3_prior": [c for c in cur if c["arm"] in ("view", "full", "measure") and mode(c) == "log_slog3_prior"],
        "notlog_dlogm": [c for c in cur if mode(c) == "notlog_as_dlogm"],
        "expert_win": [c for c in cur if c["arm"] == "expert" and c["gold"] != "not_log" and c["clip"] in spec
                       and spec_relation(c, spec[c["clip"]]["pred"]) == "beat_wrong_specialist"],
        "override": [c for c in cur if c["arm"] == "expert" and c["clip"] in spec
                     and spec_relation(c, spec[c["clip"]]["pred"]) == "overrode_right_specialist"],
        "abstain": [c for c in calls if c["task"] == "curve_absent" and c["arm"] == "expert" and hedged(c)],
    }


def pick(cands: dict[str, list[dict]], seed: int) -> list[tuple[str, dict]]:
    """Choose ``CATEGORIES[k][1]`` calls per category: seeded, one gold curve at a time, no clip twice.

    Stratifying by gold curve (the true curve for curve_absent calls) keeps one frequent curve from filling a
    category; when there are fewer gold curves than slots, the round goes around again.
    """
    rng = random.Random(seed)
    used: set[str] = set()
    out = []
    for cat, (_, k) in CATEGORIES.items():
        groups = defaultdict(list)
        for c in sorted(cands.get(cat, []), key=lambda c: (c["clip"], c["arm"], c["rot"])):
            groups[c["true"]].append(c)
        order = sorted(groups)
        rng.shuffle(order)
        got = 0
        while got < k and any(c["clip"] not in used for g in order for c in groups[g]):
            for g in order:
                free = [c for c in groups[g] if c["clip"] not in used]
                if not free or got == k:
                    continue
                c = rng.choice(free)
                used.add(c["clip"])
                out.append((cat, c))
                got += 1
    return out


# ---------------------------------------------------------------- traces (optional decoration)
def trace_path(traces: Path, c: dict) -> Path:
    return traces / f"{c['model']}__{c['arm']}__{c['item']}__r{c['rot']}.jsonl"


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in args.items())


def read_trace(path: Path) -> dict | None:
    """Tool calls (name + arguments) and two text tool outputs of one call's trace; None if there is no trace.

    ``notes`` are display lines for the specialist's top 3 and the formula check's ruled-out curves;
    ``survivors`` holds, per ``candidate_check`` call, the Log curves it did not rule out. Image blocks returned
    by ``view_frame`` are skipped: only text leaves this function.
    """
    if not path.is_file():
        return None
    names, calls, notes, survivors = {}, [], [], []
    for line in path.read_text().splitlines():
        msg = json.loads(line).get("message") or {}
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if b.get("type") == "tool_use":
                name = b["name"].rsplit("__", 1)[-1]
                names[b["id"]] = name
                calls.append(f"{name}({_fmt_args(b.get('input') or {})})")
            elif b.get("type") == "tool_result" and names.get(b.get("tool_use_id")) in ("specialist_model",
                                                                                         "candidate_check"):
                d = _tool_result(b.get("content"))
                note = _tool_note(names[b["tool_use_id"]], d)
                if note:
                    notes.append(note)
                if names[b["tool_use_id"]] == "candidate_check" and d and "candidates" in d:
                    survivors.append(sorted(set(d["candidates"]) - set(d.get("ruled_out") or [])))
    return dict(calls=calls, notes=notes, survivors=survivors)


def _tool_result(content) -> dict | None:
    """The JSON payload of an MCP tool result (text blocks only), or None if it is not one."""
    texts = [x.get("text", "") for x in content if x.get("type") == "text"] if isinstance(content, list) else [content]
    try:
        d = json.loads(json.loads(texts[0])["result"])
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _tool_note(name: str, d: dict | None) -> str | None:
    if d is None:
        return None
    if name == "specialist_model":
        top = sorted(d.get("clip", {}).items(), key=lambda kv: -kv[1])[:3]
        return "specialist_model → " + ", ".join(f"{SHORT.get(k, k)} {v:.2f}" for k, v in top)
    ruled = d.get("ruled_out")
    if ruled is None:
        return None
    return "candidate_check → ruled out: " + (", ".join(SHORT.get(k, k) for k in ruled) or "none")


def black_levels() -> dict[str, float]:
    """10-bit code value of zero light for every Log curve, from the official formulas (``cameralogbench``)."""
    return {cid: round(float(curves.encode(cid, 0.0)) * 1023, 2) for cid in SHORT
            if cid not in (None, "not_log", "undetermined")}


SIBLINGS = (("apple_log", "apple_log2"), ("fuji_flog2", "fuji_flog2c"), ("dji_dlog", "dji_dlogm"))


def shared_transfer() -> dict[str, bool]:
    """Per sibling pair, whether the official formulas give the same code values (so only gamut differs)."""
    x = np.linspace(-0.01, 16.0, 16011)                            # linear light, black to far above clip
    return {f"{a}|{b}": bool(np.allclose(curves.encode(a, x), curves.encode(b, x), rtol=0, atol=1e-9))
            for a, b in SIBLINGS}


def funnel(calls: list[dict], traces: Path) -> dict:
    """How often the formula check left D-Log M as the only Log curve on graded (not-Log) footage, per arm.

    D-Log M has a black level near 0 (10-bit), every other curve near 95 or higher, so on display-referred
    footage with true blacks ``candidate_check`` rules out everything but D-Log M; it has no not-Log candidate.
    Needs the traces (the records keep only tool names).
    """
    out = {}
    for arm in ("full", "expert"):
        neg = [c for c in calls if c["task"] == "curve" and c["arm"] == arm and c["gold"] == "not_log"]
        checked = only = only_dlogm = 0
        for c in neg:
            t = read_trace(trace_path(traces, c))
            if not t or not t["survivors"]:
                continue
            checked += 1
            if any(sv == [NOTLOG_TRAP] for sv in t["survivors"]):
                only += 1
                only_dlogm += c["pred"] == NOTLOG_TRAP
        out[arm] = dict(n_notlog=len(neg), checked=checked, only_dlogm_left=only, answered_dlogm=only_dlogm,
                        dlogm_total=sum(c["pred"] == NOTLOG_TRAP for c in neg))
    return out


# ---------------------------------------------------------------- rendering
def trim(text: str, n: int = 240) -> str:
    """One line, at most ``n`` characters (cut at a word boundary, with an ellipsis)."""
    t = " ".join(text.split()).replace("|", "/")
    return t if len(t) <= n else t[: t.rfind(" ", 0, n)].rstrip(",;:") + " …"


def quote(c: dict) -> list[str]:
    """The agent's own answer (trimmed) and the one evidence line that best explains it.

    Preferred evidence line: one that both names the chosen curve and hedges, then one that names it, then one
    that hedges, else the first.
    """
    name = SHORT.get(c["pred"], str(c["pred"])).lower()
    ev = c["evidence"]
    ranked = sorted(range(len(ev)), key=lambda i: (-(name in ev[i].lower()) - bool(HEDGE.search(ev[i])), i))
    lines = [trim(c["open_answer"], 220)] if c["open_answer"] else []
    if ev:
        lines.append(trim(ev[ranked[0]], 260))
    return lines


def _pct(n: int, d: int) -> str:
    return f"{n} ({n / d:.0%})" if d else "-"


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _arm_cols(counts: dict) -> list[str]:
    return [n for n in counts]


def render(res: dict) -> str:
    T, D = res["test"]["counts"], res["dev"]["counts"]
    tv, tf, te = (T.get(f"claude-opus-5-5:{a}") for a in ("view", "full", "expert"))
    L = ["# Error analysis of the LLM agents (text only)", "",
         "Generated by `scripts/error_gallery.py` from the recorded runs; do not edit by hand. Every count below is "
         "computed by the script over the whole slice from "
         f"`{res['inputs']['test_records']}` (held-out test, Claude Opus 5.5, medium effort; "
         f"{tv['n_clips']} clips × 2 option orders per arm) and, as a replication, "
         f"`{res['inputs']['dev_records']}` (dev split). The specialist is the seed-0 checkpoint the expert arm "
         "was offered (`camera_both`). Units are calls unless a row says clips; a clip has two calls per arm "
         "(two option orders). JSON with every number: `docs/stats/error_gallery.json`.", "",
         "No frames or images are included: CameraLogBench is CC BY-NC 4.0 and its media are not redistributed. "
         f"The gallery quotes the clip id and gold label of {len(res['gallery'])} clips (CameraLogBench, "
         "MediaStormBench, arXiv 2611.32172, CC BY-NC 4.0) and short trimmed quotes of the agent's written answer.",
         "", "## Failure modes on the curve question", "",
         "Each wrong call gets exactly one primary mode (the rules are disjoint), so a column adds up to the "
         "arm's errors. Share = of that arm's Log calls (Log modes) or not-Log calls (not-Log "
         "modes).", ""]
    cols = _arm_cols(T)
    L += ["| mode | " + " | ".join(f"test {n.split(':')[1]}" for n in cols) + " |", "|---|" + "---|" * len(cols)]
    for m, desc in MODES.items():
        den = "n_notlog" if m.startswith("notlog") else "n_log"
        L.append(f"| {desc} | " + " | ".join(_pct(T[n]["modes"][m], T[n][den]) for n in cols) + " |")
    L.append("| **all errors** (of all curve calls) | "
             + " | ".join(_pct(T[n]["n_wrong"], T[n]["n_curve"]) for n in cols) + " |")
    L.append("| clips whose two option orders got different answers | "
             + " | ".join(_pct(T[n]["order_flip_clips"], T[n]["n_clips"]) for n in cols) + " |")
    dcols = _arm_cols(D)
    L += ["", "Replication on the dev split (same definitions):", "",
          "| mode | " + " | ".join(f"dev {n.replace('claude-opus-5-5', 'opus').replace('gpt-6.2-sol', 'sol')}"
                                   for n in dcols) + " |", "|---|" + "---|" * len(dcols)]
    for m, desc in MODES.items():
        den = "n_notlog" if m.startswith("notlog") else "n_log"
        L.append(f"| {desc} | " + " | ".join(_pct(D[n]["modes"][m], D[n][den]) for n in dcols) + " |")
    L.append("| **all errors** (of all curve calls) | "
             + " | ".join(_pct(D[n]["n_wrong"], D[n]["n_curve"]) for n in dcols) + " |")

    sp = te["specialist"]
    n_log_e = sum(sp["log"].values())
    L += ["", "## The expert arm and the specialist it was offered (test)", "",
          "| relation | Log calls | not-Log calls |", "|---|---|---|"]
    for k, desc in SPEC_REL.items():
        L.append(f"| {desc} | {_pct(sp['log'][k], n_log_e)} | {_pct(sp['notlog'][k], sum(sp['notlog'].values()))} |")
    L += ["", "When the agent overrode a right specialist on a Log clip, it answered: "
          + ", ".join(f"{SHORT.get(p, p)} {n}" for p, n in sp["override_answers"]) + "."]

    L += ["", "## Abstention probe (test): the true curve is removed, the right answer is undetermined", "",
          "| answer | " + " | ".join(f"test {n.split(':')[1]}" for n in cols) + " |", "|---|" + "---|" * len(cols)]
    for m, desc in ABSENT_MODES.items():
        L.append(f"| {desc} | " + " | ".join(_pct(T[n]["absent"][m], T[n]["n_absent"]) for n in cols) + " |")

    top = {n: ", ".join(f"{SHORT.get(p, p)} {k}" for p, k in T[n]["absent_top"]) for n in cols}
    L += ["", "Most common answers on the probe: " + "; ".join(f"{n.split(':')[1]}: {t}" for n, t in top.items()) + "."]

    F = res.get("funnel")
    blk = res["black_10bit"]
    others = min(v for k, v in blk.items() if k != NOTLOG_TRAP)
    if F:
        L += ["", "## Why graded footage becomes D-Log M: the formula check (test, from the traces)", "",
              "`candidate_check` decodes a frame with every Log curve and rules out, among other tests, a curve "
              "whose black level sits above the frame's averaged shadows. In the published formulas D-Log M's "
              "black is code value "
              f"{blk[NOTLOG_TRAP]:.1f} (10-bit); every other curve's is {others:.1f} or higher, and the tool has no "
              "not-Log candidate. On display-referred footage with true blacks it can therefore leave D-Log M as "
              "the only survivor.", "",
              "| arm | not-Log calls | called candidate_check | a check left only D-Log M | of those, answered D-Log M "
              "| all D-Log M answers |", "|---|---|---|---|---|---|"]
        for arm, f in F.items():
            L.append(f"| {arm} | {f['n_notlog']} | {f['checked']} | {_pct(f['only_dlogm_left'], f['checked'])} | "
                     f"{_pct(f['answered_dlogm'], f['only_dlogm_left'])} | {f['dlogm_total']} |")

    L += ["", "## Written uncertainty vs accuracy (test)", "",
          "`hedged` = the answer text contains an uncertainty phrase (fixed list in the script, written before "
          "counting and not tuned). Accuracy of hedged vs plain answers:", "",
          "| arm | Log calls hedged | acc hedged | acc plain | not-Log calls hedged | absent-probe calls hedged |",
          "|---|---|---|---|---|---|"]
    for n in cols:
        h = T[n]["hedge"]
        L.append(f"| {n.split(':')[1]} | {_pct(h['log']['hedged'], h['log']['n'])} | {_f(h['log']['acc_hedged'])} | "
                 f"{_f(h['log']['acc_plain'])} | {_pct(h['notlog']['hedged'], h['notlog']['n'])} | "
                 f"{_pct(h['absent']['hedged'], h['absent']['n'])} |")
    dh = D["claude-opus-5-5:expert"]["hedge"]["log"]
    L += ["", f"Dev, expert arm: {_pct(dh['hedged'], dh['n'])} of Log calls hedged, accuracy {_f(dh['acc_hedged'])} "
          f"hedged vs {_f(dh['acc_plain'])} plain."]

    L += ["", "## Taxonomy, in words", "",
          f"1. **Prior answer (S-Log3).** Without evidence that separates the curves, Opus answers S-Log3: "
          f"{_pct(tv['modes']['log_slog3_prior'], tv['n_log'])} of Log calls with frames only and "
          f"{_pct(tf['modes']['log_slog3_prior'], tf['n_log'])} with measurement tools, against "
          f"{_pct(te['modes']['log_slog3_prior'], te['n_log'])} once the specialist is a tool. In the gallery "
          "quotes the agent cites a black floor near 95 and a mid-grey near 420 (10-bit), values that several "
          "curves share, and then names S-Log3.",
          f"2. **Graded footage read as D-Log M.** With measurement tools "
          f"{_pct(tf['modes']['notlog_as_dlogm'], tf['n_notlog'])} of not-Log calls become D-Log M (frames "
          f"only {_pct(tv['modes']['notlog_as_dlogm'], tv['n_notlog'])}, with the specialist "
          f"{_pct(te['modes']['notlog_as_dlogm'], te['n_notlog'])})."
          + (f" The formula check sets this up: in the full arm, a check left D-Log M as the only Log curve in "
             f"{_pct(F['full']['only_dlogm_left'], F['full']['checked'])} of the not-Log calls that ran it, and "
             f"{F['full']['answered_dlogm']} of the arm's {F['full']['dlogm_total']} D-Log M answers on not-Log "
             "clips followed such a check. The agent reads \"the only Log curve not ruled out\" as \"the "
             "curve\" in "
             f"{_pct(F['full']['answered_dlogm'], F['full']['only_dlogm_left'])} of those calls." if F else ""),
          f"3. **Sibling curves.** The right brand with the wrong curve: "
          f"{_pct(te['modes']['log_sibling'], te['n_log'])} of the expert arm's Log calls (most frequent: "
          + ", ".join(f"{SHORT[g]} → {SHORT[q]} {k}" for g, q, k in
                      ((*pair.split('>'), k) for pair, k in te["sibling_pairs"]))
          + "). " + " and ".join(" / ".join(SHORT[k] for k in pair.split("|")) for pair, same
                                   in res["shared_transfer"].items() if same)
          + " share one transfer curve in the published formulas and differ only in gamut, so only colour can "
          "separate them, and three frames without a chart rarely pin colour down. "
          + " and ".join(" / ".join(SHORT[k] for k in pair.split("|")) for pair, same
                         in res["shared_transfer"].items() if not same)
          + f" are different curves (black {blk['dji_dlog']:.1f} vs {blk[NOTLOG_TRAP]:.1f}), so that confusion is "
          "not a gamut problem; its cause is not established here.",
          f"4. **Override and follow.** On Log clips the expert arm overrode a right specialist "
          f"{sp['log']['overrode_right_specialist']} times and beat a wrong one "
          f"{sp['log']['beat_wrong_specialist']} times; it repeated a wrong specialist answer "
          f"{sp['log']['followed_wrong_specialist']} times. Repeating the specialist's wrong answer is "
          f"{_pct(sp['log']['followed_wrong_specialist'] + sp['notlog']['followed_wrong_specialist'], te['n_wrong'])}"
          " of the expert arm's errors: its own measurements rarely move it off a wrong specialist answer.",
          f"5. **No abstention.** When the true curve is not an option, the expert arm answers undetermined in "
          f"{_pct(te['absent']['absent_abstained'], te['n_absent'])} of calls, although "
          f"{_pct(te['hedge']['absent']['hedged'], te['hedge']['absent']['n'])} of those answers say in words "
          f"that the call is uncertain. In {_pct(sp['absent_followed'], te['n_absent'])} of the calls it gives "
          "the specialist's top curve (where the specialist was right, its top curve is the removed one and "
          "cannot be chosen); most common answers: "
          f"{', '.join(f'{SHORT.get(p, p)} {k}' for p, k in te['absent_top'])}; the removed curve's sibling "
          f"takes {_pct(te['absent']['absent_sibling'], te['n_absent'])}.",
          f"6. **Order sensitivity.** Between the two option orders the answer changes on "
          f"{_pct(tv['order_flip_clips'], tv['n_clips'])} (frames only), "
          f"{_pct(tf['order_flip_clips'], tf['n_clips'])} (tools) and "
          f"{_pct(te['order_flip_clips'], te['n_clips'])} (tools + specialist) of clips."]

    L += ["", "## Gallery", "",
          f"{len(res['gallery'])} cases from the test slice, picked by the script (seed {res['seed']}, stratified "
          "by gold curve, no clip twice). For each: the answers of every arm in both option orders, the "
          "specialist's three seeds and the formula baseline on the curve question, then the featured call's "
          "tool calls and a trimmed quote of its written answer."
          + ("" if res["traces"] else " (Traces were not available: tool names only.)"), ""]
    for i, g in enumerate(res["gallery"], 1):
        c = g["call"]
        gold = (f"undetermined (true curve {SHORT[c['true']]} removed from the options)"
                if c["task"] == "curve_absent" else SHORT.get(c["gold"], c["gold"]))
        L += [f"### {i}. {CATEGORIES[g['category']][0]}: clip {c['clip']}", "",
              f"Gold: **{gold}**. Featured call: {c['arm']} arm ({ARM_LABEL[c['arm']]}), option order {c['rot']}, "
              f"answered **{SHORT.get(c['pred'], c['pred'])}**.", "",
              "| " + " | ".join(g["answers"]) + " |", "|" + "---|" * len(g["answers"]),
              "| " + " | ".join(g["answers"].values()) + " |", ""]
        L.append("- Tool calls: " + ("; ".join(g["trace"]["calls"]) if g["trace"]
                                     else ", ".join(c["tools"]) or "none"))
        for note in (g["trace"] or {}).get("notes", []):
            L.append(f"- {note}")
        L += [f"> {q}" if j == 0 else f">\n> {q}" for j, q in enumerate(quote(c))]
        L.append("")

    hl = te["hedge"]["log"]
    L += ["## Ideas for fixes", "",
          f"1. **Abstain from the agent's own words** (no new LLM runs). Hedged expert answers on Log clips are "
          f"right {_f(hl['acc_hedged'])} of the time vs {_f(hl['acc_plain'])} for plain ones, and "
          f"{_pct(te['hedge']['absent']['hedged'], te['hedge']['absent']['n'])} of absent-probe answers hedge. "
          "Mapping a hedged answer to undetermined is a selective-prediction rule that can be scored on the "
          f"recorded outputs, but it would also withhold {_pct(hl['hedged'], hl['n'])} of the Log answers, so "
          "the phrase list (or a confidence score) has to be calibrated on real_dev only, as `camlog.selective` "
          "does for the specialist.",
          "2. **Let the specialist veto on not Log** (no new LLM runs). Rule: if the specialist answers not Log, "
          "answer not Log. Scored on the recorded test calls, it would fix / break: "
          + "; ".join(f"{n.split(':')[1]} {T[n]['veto']['fixes']} of {T[n]['veto']['notlog_errors']} not-Log "
                      f"errors / {T[n]['veto']['breaks']} right Log answers" for n in cols)
          + ". The fix counts are an upper bound on what the rule does on new data; choose it on real_dev first.",
          "3. **Give `candidate_check` a not-Log candidate** (needs new LLM runs). A display-referred decode "
          "(Rec.709 / sRGB) as one more candidate, and a note that passing only D-Log M's test is also what "
          "graded footage does, would remove the funnel above; its effect on the full arm can only be measured "
          "by re-running it.",
          "4. **Sibling-pair tie-breakers** (no LLM runs; retrain the specialist). A dedicated head or pairwise "
          "classifier for D-Log / D-Log M, Apple Log / Apple Log 2 and F-Log2 / F-Log2 C, trained on renders "
          "that differ only in that pair's gamut and offset, targets mode 3 and, through the follow rate, "
          "the expert arm.",
          "5. **Prompt for evidence before the prior, with an abstention criterion** (needs new LLM runs). Tell "
          "the agent that S-Log3 and D-Log M are its most frequent wrong answers, define when to answer "
          "undetermined (e.g. no candidate ruled out and a low specialist probability), and allow overriding "
          "the specialist only with a cited measurement that rules its answer out.",
          "", "Limitations: one model at one effort level on the test slice; the hedge list is a heuristic; "
          "the traces are not published (only the record files are), so the tool arguments in the gallery "
          "cannot be regenerated from the shipped `results/agent/` files (the counts and the case selection can)."]
    return "\n".join(L) + "\n"


def gallery_rows(picks: list[tuple[str, dict]], calls: list[dict], spec_runs: dict[str, dict[str, dict]],
                 formula: dict[str, dict], traces: Path | None) -> list[dict]:
    """Per picked case: answers of every arm / seed / baseline on the case's question, plus trace details."""
    index = {(c["model"], c["arm"], c["clip"], c["task"], c["rot"]): c["pred"] for c in calls}
    rows = []
    for cat, c in picks:
        answers = {}
        for arm in ARMS:
            for rot in (0, 1):
                key = (c["model"], arm, c["clip"], c["task"], rot)
                if key in index:
                    answers[f"{arm} {rot}"] = SHORT.get(index[key], index[key])
        if c["task"] == "curve":
            for name, preds in spec_runs.items():
                if c["clip"] in preds:
                    answers[name] = SHORT.get(preds[c["clip"]]["pred"], preds[c["clip"]]["pred"])
            if c["clip"] in formula:
                answers["formula"] = SHORT.get(formula[c["clip"]]["pred"], formula[c["clip"]]["pred"])
        rows.append(dict(category=cat, call=c, answers=answers,
                         trace=read_trace(trace_path(traces, c)) if traces else None))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="experiment outputs root (make RUNS=...)")
    ap.add_argument("--test-records", default="test/test__opus_med.jsonl")
    ap.add_argument("--test-traces", default="test/traces_opus_med", help="optional; tool arguments for the gallery")
    ap.add_argument("--dev-records", nargs="+", default=["agent/dev__opus_med.jsonl"],
                    help="replication slice (dev__sol_med is left out by default: a partial run)")
    ap.add_argument("--specialist", nargs="+", default=["model/camera_both", "model/camera_both_s1",
                                                        "model/camera_both_s2"],
                    help="run dirs with preds_real_{test,dev}.jsonl; the first is the one the expert arm used")
    ap.add_argument("--formula", default="test/test__formula.jsonl")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", type=Path, default=Path("docs/error_analysis.md"))
    ap.add_argument("--json", type=Path, nargs="+",
                    help="JSON outputs (default: <runs>/analysis/error_gallery.json and docs/stats/error_gallery.json)")
    a = ap.parse_args(argv)
    R = a.runs
    a.json = a.json or [R / "analysis" / "error_gallery.json", Path("docs/stats/error_gallery.json")]
    test = load_calls(R / a.test_records)
    dev = [c for p in a.dev_records for c in load_calls(R / p)]
    spec_test = {Path(d).name: load_preds(R / d / "preds_real_test.jsonl") for d in a.specialist}
    spec_dev = load_preds(R / a.specialist[0] / "preds_real_dev.jsonl")
    seed0 = spec_test[Path(a.specialist[0]).name]
    formula = load_preds(R / a.formula)
    traces = R / a.test_traces
    traces = traces if traces.is_dir() else None
    picks = pick(candidates(test, seed0), a.seed)
    res = dict(seed=a.seed, traces=traces is not None, black_10bit=black_levels(), shared_transfer=shared_transfer(),
               inputs=dict(test_records=f"runs/{a.test_records}", dev_records=", ".join(f"runs/{p}"
                                                                                         for p in a.dev_records)),
               test=dict(counts=count_slice(test, seed0)), dev=dict(counts=count_slice(dev, spec_dev)),
               gallery=gallery_rows(picks, test, spec_test, formula, traces),
               funnel=funnel(test, traces) if traces else None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(res))
    slim = {k: v for k, v in res.items() if k != "gallery"}
    slim["gallery"] = [dict(category=g["category"], clip=g["call"]["clip"], task=g["call"]["task"],
                            arm=g["call"]["arm"], rot=g["call"]["rot"], answers=g["answers"]) for g in res["gallery"]]
    for p in a.json:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(slim, indent=1) + "\n")
    print(f"wrote {a.out} and {', '.join(map(str, a.json))}")


if __name__ == "__main__":
    main()
