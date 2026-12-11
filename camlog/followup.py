"""Follow-up studies of the frozen systems: generalisation to other real subsets, Opus's reasoning effort and
its frame input.

All studies reuse recorded outputs only (no model call, no GPU) and the clip-level statistics of
``camlog.analysis``: every system is one score per clip, CIs resample clips, and comparisons are paired on clips.

    # (a) the benchmark's real_chart and reencode subsets: Opus arms vs the specialist seeds and the formula baseline;
    #     agent records at another effort than --effort-ref (here the high-effort expert arm) get their own block
    python -m camlog.followup generalisation --agent runs/extra/chart_reencode__opus_med.jsonl \\
        runs/extra/chart_reencode__opus_high.jsonl \\
        --annotations data/CameraLogBench/annotations/real_chart.jsonl data/CameraLogBench/annotations/reencode.jsonl \\
        --formula runs/baseline/real_chart__formula.jsonl runs/baseline/reencode__formula.jsonl \\
        --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \\
        --test-stats docs/stats/test.json --effort-stats docs/stats/effort_test.json --out docs/stats/generalisation

    # (b) reasoning effort on the test slice, paired on the same clips and option orders (+ per-call usage)
    python -m camlog.followup effort --run low=runs/test/test__opus_low.jsonl \\
        --run medium=runs/test/test__opus_med.jsonl --run high=runs/test/test__opus_high.jsonl \\
        --out docs/stats/effort_test

    # (b') what only the per-call traces hold (thinking tokens, model time, CLI version); traces are not shipped.
    #      --records splits off the traces of questions that never got a valid answer (the low-effort run)
    python -m camlog.followup traces --run low=runs/test/traces_opus_low --run medium=runs/test/traces_opus_med \\
        --run high=runs/test/traces_opus_high --records low=runs/test/test__opus_low.jsonl \\
        --out docs/stats/effort_traces

    # (c) frame input on the test slice: the middle frame only vs the default three frames, same effort
    python -m camlog.followup frames --run k3=runs/test/test__opus_med.jsonl \\
        --run single=runs/test/test__opus_med_single.jsonl --arms expert --out docs/stats/frames_test

    # figures
    python -m camlog.followup figures --generalisation docs/stats/generalisation.json \\
        --effort docs/stats/effort_test.json --out docs/figures

Each study writes ``<out>.json`` (all numbers) and ``<out>.md`` (tables).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from camlog import analysis

SEED = 20261201
# Paired tests of the generalisation study, Holm-adjusted within each subset.
GEN_PAIRS = [("opus:expert", "specialist:seeds"), ("opus:expert", "opus:full"), ("opus:full", "opus:view"),
             ("opus:full", "specialist:seeds"), ("specialist:seeds", "formula:formula"),
             ("opus:view", "formula:formula")]
GEN_SYSTEMS = ("formula:formula", "specialist:seeds", "opus:view", "opus:full", "opus:expert")
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")
FRAMES_ORDER = ("single", "k3")
# The record fields a paired comparison can vary (one at a time), with their levels in increasing order.
FACTORS = {"effort": EFFORT_ORDER, "frames_mode": FRAMES_ORDER}
FACTOR_WORD = {"effort": "effort", "frames_mode": "frame input"}
ARMS = ("view", "full", "expert")
LABEL = {"formula:formula": "Formula baseline", "specialist:seeds": "Specialist, mean of 3 seeds",
         "opus:view": "Opus, frames only", "opus:full": "Opus, + measurement tools",
         "opus:expert": "Opus, + tools + specialist"}
ARM_LABEL = {"view": "frames only", "full": "+ measurement tools", "expert": "+ tools + specialist"}


def label(name: str) -> str:
    """Display name of a system; ``opus@high:expert`` (an agent at a non-reference effort) adds the effort."""
    who, arm = name.split(":")
    if "@" in who:
        base, eff = who.split("@")
        return f"{LABEL.get(f'{base}:{arm}', f'{base}:{arm}')}, {eff} effort"
    return LABEL.get(name, name)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


pct = analysis.pct


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows)]


# ---------------------------------------------------------------- (a) generalisation
def load_items(paths: list[Path]) -> dict[str, dict]:
    """clip_id -> subset, variant, source scene and gold curve, from the benchmark's annotation files."""
    out = {}
    for p in paths:
        for r in _jsonl(p):
            if r["task"] != "curve":
                continue
            m = r.get("meta") or {}
            out[r["clip_id"]] = dict(subset=m.get("subset"), variant=m.get("variant"), scene=m.get("scene_source"),
                                     gold=r["gold"]["primary"])
    return out


def cluster_ci(x: np.ndarray, groups: list[str], B: int, rng: np.random.Generator) -> list[float]:
    """Mean of x and a 95 % percentile CI that resamples whole groups (source scenes), not clips.

    Clips re-encoded from the same frame are not independent; resampling scenes shows how much of the clip-level
    CI's precision is borrowed from that dependence. With few groups (reencode has six) the percentile interval is
    itself rough, so it is reported next to the clip CI, not instead of it.
    """
    ok = ~np.isnan(x)
    keys = sorted({g for g, k in zip(groups, ok, strict=True) if k})
    sums = np.array([np.nansum(x[[g == k for g in groups]]) for k in keys])
    cnts = np.array([sum(g == k and o for g, o in zip(groups, ok, strict=True)) for k in keys], float)
    idx = rng.integers(0, len(keys), (B, len(keys)))
    m = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return [float(np.nanmean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def majority(golds: list[str]) -> dict:
    """Always answering the subset's most frequent gold curve: its Log accuracy (a reference with no choice).

    ``curve`` is None when several curves share the top count (reencode re-encodes every scene with every curve),
    so no single curve is "the" majority and accuracy off the majority curve is undefined.
    """
    c = Counter(g for g in golds if g != "not_log")
    curve, n = c.most_common(1)[0]
    tied = [k for k, v in c.items() if v == n]
    return dict(curve=curve if len(tied) == 1 else None, acc=n / sum(c.values()), n_tied=len(tied))


def _subset_clips(items: dict[str, dict], subset: str) -> tuple[set[str], list[str], list[str] | None]:
    """The subset's clips, its Log clips (sorted) and their source scenes (None without two or more scenes)."""
    clips = {c for c, it in items.items() if it["subset"] == subset}
    log_clips = sorted(c for c in clips if items[c]["gold"] != "not_log")
    scenes = [items[c]["scene"] for c in log_clips]
    return clips, log_clips, scenes if all(scenes) and len(set(scenes)) > 1 else None


def _system_extras(s: dict, calls: list[dict], items: dict[str, dict], clips: set[str], log_clips: list[str],
                   maj: dict, scenes: list[str] | None, by_variant: bool, B: int, rng: np.random.Generator) -> None:
    """Add to one system's statistics ``s``: accuracy off the majority curve, the scene-cluster CI and the
    per-variant scores (what the subsets have and the test slice has not)."""
    sc = analysis.clip_scores(calls, log_clips)["correct"]
    if maj["curve"]:
        s["acc_off_majority"] = float(np.nanmean(sc[[items[c]["gold"] != maj["curve"] for c in log_clips]]))
    if scenes:
        s["log_acc_scene_ci"] = cluster_ci(sc, scenes, B, rng)
    if by_variant:
        var = defaultdict(list)
        for c in sorted(clips):
            var[items[c]["variant"]].append(c)
        s["by_variant"] = {}
        for v, cs in sorted(var.items()):
            x = analysis.clip_scores(calls, cs)
            gold_log = items[cs[0]]["gold"] != "not_log"
            vals = x["correct"] if gold_log else x["pred_notlog"]
            s["by_variant"][v] = dict(n=len(cs), metric="log_acc" if gold_log else "notlog_recall",
                                      value=float(np.nanmean(vals)))


def _pair_scene_cis(pairs: dict[str, dict], sub: dict[str, list[dict]], log_clips: list[str], scenes: list[str],
                    B: int, rng: np.random.Generator) -> None:
    """Add a scene-cluster CI to every paired difference."""
    for k, d in pairs.items():
        a, b = k.split(" - ")
        sa = analysis.clip_scores(sub[a], log_clips)["correct"]
        sb = analysis.clip_scores(sub[b], log_clips)["correct"]
        d["scene_ci"] = cluster_ci(sa - sb, scenes, B, rng)[1:]


def subset_stats(curve: dict[str, list[dict]], items: dict[str, dict], subset: str, B: int, seed: int,
                 by_variant: bool) -> dict:
    """One subset: camlog.analysis statistics + scene-cluster CIs, accuracy off the majority curve, variants."""
    clips, log_clips, scenes = _subset_clips(items, subset)
    sub = {k: [c for c in v if c["clip"] in clips] for k, v in curve.items()}
    sub = {k: v for k, v in sub.items() if v}
    pairs = [p for p in GEN_PAIRS if p[0] in sub and p[1] in sub]
    res = analysis.analyse(sub, {}, B, seed, pairs)
    maj = majority([items[c]["gold"] for c in clips])
    res["majority"] = maj
    res["n_log_off_majority"] = sum(items[c]["gold"] != maj["curve"] for c in log_clips) if maj["curve"] else None
    rng = np.random.default_rng(seed + 1)
    res["n_scenes"] = len(set(scenes)) if scenes else None
    for name, s in res["systems"].items():
        _system_extras(s, sub[name], items, clips, log_clips, maj, scenes, by_variant, B, rng)
    if scenes:
        _pair_scene_cis(res["pairs"], sub, log_clips, scenes, B, rng)
    return res


def other_effort_block(name: str, calls: list[dict], records: list[dict], curve: dict[str, list[dict]],
                       base_records: list[dict], items: dict[str, dict], subset: str, maj: dict, B: int, seed: int,
                       by_variant: bool, base_effort: str = "medium") -> dict | None:
    """An agent system run at a non-reference effort (``opus@high:expert``) on one subset.

    It is compared with the same arm at the reference effort and with the specialist seeds in a family of its own
    (Holm over these tests only), so the planned six tests of the subset keep their adjusted p-values. The clip
    bootstrap uses the same seed and clip set as the main analysis, so its CIs are directly comparable.
    """
    who, arm = name.split(":")
    base = f"{who.split('@')[0]}:{arm}"
    clips, log_clips, scenes = _subset_clips(items, subset)
    pool = {name: calls, base: curve.get(base, []),
            **{k: curve[k] for k in ("specialist:seeds", "specialist:camera_both") if k in curve}}
    sub = {k: [c for c in v if c["clip"] in clips] for k, v in pool.items()}
    sub = {k: v for k, v in sub.items() if v}
    if name not in sub:
        return None
    pairs = [(name, b) for b in (base, "specialist:seeds") if b in sub]
    res = analysis.analyse(sub, {}, B, seed, pairs)
    s = res["systems"][name]
    rng = np.random.default_rng(seed + 4)
    _system_extras(s, sub[name], items, clips, log_clips, maj, scenes, by_variant, B, rng)
    if scenes:
        _pair_scene_cis(res["pairs"], sub, log_clips, scenes, B, rng)
    recs = [r for r in records if r["clip_id"] in clips]
    brecs = [r for r in base_records if r["clip_id"] in clips and analysis.system_name(r) == base]
    out = dict(base=base, base_effort=base_effort, effort=who.split("@")[1], system=s, pairs=res["pairs"],
               tool_use=next(iter(tool_use(analysis.latest_records(recs)).values())))
    if base in sub:
        out["agreement"] = question_agreement(*_shared(_answered(sub[name]), _answered(sub[base])))
        out["ratios"] = {f: paired_ratio(_per_call(recs, f), _per_call(brecs, f), B, rng) for f in COST_FIELDS}
    return out


def tool_use(records: list[dict]) -> dict[str, dict]:
    """Per agent system: calls, mean tool calls per call, and per tool the mean count and the share of calls using it.

    Tells what the agent did differently on a subset (e.g. looking for colour-chart patches when there is a chart).
    """
    by = defaultdict(list)
    for r in records:
        by[analysis.system_name(r)].append(r.get("tool_calls") or [])
    return {n: dict(n_calls=len(ts), mean_tool_calls=float(np.mean([len(t) for t in ts])),
                    tools={k: dict(mean=sum(t.count(k) for t in ts) / len(ts), share=sum(k in t for t in ts) / len(ts))
                           for k in sorted({k for t in ts for k in t})})
            for n, ts in sorted(by.items(), key=lambda kv: analysis.sort_key(kv[0]))}


def generalisation(records: list[dict], formula: list[dict], specialist: dict[str, list[dict]],
                   items: dict[str, dict], B: int = 10000, seed: int = SEED, test_stats: dict | None = None,
                   by_variant: tuple[str, ...] = ("reencode",), effort_ref: str = "medium",
                   effort_stats: dict | None = None) -> dict:
    """Accuracy per subset and system with clip-bootstrap CIs, paired tests per subset, and the test slice's
    numbers for the same systems (``test_stats``: docs/stats/test.json) as the in-distribution reference.

    Agent records at ``effort_ref`` are the frozen protocol. Records at any other effort become systems of their
    own (``opus@high:expert``) with a separate block per subset (``other_efforts``, see ``other_effort_block``);
    ``effort_stats`` (docs/stats/effort_test.json) supplies their test-slice reference.
    """
    base_recs = [r for r in records if r.get("effort") == effort_ref]
    if records and not base_recs:
        raise SystemExit(f"no agent record at the reference effort {effort_ref!r}")
    curve, _ = analysis.agent_calls(base_recs)
    extra: dict[str, list[dict]] = {}
    extra_recs: dict[str, list[dict]] = {}
    for eff in sorted({r.get("effort") for r in records} - {effort_ref}, key=EFFORT_ORDER.index):
        recs = [r for r in records if r.get("effort") == eff]
        for name, calls in analysis.agent_calls(recs)[0].items():
            who, arm = name.split(":")
            extra[f"{who}@{eff}:{arm}"] = calls
            extra_recs[f"{who}@{eff}:{arm}"] = [r for r in recs if analysis.system_name(r) == name]
    if formula:
        curve["formula:formula"] = formula
    curve.update(specialist)
    frames = sorted({r.get("frames_mode") for r in records})
    subsets = sorted({it["subset"] for it in items.values()})
    out = dict(B=B, efforts=[effort_ref] if base_recs else [], other_efforts=sorted(extra), frames_modes=frames,
               subsets={})
    for s in subsets:
        st = out["subsets"][s] = subset_stats(curve, items, s, B, seed, s in by_variant)
        st["tool_use"] = tool_use([r for r in analysis.latest_records(base_recs)
                                   if items.get(r["clip_id"], {}).get("subset") == s])
        blocks = {n: other_effort_block(n, calls, extra_recs[n], curve, base_recs, items, s, st["majority"], B, seed,
                                        s in by_variant, effort_ref) for n, calls in extra.items()}
        if any(blocks.values()):
            st["other_efforts"] = {n: b for n, b in blocks.items() if b}
    if test_stats:
        # the formula baseline answers once per clip, so its confusion counts are the test slice's gold counts
        golds = [g for k, n in test_stats["systems"]["formula:formula"]["confusion"].items()
                 for g in [k.split("|")[0]] * n]
        out["test_reference"] = dict(n_log=test_stats["n_log"], majority=majority(golds), systems={
            k: {m: test_stats["systems"][k][m] for m in ("log_acc", "notlog_recall")}
            for k in GEN_SYSTEMS if k in test_stats["systems"]})
        for n in extra if effort_stats else []:
            who, arm = n.split(":")
            key = f"{who.split('@')[1]}:{arm}"
            if key in effort_stats["systems"]:
                out["test_reference"]["systems"][n] = {m: effort_stats["systems"][key][m]
                                                       for m in ("log_acc", "notlog_recall")}
    return out


def merged_systems(subset: dict) -> dict[str, dict]:
    """A subset's systems plus those of its ``other_efforts`` blocks, for tables and figures."""
    return {**subset["systems"], **{n: b["system"] for n, b in subset.get("other_efforts", {}).items()}}


def render_generalisation(res: dict) -> str:
    subs = res["subsets"]
    L = ["# Generalisation to the benchmark's other real subsets", "",
         f"Recorded Opus 5.5 runs at {'/'.join(res['efforts'])} effort ({'/'.join(res['frames_modes'])} frame "
         f"input), 2 option orders, vs the specialist (3 seeds) and the formula baseline on the same clips. "
         f"Scores are per clip; 95 % CIs from {res['B']} clip-bootstrap resamples.", "",
         "## Log accuracy per subset", ""]
    merged = {k: merged_systems(s) for k, s in subs.items()}
    names = [n for n in (*GEN_SYSTEMS, *res.get("other_efforts", [])) if any(n in m for m in merged.values())]
    head = ["system"]
    if res.get("test_reference"):
        head.append(f"test slice ({res['test_reference']['n_log']} Log)")
    head += [f"{k} ({s['n_log']} Log)" for k, s in subs.items()]
    rows = []
    for n in names:
        row = [label(n)]
        if res.get("test_reference"):
            row.append(pct(res["test_reference"]["systems"].get(n, {}).get("log_acc")))
        row += [pct(m.get(n, {}).get("log_acc")) for m in merged.values()]
        rows.append(row)
    def maj(m: dict) -> str:
        return (f"{m['acc']:.3f} (`{m['curve']}`)" if m["curve"] else
                f"{m['acc']:.3f} (any of {m['n_tied']} tied curves)")
    refs = [res["test_reference"]] if res.get("test_reference") else []
    rows.append(["Always the most frequent curve", *(maj(x["majority"]) for x in refs + list(subs.values()))])
    L += _table(head, rows)
    if res.get("other_efforts"):
        L += ["", f"Rows at another effort than {'/'.join(res['efforts'])} ran after the main follow-up, on fewer "
              "arms; they are compared in a family of their own per subset (below), so the planned tests keep their "
              "adjusted p-values."]
    for k, s in subs.items():
        S = merged[k]
        L += ["", f"## {k}: {s['n_log']} Log, {s['n_notlog']} not-Log clips", ""]
        off = s["majority"]["curve"] is not None
        h = ["system", "Log acc", "top-2", "right brand", "macro recall",
             *([f"acc off `{s['majority']['curve']}` ({s['n_log_off_majority']} Log)"] if off else []),
             "not-Log recall", "Log called not-Log"]
        if s.get("n_scenes"):
            h.insert(2, f"Log acc, scene-cluster CI ({s['n_scenes']} scenes)")
        rows = []
        for n in names:
            if n not in S:
                continue
            x = S[n]
            r = [label(n), pct(x["log_acc"]), pct(x["log_top2"]), pct(x["log_family"]),
                 f"{x['macro_recall']:.3f}", *([f"{x['acc_off_majority']:.3f}"] if off else []),
                 pct(x["notlog_recall"]), pct(x["log_false_notlog"])]
            if s.get("n_scenes"):
                r.insert(2, pct(x["log_acc_scene_ci"]))
            rows.append(r)
        L += _table(h, rows)
        L += ["", f"Paired differences in Log accuracy (same clips; p Holm-adjusted over the {len(s['pairs'])} "
              f"tests of this subset):", ""]
        h = ["a - b", "diff [95 % CI]", "p", "p (Holm)", "clips a better / b better"]
        if s.get("n_scenes"):
            h.insert(2, "scene-cluster CI")
        L += _table(h, _pair_rows(s["pairs"], bool(s.get("n_scenes"))))
        for n, b in s.get("other_efforts", {}).items():
            L += ["", f"{label(n)}, a family of its own (p Holm-adjusted over its {len(b['pairs'])} tests):", ""]
            L += _table(h, _pair_rows(b["pairs"], bool(s.get("n_scenes"))))
            if b.get("agreement"):
                g = b["agreement"]
                L += ["", f"The same question at {b['base_effort']} and {b['effort']} effort ({b['base']}): same "
                      f"answer on {g['same_answer']:.0%} of {g['n']} Log questions; only {b['base_effort']} right "
                      f"{g['b_only_right']}, only {b['effort']} right {g['a_only_right']}."]
            if b.get("ratios"):
                L += ["", f"Paired ratios of totals over the same calls, {b['effort']} / {b['base_effort']} effort: " +
                      ", ".join(f"{RATIO_WORD[f]} {r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
                                for f, r in b["ratios"].items() if r) + "."]
        if any("by_variant" in x for x in S.values()):
            vs = next(x["by_variant"] for x in S.values() if "by_variant" in x)
            L += ["", "By re-encoding variant (Log accuracy for Log variants, not-Log recall for the others):", ""]
            L += _table(["system", *(f"{v} ({d['n']}, {d['metric']})" for v, d in vs.items())],
                        [[label(n), *(f"{S[n]['by_variant'][v]['value']:.3f}" for v in vs)]
                         for n in names if n in S])
        for n, x in S.items():
            if "vs_specialist" in x:
                v = x["vs_specialist"]
                L += ["", f"{label(n)} agrees with specialist seed 0 on {v['agree_rate']:.0%} of {v['n']} "
                      f"Log calls; of {v['n_disagree']} disagreements the LLM was right {v['disagree_expert_right']}, "
                      f"the specialist {v['disagree_specialist_right']}, neither {v['disagree_both_wrong']}."]
        uses = {**s.get("tool_use", {}), **{n: b["tool_use"] for n, b in s.get("other_efforts", {}).items()}}
        if uses:
            L += ["", "Tool use per call (mean count; share of calls using the tool in brackets):", ""]
            L += [f"- **{label(n)}** ({u['mean_tool_calls']:.1f} tool calls): " + ", ".join(
                f"{k} {t['mean']:.2f} ({t['share']:.0%})" for k, t in sorted(u["tools"].items(),
                                                                         key=lambda kv: -kv[1]["mean"]))
                  for n, u in uses.items()]
        L += ["", "Most common answers on Log clips:", ""]
        L += [f"- **{label(n)}**: " + ", ".join(f"{p} {c}" for p, c in S[n]["bias"]["top"])
              for n in names if n in S]
    return "\n".join(L) + "\n"


def _pair_rows(pairs: dict[str, dict], scenes: bool) -> list[list[str]]:
    """Table rows of paired differences: diff [CI], (scene-cluster CI), p, Holm p, clips each side wins."""
    rows = []
    for pk, d in pairs.items():
        r = [pk, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", f"{d['p']:.4f}", f"{d['p_holm']:.4f}",
             f"{d['a_only']} / {d['b_only']}"]
        if scenes:
            r.insert(2, f"[{d['scene_ci'][0]:+.3f}, {d['scene_ci'][1]:+.3f}]")
        rows.append(r)
    return rows


def run_generalisation(a: argparse.Namespace) -> dict:
    """The ``generalisation`` subcommand: read the files named on the command line and run the study."""
    items = load_items(a.annotations)
    records = []
    for p in a.agent:
        records += _jsonl(p)
    formula = [c for p in a.formula for c in analysis.load_formula(p)]
    specialist: dict[str, list[dict]] = defaultdict(list)
    for s in sorted({it["subset"] for it in items.values()}):
        for k, v in analysis.load_specialist(a.specialist, "", preds=f"preds_{s}.jsonl").items():
            specialist[k] += v
    unknown = {c["clip"] for v in specialist.values() for c in v} - set(items)
    if unknown:
        raise SystemExit(f"specialist predictions for clips outside --annotations: {sorted(unknown)[:5]}")
    test = json.loads(a.test_stats.read_text()) if a.test_stats else None
    eff = json.loads(a.effort_stats.read_text()) if a.effort_stats else None
    return generalisation(records, formula, dict(specialist), items, a.boot, a.seed, test,
                          effort_ref=a.effort_ref, effort_stats=eff)


# ---------------------------------------------------------------- (b) reasoning effort, (c) frame input
def parse_runs(specs: list[str], order: tuple[str, ...] = EFFORT_ORDER) -> dict[str, Path]:
    """['medium=path', 'high=path'] -> {level: path}, in the increasing order of ``order``."""
    runs = {}
    for s in specs:
        k, sep, v = s.partition("=")
        if not sep or k not in order:
            raise SystemExit(f"--run wants LEVEL=PATH with LEVEL in {order}, got {s!r}")
        runs[k] = Path(v)
    return dict(sorted(runs.items(), key=lambda kv: order.index(kv[0])))


def _shared(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
    """The calls of a and b on (clip, option order) questions both have: a partial run is paired fairly."""
    keys = {(c["clip"], c["rot"]) for c in a} & {(c["clip"], c["rot"]) for c in b}
    return [c for c in a if (c["clip"], c["rot"]) in keys], [c for c in b if (c["clip"], c["rot"]) in keys]


def _answered(calls: list[dict]) -> list[dict]:
    """The calls that produced a valid answer (a failed call is scored as wrong; this drops it instead)."""
    return [c for c in calls if not c["err"]]


def question_agreement(a: list[dict], b: list[dict]) -> dict:
    """Same question (clip, option order) at two levels: how often the answer is the same, who is right."""
    bm = {(c["clip"], c["rot"]): c for c in b}
    rows = [(c, bm[(c["clip"], c["rot"])]) for c in a if (c["clip"], c["rot"]) in bm and c["gold"] != "not_log"]
    ra = [x["pred"] in x["accept"] for x, _ in rows]
    rb = [y["pred"] in y["accept"] for _, y in rows]
    return dict(n=len(rows), same_answer=float(np.mean([x["pred"] == y["pred"] for x, y in rows])),
                both_right=sum(x and y for x, y in zip(ra, rb, strict=True)),
                a_only_right=sum(x and not y for x, y in zip(ra, rb, strict=True)),
                b_only_right=sum(y and not x for x, y in zip(ra, rb, strict=True)))


def coverage(records: list[dict]) -> dict:
    """One system's run: how many questions got a valid answer and how many CLI sessions that took.

    ``camlog.agent_cli`` retries a failed call (``attempts`` counts the sessions of one record) and a resumed pass
    appends a new record for a question that is still unanswered, so a run's sessions are the sum of ``attempts``
    over all its records. A question is answered if its latest record has no error. ``first_session_ok`` is the
    share of questions whose very first session gave a valid answer (first record, one attempt). The failed latest
    records keep the tools their last session called and its cost.
    """
    recs = [r for r in records if not r.get("dry_run")]
    latest = analysis.latest_records(recs)
    first: dict[tuple, dict] = {}
    for r in recs:
        first.setdefault((r["task"], r["clip_id"], r.get("rotation")), r)
    failed = [r for r in latest if r.get("error")]
    tasks = sorted({r["task"] for r in latest})
    kinds = {"log": [r for r in latest if r["task"] == "curve" and r["gold"]["primary"] != "not_log"],
             "not_log": [r for r in latest if r["task"] == "curve" and r["gold"]["primary"] == "not_log"]}
    costs = [r["cost_usd_equiv"] for r in failed if r.get("cost_usd_equiv") is not None]
    return dict(questions={t: sum(r["task"] == t for r in latest) for t in tasks},
                answered={t: sum(r["task"] == t and not r.get("error") for r in latest) for t in tasks},
                answered_share=1 - len(failed) / len(latest) if latest else None,
                curve_answered_share={k: float(np.mean([not r.get("error") for r in v])) if v else None
                                      for k, v in kinds.items()},
                sessions=sum(r.get("attempts") or 1 for r in recs),
                first_session_ok=float(np.mean([not r.get("error") and (r.get("attempts") or 1) == 1
                                                for r in first.values()])) if first else None,
                errors=dict(Counter(str(r["error"]) for r in failed)),
                # most called first, ties by name: iterating a set of str follows the per-process hash seed
                failed_tool_share={t: n / len(failed) for t, n in sorted(
                    Counter(t for r in failed for t in set(r.get("tool_calls") or [])).items(),
                    key=lambda kv: (-kv[1], kv[0]))},
                failed_cost_mean=float(np.mean(costs)) if costs else None)


def _per_call(records: list[dict], field: str) -> dict[tuple, float]:
    """(task, clip, option order) -> a per-call cost measure of the answered calls; latency only for clean
    single-attempt calls."""
    out = {}
    for r in analysis.latest_records(records):
        if r.get("error"):
            continue
        key = (r["task"], r["clip_id"], r.get("rotation"))
        if field == "latency_s":
            if (r.get("attempts") or 1) == 1 and r.get("latency_s") is not None \
                    and r["latency_s"] <= analysis.WAIT_CAP_S:
                out[key] = float(r["latency_s"])
        elif field == "tool_calls":
            out[key] = float(len(r.get("tool_calls") or []))
        elif field == "output_tokens":
            v = analysis.tokens(r.get("usage"))["output"]
            if v is not None:
                out[key] = float(v)
        elif r.get(field) is not None:
            out[key] = float(r[field])
    return out


def paired_ratio(a: dict[tuple, float], b: dict[tuple, float], B: int, rng: np.random.Generator) -> dict | None:
    """Ratio of totals sum(a) / sum(b) over the calls both have, with a CI that resamples clips (key[1])."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    clips = sorted({k[1] for k in keys})
    pos = {c: i for i, c in enumerate(clips)}
    sa, sb = np.zeros(len(clips)), np.zeros(len(clips))
    for k in keys:
        sa[pos[k[1]]] += a[k]
        sb[pos[k[1]]] += b[k]
    idx = rng.integers(0, len(clips), (B, len(clips)))
    r = sa[idx].sum(axis=1) / sb[idx].sum(axis=1)
    return dict(ratio=float(sa.sum() / sb.sum()), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)),
                n_calls=len(keys), mean_a=float(sa.sum() / len(keys)), mean_b=float(sb.sum() / len(keys)))


COST_FIELDS = ("cost_usd_equiv", "output_tokens", "tool_calls", "latency_s")
RATIO_WORD = {"cost_usd_equiv": "cost", "output_tokens": "output tokens", "tool_calls": "tool calls",
              "latency_s": "latency (clean calls)"}


def _level_key(name: str, order: tuple[str, ...] = EFFORT_ORDER) -> tuple[int, int]:
    """Sort ``level:arm`` systems by arm (ARMS order), then by increasing level."""
    lev, arm = name.split(":")
    return (ARMS.index(arm) if arm in ARMS else len(ARMS), order.index(lev))


def compare(runs: dict[str, list[dict]], factor: str = "effort", reference: str = "medium", B: int = 10000,
            seed: int = SEED, arms: tuple[str, ...] | None = None) -> dict:
    """Runs that differ in one record field (``factor``: effort or frames_mode), on the same split.

    Per level and arm: accuracy with clip-bootstrap CIs; paired tests against ``reference`` on the questions both
    runs have (a failed call counts as wrong, as in the benchmark's scoring: ``pairs``, Holm over the table) and,
    when a run has failed calls, also on the questions both answered (``pairs_answered``, a family of its own);
    answer agreement on the answered questions, per-call usage of the answered calls, paired cost ratios, and
    coverage (questions answered, CLI sessions used). Systems are named ``level:arm``; ``arms`` keeps only those.
    """
    order = FACTORS[factor]
    for lev, recs in runs.items():
        bad = {r.get(factor) for r in recs} - {lev}
        if bad:
            raise SystemExit(f"run labelled {lev} holds records at {factor} {sorted(map(str, bad))}")
    held = {f: sorted({str(r.get(f)) for recs in runs.values() for r in recs}) for f in FACTORS if f != factor}
    mixed = {f: v for f, v in held.items() if len(v) > 1}
    if mixed:
        raise SystemExit(f"the runs differ in {mixed} as well as in {factor}: not a one-factor comparison")
    curve: dict[str, list[dict]] = {}
    absent: dict[str, list[dict]] = {}
    records: dict[str, list[dict]] = {}
    for lev, recs in runs.items():
        c, ab = analysis.agent_calls(recs)
        for name, calls in c.items():
            arm = name.split(":")[1]
            if arms and arm not in arms:
                continue
            curve[f"{lev}:{arm}"] = calls
            absent[f"{lev}:{arm}"] = ab.get(name, [])
            records[f"{lev}:{arm}"] = [r for r in recs if analysis.system_name(r) == name]
    names = sorted(curve, key=lambda n: _level_key(n, order))
    res = analysis.analyse({n: curve[n] for n in names}, absent, B, seed, [])
    clips = {c["clip"] for calls in curve.values() for c in calls}
    log_clips = sorted({c["clip"] for calls in curve.values() for c in calls if c["gold"] != "not_log"})
    rng = np.random.default_rng(seed + 2)
    rng_answered = np.random.default_rng(seed + 5)
    pairs, pairs_answered, agree, ratios = {}, {}, {}, {}
    for n in names:
        lev, arm = n.split(":")
        ref = f"{reference}:{arm}"
        if lev == reference or ref not in curve:
            continue
        a, b = _shared(curve[n], curve[ref])
        d = analysis.paired(analysis.clip_scores(a, log_clips)["correct"],
                            analysis.clip_scores(b, log_clips)["correct"], B, rng)
        d["n_questions"] = len([c for c in a if c["gold"] != "not_log"])
        pairs[f"{n} - {ref}"] = d
        a2, b2 = _shared(_answered(curve[n]), _answered(curve[ref]))
        if len(a2) < len(a):
            d2 = analysis.paired(analysis.clip_scores(a2, log_clips)["correct"],
                                 analysis.clip_scores(b2, log_clips)["correct"], B, rng_answered)
            d2["n_questions"] = len([c for c in a2 if c["gold"] != "not_log"])
            pairs_answered[f"{n} - {ref}"] = d2
        agree[f"{n} ~ {ref}"] = question_agreement(a2, b2)
        ratios[n] = {f: paired_ratio(_per_call(records[n], f), _per_call(records[ref], f), B, rng)
                     for f in COST_FIELDS}
    for fam in (pairs, pairs_answered):
        for d, p in zip(fam.values(), analysis.holm([d["p"] for d in fam.values()]), strict=True):
            d["p_holm"] = p
    answered = {}
    for n in names:
        if any(c["err"] for c in curve[n]):
            r = analysis.analyse({n: _answered(curve[n])}, {}, B, seed, [])
            answered[n] = dict(n_log=r["n_log"], n_notlog=r["n_notlog"],
                               **{k: r["systems"][n][k] for k in ("n_calls", "log_acc", "notlog_recall", "log_prior")})
    valid = {n: [r for r in records[n] if not r.get("error")] for n in names}
    usage = {n: next(iter(analysis.usage_stats(valid[n], clips, set(log_clips)).values())) for n in names}
    keep = ("n_calls", "errors", "log_acc", "log_top2", "log_family", "notlog_recall", "macro_recall",
            "log_prior", "log_false_notlog", "bias", "absent", "rotation_consistency", "per_curve")
    ukeep = ("n_records", "calls", "errors", "retried", "waited", "latency_s", "tool_calls", "input_tokens",
             "output_tokens", "cost_usd")
    return dict(factor=factor, levels=list(runs), held=held, n_log=res["n_log"], n_notlog=res["n_notlog"], B=B,
                reference=reference, gold_prior_share=res["gold_prior_share"],
                systems={n: {k: res["systems"][n][k] for k in keep} for n in names},
                coverage={n: coverage(records[n]) for n in names}, answered=answered,
                pairs=pairs, pairs_answered=pairs_answered, agreement=agree, ratios=ratios,
                usage={n: {k: usage[n][k] for k in ukeep} for n in names},
                total_cost_usd={n: (usage[n]["cost_usd"] or {}).get("total") for n in names})


def effort(runs: dict[str, list[dict]], B: int = 10000, seed: int = SEED, reference: str = "medium") -> dict:
    """Reasoning efforts of one agent on one split (``compare`` with factor ``effort``)."""
    return compare(runs, "effort", reference, B, seed)


def render_compare(res: dict, title: str) -> str:
    """Markdown tables of a ``compare`` result: accuracy, coverage, paired tests, usage and cost ratios."""
    S, U, C = res["systems"], res["usage"], res["coverage"]
    word = FACTOR_WORD[res["factor"]]
    col = res["factor"].split("_")[0]
    held = "; ".join(f"{FACTOR_WORD[f]} {'/'.join(v)}" for f, v in res["held"].items())
    L = [f"# {title}", "",
         f"{res['n_log']} Log and {res['n_notlog']} not-Log clips; {word} {', '.join(res['levels'])} (held fixed: "
         f"{held}), 2 option orders each; one score per clip, 95 % CIs from {res['B']} clip-bootstrap resamples. A "
         "question without a valid answer counts as wrong.", "",
         "## Accuracy", "",
         *_table([col, "arm", "Log acc", "top-2", "macro recall", "not-Log recall", f"answers {analysis.PRIOR}",
                  "probe: abstains", "same answer across orders"],
                 [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n), pct(s["log_acc"]), pct(s["log_top2"]),
                   f"{s['macro_recall']:.3f}", pct(s["notlog_recall"]), pct(s["log_prior"]),
                   f"{s['absent']['abstain']:.3f}" if s.get("absent") else "-",
                   f"{s['rotation_consistency']:.2f}" if s["rotation_consistency"] is not None else "-"]
                  for n, s in S.items()]),
         "", "## Coverage", "",
         "Questions with a valid answer (curve / curve_absent), CLI sessions used (retries and resumed passes "
         "included), and the share of questions whose first session already gave a valid answer.", "",
         *_table([col, "arm", "answered curve", "answered curve_absent", "answered share",
                  "curve answered: Log / not-Log clips", "sessions", "first session valid", "failure reasons"],
                 [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n),
                   *(f"{c['answered'].get(t, 0)} / {c['questions'].get(t, 0)}" for t in ("curve", "curve_absent")),
                   f"{c['answered_share']:.3f}",
                   " / ".join("-" if c["curve_answered_share"][k] is None else f"{c['curve_answered_share'][k]:.3f}"
                              for k in ("log", "not_log")),
                   str(c["sessions"]), f"{c['first_session_ok']:.3f}",
                   "; ".join(f"{e} ({k})" for e, k in c["errors"].items()) or "-"] for n, c in C.items()])]
    for n, a in res["answered"].items():
        c = C[n]
        L += ["", f"{n} on its answered questions only ({a['n_log']} Log, {a['n_notlog']} not-Log clips with an "
              f"answer): Log acc {pct(a['log_acc'])}, not-Log recall {pct(a['notlog_recall'])}, answers "
              f"{analysis.PRIOR} {pct(a['log_prior'])}. Its failed final sessions called " +
              (", ".join(f"{t} {s:.0%}" for t, s in c["failed_tool_share"].items()) or "no tool") +
              (f" and cost {c['failed_cost_mean']:.3f} USD on average." if c["failed_cost_mean"] is not None else ".")]
    L += ["", f"## Paired against {res['reference']} {word} (same clips and option orders)", "",
          f"p = paired bootstrap p; Holm over the {_n_tests(res['pairs'])} of this table. Questions = Log "
          "(clip, option order) pairs both runs have; 'same answer' compares the questions both answered one to one.",
          "",
          *_table(["a - b", "diff [95 % CI]", "p", "p (Holm)", "clips a better / b better", "Log questions",
                   "same answer", "only a right / only b right"],
                  [[k, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", f"{d['p']:.4f}", f"{d['p_holm']:.4f}",
                    f"{d['a_only']} / {d['b_only']}", str(d["n_questions"]),
                    f"{g['same_answer']:.3f}", f"{g['a_only_right']} / {g['b_only_right']}"]
                   for (k, d), g in zip(res["pairs"].items(), res["agreement"].values(), strict=True)])]
    if res["pairs_answered"]:
        L += ["", "On the questions both runs answered (selected by the run with failed calls, so not a random "
              f"subset; Holm over {_n_tests(res['pairs_answered'])}):", "",
              *_table(["a - b", "diff [95 % CI]", "p", "p (Holm)", "clips a better / b better", "Log questions"],
                      [[k, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", f"{d['p']:.4f}",
                        f"{d['p_holm']:.4f}", f"{d['a_only']} / {d['b_only']}", str(d["n_questions"])]
                       for k, d in res["pairs_answered"].items()])]
    L += ["", "## Cost and latency per answered call (curve + curve_absent)", "",
          f"Median [quartiles]; latency over single-attempt calls of at most {analysis.WAIT_CAP_S:.0f} s "
          "(wall-clock: CLI start-up, model and tool time). Cost is the Claude Code CLI's list-price equivalent "
          "(subscription runs); the total covers the answered calls only.", ""]
    L += _table([col, "arm", "calls", "latency s", "tool calls", "output tokens", "mean cost USD",
                 "total cost USD"],
                [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n), str(u["n_records"]),
                  _med(u["latency_s"], "{:.1f}"), _med(u["tool_calls"]), _med(u["output_tokens"]),
                  f"{u['cost_usd']['mean']:.3f}" if u["cost_usd"] else "-",
                  f"{u['cost_usd']['total']:.0f}" if u["cost_usd"] else "-"] for n, u in U.items()])
    L += _ratio_table(res, {w: f for f, w in RATIO_WORD.items()})
    return "\n".join(L) + "\n"


def _n_tests(pairs: dict) -> str:
    return f"{len(pairs)} test" + ("" if len(pairs) == 1 else "s")


def render_effort(res: dict) -> str:
    return render_compare(res, "Reasoning effort on the test slice: Claude Opus 5.5")


def render_frames(res: dict) -> str:
    return render_compare(res, "Frame input on the test slice: Claude Opus 5.5")


def _med(d: dict | None, f: str = "{:.0f}") -> str:
    """``median [q25, q75]`` of an ``analysis._dist`` summary."""
    return "-" if not d else f"{f.format(d['median'])} [{f.format(d['q25'])}, {f.format(d['q75'])}]"


def _ratio_table(res: dict, fields: dict[str, str]) -> list[str]:
    """The paired ratios of ``res['ratios']`` (keyed by system, e.g. ``high:full``, because the key paths of
    docs/numbers.yml cannot contain ``/``) as a table of ``ratio [CI]`` per field."""
    def cell(r: dict | None) -> str:
        return "-" if r is None else f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
    return ["", f"Paired ratios of totals, each level over {res['reference']} (over the answered calls both runs "
            "made; 95 % CI resamples clips):", "",
            *_table(["a / b", *fields], [[f"{k} / {res['reference']}:{k.split(':')[1]}",
                                          *(cell(r[f]) for f in fields.values())] for k, r in res["ratios"].items()])]


# ---------------------------------------------------------------- (b') traces
def _first_last(path: Path) -> tuple[dict, dict]:
    """First and last JSON line of a trace (the CLI's init message and its result), reading only the ends."""
    with path.open("rb") as f:
        first = f.readline()
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        last = f.read().rstrip(b"\n").rsplit(b"\n", 1)[-1]
    return json.loads(first), json.loads(last)


def trace_record(path: Path) -> dict | None:
    """One call's trace -> arm, task, clip, option order and the CLI's own accounting (None if unfinished)."""
    _model, arm, clip, task, rot = path.stem.split("__")
    init, last = _first_last(path)
    if last.get("type") != "result":
        return None
    mu = next(iter((last.get("modelUsage") or {}).values()), {})
    return dict(arm=arm, clip=clip, task=task, rot=int(rot.lstrip("r")), version=init.get("claude_code_version"),
                duration_s=(last.get("duration_ms") or 0) / 1000, api_s=(last.get("duration_api_ms") or 0) / 1000,
                turns=last.get("num_turns"), thinking=mu.get("thinkingTokens"), output=mu.get("outputTokens"),
                cost=last.get("total_cost_usd"), error=bool(last.get("is_error")))


def answered_keys(records: list[dict]) -> set[tuple]:
    """(arm, task, clip, option order) of the questions whose latest record is a valid answer."""
    return {(analysis.system_name(r).split(":")[1], r["task"], r["clip_id"], r.get("rotation"))
            for r in analysis.latest_records(records) if not r.get("error")}


def traces(dirs: dict[str, Path], B: int = 10000, seed: int = SEED, reference: str = "medium",
           answered: dict[str, set[tuple]] | None = None) -> dict:
    """Per effort and arm, from the per-call traces: model (API) time, thinking tokens, turns, CLI versions.

    A trace file holds the last session of its question. For a level in ``answered`` (``answered_keys`` of its
    records), the traces of questions that never got a valid answer are summarised apart (``unanswered``), so the
    main rows describe valid answers only.
    """
    calls = defaultdict(dict)
    failed = defaultdict(dict)
    versions = defaultdict(Counter)
    for eff, d in dirs.items():
        for p in sorted(d.glob("*.jsonl")):
            t = trace_record(p)
            if t is None:
                continue
            key = (t["task"], t["clip"], t["rot"])
            ok = answered is None or eff not in answered or (t["arm"], *key) in answered[eff]
            (calls if ok else failed)[f"{eff}:{t['arm']}"][key] = t
            versions[eff][t["version"]] += 1
    rng = np.random.default_rng(seed + 3)
    out = dict(efforts=list(dirs), reference=reference, versions={e: dict(v) for e, v in versions.items()},
               systems={}, ratios={})
    fields = ("api_s", "duration_s", "thinking", "output", "turns")

    def summary(c: list[dict]) -> dict:
        return dict(n=len(c), errors=sum(t["error"] for t in c),
                    **{f: analysis._dist([t[f] for t in c if t[f] is not None]) for f in fields})
    for n in sorted(calls, key=_level_key):
        out["systems"][n] = summary(list(calls[n].values()))
        if failed.get(n):
            out["systems"][n]["unanswered"] = summary(list(failed[n].values()))
    for n in out["systems"]:
        eff, arm = n.split(":")
        ref = f"{reference}:{arm}"
        if eff != reference and ref in calls:
            out["ratios"][n] = {
                f: paired_ratio({k: t[f] for k, t in calls[n].items() if t[f] is not None},
                                {k: t[f] for k, t in calls[ref].items() if t[f] is not None}, B, rng)
                for f in ("api_s", "thinking", "output")}
    return out


def render_traces(res: dict) -> str:
    med = _med
    rows = []
    for n, s in res["systems"].items():
        for tag, x in (("", s), (" (no valid answer)", s.get("unanswered"))):
            if x:
                rows.append([n.split(":")[0] + tag, ARM_LABEL.get(n.split(":")[1], n), str(x["n"]),
                             med(x["api_s"], "{:.1f}"), med(x["duration_s"], "{:.1f}"), med(x["thinking"]),
                             med(x["output"]), med(x["turns"])])
    L = ["# Reasoning effort on the test slice: what the per-call traces add", "",
         "From the Claude Code CLI's result message of each call: model (API) time excludes CLI start-up and tool "
         "execution; thinking tokens are part of the output tokens. A trace holds the last session of its question; "
         "rows marked 'no valid answer' are the last failed session of questions that never got one. CLI versions: " +
         "; ".join(f"{e}: " + ", ".join(f"{v} ({n} calls)" for v, n in vs.items())
                   for e, vs in res["versions"].items()) + ".", "",
         *_table(["effort", "arm", "calls", "model time s", "wall time s", "thinking tokens", "output tokens",
                  "turns"], rows),
         *_ratio_table(res, {"model time": "api_s", "thinking tokens": "thinking", "output tokens": "output"})]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figures
def figures(gen: dict | None, eff: dict | None, out: Path) -> list[Path]:
    """generalisation.png: Log accuracy per system on test / real_chart / reencode (small multiples);
    effort_test.png: Log accuracy and mean cost per answered call at each effort, per arm (two panels, one axis
    each); a run with failed questions (scored as wrong) is annotated with its share of valid answers."""
    from camlog import figures as F
    plt = F.plt
    written = []
    if gen:
        ref = gen.get("test_reference")
        panels = [("test slice", ref["n_log"], ref["systems"], ref["majority"]["acc"])] if ref else []
        panels += [(k, s["n_log"], merged_systems(s), s["majority"]["acc"]) for k, s in gen["subsets"].items()]
        names = [n for n in (*GEN_SYSTEMS, *gen.get("other_efforts", [])) if any(n in p[2] for p in panels)][::-1]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels) + 1.6, 0.45 * len(names) + 1.3),
                                 sharey=True, facecolor=F.SURFACE)
        xmax = max(p[2][n]["log_acc"][2] for p in panels for n in names if n in p[2]) + 0.12
        for ax, (title, n_log, S, maj) in zip(np.atleast_1d(axes), panels, strict=True):
            F._style(ax)
            ax.axvline(maj, color=F.INK2, linewidth=1, linestyle=(0, (3, 3)))
            ax.text(maj + 0.01, -0.95, "always the most frequent curve", fontsize=7, color=F.INK2, va="center")
            for i, n in enumerate(names):
                if n not in S:
                    continue
                m, lo, hi = S[n]["log_acc"]
                ax.plot([lo, hi], [i, i], color=F.BLUE, linewidth=2, solid_capstyle="round")
                ax.plot(m, i, "o", color=F.BLUE, markersize=8, markeredgecolor=F.SURFACE, markeredgewidth=2)
                ax.text(hi + 0.015, i, f"{m:.2f}", va="center", fontsize=8, color=F.INK)
            ax.set_xlim(0, xmax)
            ax.set_title(f"{title} ({n_log} Log clips)", color=F.INK, fontsize=10, loc="left")
        ax0 = np.atleast_1d(axes)[0]
        ax0.set_yticks(range(len(names)), [label(n) for n in names], color=F.INK, fontsize=9)
        ax0.set_ylim(-1.15, len(names) - 0.3)
        fig.supxlabel("Accuracy on Log clips (95 % clip-bootstrap CI)", color=F.INK2, fontsize=9)
        fig.tight_layout()
        F._save(fig, out, "generalisation")
        written.append(out / "generalisation.png")
    if eff:
        efforts = eff["levels"]
        color = {"low": "#00b894", "medium": "#2a78d6", "high": "#f47230", "xhigh": "#8e44ad", "max": "#555555"}
        marker = {"low": "^", "medium": "o", "high": "s", "xhigh": "D", "max": "v"}
        arms = [a for a in ARMS if any(n.endswith(":" + a) for n in eff["systems"])][::-1]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 0.6 * len(arms) + 1.6), sharey=True, facecolor=F.SURFACE,
                                     gridspec_kw=dict(width_ratios=[1.3, 1]))
        off = {e: ((len(efforts) - 1) / 2 - i) * 0.22 for i, e in enumerate(efforts)}  # lowest effort on top
        for ax in (a1, a2):
            F._style(ax)
        seen: set[str] = set()
        for i, arm in enumerate(arms):
            for e in efforts:
                n = f"{e}:{arm}"
                if n not in eff["systems"]:
                    continue
                y = i + off[e]
                m, lo, hi = eff["systems"][n]["log_acc"]
                a1.plot([lo, hi], [y, y], color=color[e], linewidth=2, solid_capstyle="round")
                a1.plot(m, y, marker[e], color=color[e], markersize=8, markeredgecolor=F.SURFACE, markeredgewidth=2,
                        label=f"{e} effort" if e not in seen else None)
                seen.add(e)
                share = eff.get("coverage", {}).get(n, {}).get("answered_share")
                if share is not None and share < 1:   # a failed question counts as wrong: say how many there are
                    a1.text(hi + 0.008, y, f"valid answer to {share:.0%} of questions", va="center", fontsize=7,
                            color=F.INK2)
                c = eff["usage"][n]["cost_usd"]["mean"]
                a2.plot([0, c], [y, y], color=color[e], linewidth=2, solid_capstyle="round")
                a2.plot(c, y, marker[e], color=color[e], markersize=8, markeredgecolor=F.SURFACE, markeredgewidth=2)
                a2.text(c + 0.004, y, f"{c:.3f}", va="center", fontsize=8, color=F.INK)
        a1.set_yticks(range(len(arms)), [f"Opus, {ARM_LABEL[a]}" for a in arms], color=F.INK, fontsize=9)
        partial = any(c.get("answered_share", 1) < 1 for c in eff.get("coverage", {}).values())
        a1.set_xlim(0, max(s["log_acc"][2] for s in eff["systems"].values()) + (0.16 if partial else 0.04))
        a2.set_xlim(0, max(u["cost_usd"]["mean"] for u in eff["usage"].values()) * 1.3)
        a1.set_xlabel("Accuracy on Log clips (95 % clip-bootstrap CI)", color=F.INK2, fontsize=9)
        a2.set_xlabel("Mean cost per answered call, USD (CLI list-price equivalent)", color=F.INK2, fontsize=9)
        a1.set_title(f"Test slice, {eff['n_log']} Log clips", color=F.INK, fontsize=10, loc="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.legend(loc="upper right", ncol=len(efforts), fontsize=8, frameon=False, labelcolor=F.INK)
        F._save(fig, out, "effort_test")
        written.append(out / "effort_test.png")
    return written


# ---------------------------------------------------------------- CLI
def _write(out: Path, res: dict, md: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    out.with_suffix(".md").write_text(md)
    print(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generalisation", help="Opus arms vs specialist and formula on other real subsets")
    g.add_argument("--agent", nargs="+", type=Path, required=True, help="agent records (camlog.agent_cli)")
    g.add_argument("--annotations", nargs="+", type=Path, required=True,
                   help="the subsets' annotation files (subset, variant and source scene of each clip)")
    g.add_argument("--formula", nargs="*", type=Path, default=[], help="formula-baseline records of the subsets")
    g.add_argument("--specialist", nargs="*", type=Path, default=[],
                   help="specialist run directories holding preds_<subset>.jsonl")
    g.add_argument("--test-stats", type=Path, help="docs/stats/test.json: the test-slice numbers, for reference")
    g.add_argument("--effort-ref", default="medium",
                   help="the frozen protocol's effort; agent records at other efforts get a block of their own")
    g.add_argument("--effort-stats", type=Path,
                   help="docs/stats/effort_test.json: test-slice reference for the agent rows at other efforts")
    e = sub.add_parser("effort", help="reasoning efforts on one split, paired on clips and option orders")
    e.add_argument("--run", action="append", required=True, metavar="EFFORT=PATH")
    e.add_argument("--reference", default="medium", help="the effort every other one is paired against")
    fr = sub.add_parser("frames", help="frame input (single middle frame vs k3) on one split, paired")
    fr.add_argument("--run", action="append", required=True, metavar="FRAMES=PATH", help=f"FRAMES in {FRAMES_ORDER}")
    fr.add_argument("--reference", default="k3", help="the frame input every other one is paired against")
    fr.add_argument("--arms", nargs="+", choices=ARMS, help="only these arms (the runs may cover different arms)")
    t = sub.add_parser("traces", help="per-call traces of the effort runs: model time, thinking tokens")
    t.add_argument("--run", action="append", required=True, metavar="EFFORT=TRACE_DIR")
    t.add_argument("--reference", default="medium")
    t.add_argument("--records", action="append", default=[], metavar="EFFORT=PATH",
                   help="the run's records: traces of questions without a valid answer are summarised apart")
    for p in (g, e, fr, t):
        p.add_argument("--boot", type=int, default=10000)
        p.add_argument("--seed", type=int, default=SEED)
        p.add_argument("--out", type=Path, required=True, help="writes OUT.json and OUT.md")
    f = sub.add_parser("figures", help="figures from the JSON of generalisation and effort")
    f.add_argument("--generalisation", type=Path)
    f.add_argument("--effort", type=Path)
    f.add_argument("--out", type=Path, required=True, help="directory for PNG + SVG")
    a = ap.parse_args(argv)
    if a.cmd == "generalisation":
        res = run_generalisation(a)
        _write(a.out, res, render_generalisation(res))
    elif a.cmd == "effort":
        runs = {k: _jsonl(p) for k, p in parse_runs(a.run).items()}
        res = effort(runs, a.boot, a.seed, a.reference)
        _write(a.out, res, render_effort(res))
    elif a.cmd == "frames":
        runs = {k: _jsonl(p) for k, p in parse_runs(a.run, FRAMES_ORDER).items()}
        res = compare(runs, "frames_mode", a.reference, a.boot, a.seed, tuple(a.arms) if a.arms else None)
        _write(a.out, res, render_frames(res))
    elif a.cmd == "traces":
        answered = {k: answered_keys(_jsonl(p)) for k, p in parse_runs(a.records).items()}
        res = traces(parse_runs(a.run), a.boot, a.seed, a.reference, answered or None)
        _write(a.out, res, render_traces(res))
    else:
        gen, eff = (json.loads(p.read_text()) if p else None for p in (a.generalisation, a.effort))
        for p in figures(gen, eff, a.out):
            print(p)


if __name__ == "__main__":
    main()
