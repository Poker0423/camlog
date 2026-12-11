"""Follow-up studies of the frozen systems: generalisation to other real subsets and Opus's reasoning effort.

Both studies reuse recorded outputs only (no model call, no GPU) and the clip-level statistics of
``camlog.analysis``: every system is one score per clip, CIs resample clips, and comparisons are paired on clips.

    # (a) the benchmark's real_chart and reencode subsets: Opus arms vs the specialist seeds and the formula baseline
    python -m camlog.followup generalisation --agent runs/extra/chart_reencode__opus_med.jsonl \\
        --annotations data/CameraLogBench/annotations/real_chart.jsonl data/CameraLogBench/annotations/reencode.jsonl \\
        --formula runs/baseline/real_chart__formula.jsonl runs/baseline/reencode__formula.jsonl \\
        --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \\
        --test-stats docs/stats/test.json --out docs/stats/generalisation

    # (b) reasoning effort on the test slice, paired on the same clips and option orders (+ per-call usage)
    python -m camlog.followup effort --run medium=runs/test/test__opus_med.jsonl \\
        --run high=runs/test/test__opus_high.jsonl --out docs/stats/effort_test

    # (b') what only the per-call traces hold (thinking tokens, model time, CLI version); traces are not shipped
    python -m camlog.followup traces --run medium=runs/test/traces_opus_med \\
        --run high=runs/test/traces_opus_high --out docs/stats/effort_traces

    # figures for both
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
ARMS = ("view", "full", "expert")
LABEL = {"formula:formula": "Formula baseline", "specialist:seeds": "Specialist, mean of 3 seeds",
         "opus:view": "Opus, frames only", "opus:full": "Opus, + measurement tools",
         "opus:expert": "Opus, + tools + specialist"}
ARM_LABEL = {"view": "frames only", "full": "+ measurement tools", "expert": "+ tools + specialist"}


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


def subset_stats(curve: dict[str, list[dict]], items: dict[str, dict], subset: str, B: int, seed: int,
                 by_variant: bool) -> dict:
    """One subset: camlog.analysis statistics + scene-cluster CIs, accuracy off the majority curve, variants."""
    clips = {c for c, it in items.items() if it["subset"] == subset}
    sub = {k: [c for c in v if c["clip"] in clips] for k, v in curve.items()}
    sub = {k: v for k, v in sub.items() if v}
    pairs = [p for p in GEN_PAIRS if p[0] in sub and p[1] in sub]
    res = analysis.analyse(sub, {}, B, seed, pairs)
    log_clips = sorted(c for c in clips if items[c]["gold"] != "not_log")
    maj = majority([items[c]["gold"] for c in clips])
    res["majority"] = maj
    res["n_log_off_majority"] = sum(items[c]["gold"] != maj["curve"] for c in log_clips) if maj["curve"] else None
    rng = np.random.default_rng(seed + 1)
    scenes = [items[c]["scene"] for c in log_clips]
    has_scenes = all(scenes) and len(set(scenes)) > 1
    res["n_scenes"] = len(set(scenes)) if has_scenes else None
    for name, s in res["systems"].items():
        sc = analysis.clip_scores(sub[name], log_clips)["correct"]
        if maj["curve"]:
            s["acc_off_majority"] = float(np.nanmean(sc[[items[c]["gold"] != maj["curve"] for c in log_clips]]))
        if has_scenes:
            s["log_acc_scene_ci"] = cluster_ci(sc, scenes, B, rng)
        if by_variant:
            var = defaultdict(list)
            for c in sorted(clips):
                var[items[c]["variant"]].append(c)
            s["by_variant"] = {}
            for v, cs in sorted(var.items()):
                x = analysis.clip_scores(sub[name], cs)
                gold_log = items[cs[0]]["gold"] != "not_log"
                vals = x["correct"] if gold_log else x["pred_notlog"]
                s["by_variant"][v] = dict(n=len(cs), metric="log_acc" if gold_log else "notlog_recall",
                                          value=float(np.nanmean(vals)))
    if has_scenes:
        for k, d in res["pairs"].items():
            a, b = k.split(" - ")
            sa = analysis.clip_scores(sub[a], log_clips)["correct"]
            sb = analysis.clip_scores(sub[b], log_clips)["correct"]
            d["scene_ci"] = cluster_ci(sa - sb, scenes, B, rng)[1:]
    return res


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
                   by_variant: tuple[str, ...] = ("reencode",)) -> dict:
    """Accuracy per subset and system with clip-bootstrap CIs, paired tests per subset, and the test slice's
    numbers for the same systems (``test_stats``: docs/stats/test.json) as the in-distribution reference."""
    curve, _ = analysis.agent_calls(records)
    if formula:
        curve["formula:formula"] = formula
    curve.update(specialist)
    efforts = sorted({r.get("effort") for r in records})
    frames = sorted({r.get("frames_mode") for r in records})
    subsets = sorted({it["subset"] for it in items.values()})
    out = dict(B=B, efforts=efforts, frames_modes=frames, subsets={})
    for s in subsets:
        out["subsets"][s] = subset_stats(curve, items, s, B, seed, s in by_variant)
        out["subsets"][s]["tool_use"] = tool_use([r for r in analysis.latest_records(records)
                                                  if items.get(r["clip_id"], {}).get("subset") == s])
    if test_stats:
        # the formula baseline answers once per clip, so its confusion counts are the test slice's gold counts
        golds = [g for k, n in test_stats["systems"]["formula:formula"]["confusion"].items()
                 for g in [k.split("|")[0]] * n]
        out["test_reference"] = dict(n_log=test_stats["n_log"], majority=majority(golds), systems={
            k: {m: test_stats["systems"][k][m] for m in ("log_acc", "notlog_recall")}
            for k in GEN_SYSTEMS if k in test_stats["systems"]})
    return out


def render_generalisation(res: dict) -> str:
    subs = res["subsets"]
    L = ["# Generalisation to the benchmark's other real subsets", "",
         f"Recorded Opus 5.5 runs at {'/'.join(res['efforts'])} effort ({'/'.join(res['frames_modes'])} frame "
         f"input), 2 option orders, vs the specialist (3 seeds) and the formula baseline on the same clips. "
         f"Scores are per clip; 95 % CIs from {res['B']} clip-bootstrap resamples.", "",
         "## Log accuracy per subset", ""]
    names = [n for n in GEN_SYSTEMS if any(n in s["systems"] for s in subs.values())]
    head = ["system"]
    if res.get("test_reference"):
        head.append(f"test slice ({res['test_reference']['n_log']} Log)")
    head += [f"{k} ({s['n_log']} Log)" for k, s in subs.items()]
    rows = []
    for n in names:
        row = [LABEL.get(n, n)]
        if res.get("test_reference"):
            row.append(pct(res["test_reference"]["systems"].get(n, {}).get("log_acc")))
        row += [pct(s["systems"].get(n, {}).get("log_acc")) for s in subs.values()]
        rows.append(row)
    def maj(m: dict) -> str:
        return (f"{m['acc']:.3f} (`{m['curve']}`)" if m["curve"] else
                f"{m['acc']:.3f} (any of {m['n_tied']} tied curves)")
    refs = [res["test_reference"]] if res.get("test_reference") else []
    rows.append(["Always the most frequent curve", *(maj(x["majority"]) for x in refs + list(subs.values()))])
    L += _table(head, rows)
    for k, s in subs.items():
        S = s["systems"]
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
            r = [LABEL.get(n, n), pct(x["log_acc"]), pct(x["log_top2"]), pct(x["log_family"]),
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
        rows = []
        for pk, d in s["pairs"].items():
            r = [pk, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", f"{d['p']:.4f}", f"{d['p_holm']:.4f}",
                 f"{d['a_only']} / {d['b_only']}"]
            if s.get("n_scenes"):
                r.insert(2, f"[{d['scene_ci'][0]:+.3f}, {d['scene_ci'][1]:+.3f}]")
            rows.append(r)
        L += _table(h, rows)
        if any("by_variant" in x for x in S.values()):
            vs = next(x["by_variant"] for x in S.values() if "by_variant" in x)
            L += ["", "By re-encoding variant (Log accuracy for Log variants, not-Log recall for the others):", ""]
            L += _table(["system", *(f"{v} ({d['n']}, {d['metric']})" for v, d in vs.items())],
                        [[LABEL.get(n, n), *(f"{S[n]['by_variant'][v]['value']:.3f}" for v in vs)]
                         for n in names if n in S])
        for n, x in S.items():
            if "vs_specialist" in x:
                v = x["vs_specialist"]
                L += ["", f"{LABEL.get(n, n)} agrees with specialist seed 0 on {v['agree_rate']:.0%} of {v['n']} "
                      f"Log calls; of {v['n_disagree']} disagreements the LLM was right {v['disagree_expert_right']}, "
                      f"the specialist {v['disagree_specialist_right']}, neither {v['disagree_both_wrong']}."]
        if s.get("tool_use"):
            L += ["", "Tool use per call (mean count; share of calls using the tool in brackets):", ""]
            L += [f"- **{LABEL.get(n, n)}** ({u['mean_tool_calls']:.1f} tool calls): " + ", ".join(
                f"{k} {t['mean']:.2f} ({t['share']:.0%})" for k, t in sorted(u["tools"].items(),
                                                                         key=lambda kv: -kv[1]["mean"]))
                  for n, u in s["tool_use"].items()]
        L += ["", "Most common answers on Log clips:", ""]
        L += [f"- **{LABEL.get(n, n)}**: " + ", ".join(f"{p} {c}" for p, c in S[n]["bias"]["top"])
              for n in names if n in S]
    return "\n".join(L) + "\n"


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
    return generalisation(records, formula, dict(specialist), items, a.boot, a.seed, test)


# ---------------------------------------------------------------- (b) reasoning effort
def parse_runs(specs: list[str]) -> dict[str, Path]:
    """['medium=path', 'high=path'] -> {effort: path}, in increasing effort."""
    runs = {}
    for s in specs:
        k, sep, v = s.partition("=")
        if not sep or k not in EFFORT_ORDER:
            raise SystemExit(f"--run wants EFFORT=PATH with EFFORT in {EFFORT_ORDER}, got {s!r}")
        runs[k] = Path(v)
    return dict(sorted(runs.items(), key=lambda kv: EFFORT_ORDER.index(kv[0])))


def _shared(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
    """The calls of a and b on (clip, option order) questions both answered: a partial run is paired fairly."""
    keys = {(c["clip"], c["rot"]) for c in a} & {(c["clip"], c["rot"]) for c in b}
    return [c for c in a if (c["clip"], c["rot"]) in keys], [c for c in b if (c["clip"], c["rot"]) in keys]


def question_agreement(a: list[dict], b: list[dict]) -> dict:
    """Same question (clip, option order) at two efforts: how often the answer is the same, who is right."""
    bm = {(c["clip"], c["rot"]): c for c in b}
    rows = [(c, bm[(c["clip"], c["rot"])]) for c in a if (c["clip"], c["rot"]) in bm and c["gold"] != "not_log"]
    ra = [x["pred"] in x["accept"] for x, _ in rows]
    rb = [y["pred"] in y["accept"] for _, y in rows]
    return dict(n=len(rows), same_answer=float(np.mean([x["pred"] == y["pred"] for x, y in rows])),
                both_right=sum(x and y for x, y in zip(ra, rb, strict=True)),
                a_only_right=sum(x and not y for x, y in zip(ra, rb, strict=True)),
                b_only_right=sum(y and not x for x, y in zip(ra, rb, strict=True)))


def _per_call(records: list[dict], field: str) -> dict[tuple, float]:
    """(task, clip, option order) -> a per-call cost measure; latency only for clean single-attempt calls."""
    out = {}
    for r in analysis.latest_records(records):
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


def _effort_key(name: str) -> tuple[int, int]:
    """Sort ``effort:arm`` systems by arm (ARMS order), then by increasing effort."""
    eff, arm = name.split(":")
    return (ARMS.index(arm) if arm in ARMS else len(ARMS), EFFORT_ORDER.index(eff))


def effort(runs: dict[str, list[dict]], B: int = 10000, seed: int = SEED, reference: str = "medium") -> dict:
    """Per effort and arm: accuracy with clip-bootstrap CIs, paired tests against ``reference`` on the questions
    both runs answered, answer agreement, per-call usage and paired cost ratios."""
    curve: dict[str, list[dict]] = {}
    absent: dict[str, list[dict]] = {}
    records: dict[str, list[dict]] = {}
    for eff, recs in runs.items():
        bad = {r.get("effort") for r in recs} - {eff}
        if bad:
            raise SystemExit(f"run labelled {eff} holds records at effort {sorted(map(str, bad))}")
        c, ab = analysis.agent_calls(recs)
        for name, calls in c.items():
            arm = name.split(":")[1]
            curve[f"{eff}:{arm}"] = calls
            absent[f"{eff}:{arm}"] = ab.get(name, [])
            records[f"{eff}:{arm}"] = [r for r in recs if analysis.system_name(r) == name]
    names = sorted(curve, key=_effort_key)
    res = analysis.analyse({n: curve[n] for n in names}, absent, B, seed, [])
    clips = {c["clip"] for calls in curve.values() for c in calls}
    log_clips = sorted({c["clip"] for calls in curve.values() for c in calls if c["gold"] != "not_log"})
    rng = np.random.default_rng(seed + 2)
    pairs, agree, ratios = {}, {}, {}
    for n in names:
        eff, arm = n.split(":")
        ref = f"{reference}:{arm}"
        if eff == reference or ref not in curve:
            continue
        a, b = _shared(curve[n], curve[ref])
        d = analysis.paired(analysis.clip_scores(a, log_clips)["correct"],
                            analysis.clip_scores(b, log_clips)["correct"], B, rng)
        d["n_questions"] = len([c for c in a if c["gold"] != "not_log"])
        pairs[f"{n} - {ref}"] = d
        agree[f"{n} ~ {ref}"] = question_agreement(a, b)
        ratios[n] = {f: paired_ratio(_per_call(records[n], f), _per_call(records[ref], f), B, rng)
                                  for f in COST_FIELDS}
    for d, p in zip(pairs.values(), analysis.holm([d["p"] for d in pairs.values()]), strict=True):
        d["p_holm"] = p
    usage = {n: next(iter(analysis.usage_stats(records[n], clips, set(log_clips)).values())) for n in names}
    keep = ("n_calls", "errors", "log_acc", "log_top2", "log_family", "notlog_recall", "macro_recall",
            "log_prior", "log_false_notlog", "bias", "absent", "rotation_consistency", "per_curve")
    ukeep = ("n_records", "calls", "errors", "retried", "waited", "latency_s", "tool_calls", "input_tokens",
             "output_tokens", "cost_usd")
    return dict(n_log=res["n_log"], n_notlog=res["n_notlog"], B=B, efforts=list(runs), reference=reference,
                gold_prior_share=res["gold_prior_share"],
                systems={n: {k: res["systems"][n][k] for k in keep} for n in names}, pairs=pairs,
                agreement=agree, ratios=ratios,
                usage={n: {k: usage[n][k] for k in ukeep} for n in names},
                total_cost_usd={n: (usage[n]["cost_usd"] or {}).get("total") for n in names})


def render_effort(res: dict) -> str:
    S, U = res["systems"], res["usage"]
    L = ["# Reasoning effort on the test slice: Claude Opus 5.5", "",
         f"{res['n_log']} Log and {res['n_notlog']} not-Log clips; efforts {', '.join(res['efforts'])}, 2 option "
         f"orders each; one score per clip, 95 % CIs from {res['B']} clip-bootstrap resamples.", "",
         "## Accuracy", "",
         *_table(["effort", "arm", "Log acc", "top-2", "macro recall", "not-Log recall", f"answers {analysis.PRIOR}",
                  "probe: abstains", "same answer across orders"],
                 [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n), pct(s["log_acc"]), pct(s["log_top2"]),
                   f"{s['macro_recall']:.3f}", pct(s["notlog_recall"]), pct(s["log_prior"]),
                   f"{s['absent']['abstain']:.3f}" if s.get("absent") else "-",
                   f"{s['rotation_consistency']:.2f}" if s["rotation_consistency"] is not None else "-"]
                  for n, s in S.items()]),
         "", f"## Paired against {res['reference']} effort (same clips and option orders)", "",
         f"p = paired bootstrap p; Holm over the {len(res['pairs'])} tests of this table. Questions = Log "
         "(clip, option order) pairs both runs answered; 'same answer' compares those questions one to one.", "",
         *_table(["a - b", "diff [95 % CI]", "p", "p (Holm)", "clips a better / b better", "Log questions",
                  "same answer", "only a right / only b right"],
                 [[k, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", f"{d['p']:.4f}", f"{d['p_holm']:.4f}",
                   f"{d['a_only']} / {d['b_only']}", str(d["n_questions"]),
                   f"{g['same_answer']:.3f}", f"{g['a_only_right']} / {g['b_only_right']}"]
                  for (k, d), g in zip(res["pairs"].items(), res["agreement"].values(), strict=True)]),
         "", "## Cost and latency per call (curve + curve_absent)", "",
         f"Median [quartiles]; latency over single-attempt calls of at most {analysis.WAIT_CAP_S:.0f} s "
         "(wall-clock: CLI start-up, model and tool time). Cost is the Claude Code CLI's list-price equivalent "
         "(subscription runs).", ""]

    L += _table(["effort", "arm", "calls", "latency s", "tool calls", "output tokens", "mean cost USD",
                 "total cost USD"],
                [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n), str(u["n_records"]),
                  _med(u["latency_s"], "{:.1f}"), _med(u["tool_calls"]), _med(u["output_tokens"]),
                  f"{u['cost_usd']['mean']:.3f}" if u["cost_usd"] else "-",
                  f"{u['cost_usd']['total']:.0f}" if u["cost_usd"] else "-"] for n, u in U.items()])
    L += _ratio_table(res, {"cost": "cost_usd_equiv", "output tokens": "output_tokens", "tool calls": "tool_calls",
                            "latency (clean calls)": "latency_s"})
    return "\n".join(L) + "\n"


def _med(d: dict | None, f: str = "{:.0f}") -> str:
    """``median [q25, q75]`` of an ``analysis._dist`` summary."""
    return "-" if not d else f"{f.format(d['median'])} [{f.format(d['q25'])}, {f.format(d['q75'])}]"


def _ratio_table(res: dict, fields: dict[str, str]) -> list[str]:
    """The paired ratios of ``res['ratios']`` (keyed by system, e.g. ``high:full``, because the key paths of
    docs/numbers.yml cannot contain ``/``) as a table of ``ratio [CI]`` per field."""
    def cell(r: dict | None) -> str:
        return "-" if r is None else f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
    return ["", f"Paired ratios of totals, each effort over {res['reference']} (over the calls both runs made; "
            "95 % CI resamples clips):", "",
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


def traces(dirs: dict[str, Path], B: int = 10000, seed: int = SEED, reference: str = "medium") -> dict:
    """Per effort and arm, from the per-call traces: model (API) time, thinking tokens, turns, CLI versions."""
    calls = defaultdict(dict)
    versions = defaultdict(Counter)
    for eff, d in dirs.items():
        for p in sorted(d.glob("*.jsonl")):
            t = trace_record(p)
            if t is None:
                continue
            calls[f"{eff}:{t['arm']}"][(t["task"], t["clip"], t["rot"])] = t
            versions[eff][t["version"]] += 1
    rng = np.random.default_rng(seed + 3)
    out = dict(efforts=list(dirs), reference=reference, versions={e: dict(v) for e, v in versions.items()},
               systems={}, ratios={})
    fields = ("api_s", "duration_s", "thinking", "output", "turns")
    for n in sorted(calls, key=_effort_key):
        c = calls[n].values()
        out["systems"][n] = dict(n=len(c), errors=sum(t["error"] for t in c),
                                 **{f: analysis._dist([t[f] for t in c if t[f] is not None]) for f in fields})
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
    L = ["# Reasoning effort on the test slice: what the per-call traces add", "",
         "From the Claude Code CLI's result message of each call: model (API) time excludes CLI start-up and tool "
         "execution; thinking tokens are part of the output tokens. CLI versions: " +
         "; ".join(f"{e}: " + ", ".join(f"{v} ({n} calls)" for v, n in vs.items())
                   for e, vs in res["versions"].items()) + ".", "",
         *_table(["effort", "arm", "calls", "model time s", "wall time s", "thinking tokens", "output tokens",
                  "turns"],
                 [[n.split(":")[0], ARM_LABEL.get(n.split(":")[1], n), str(s["n"]), med(s["api_s"], "{:.1f}"),
                   med(s["duration_s"], "{:.1f}"), med(s["thinking"]), med(s["output"]), med(s["turns"])]
                  for n, s in res["systems"].items()]),
         *_ratio_table(res, {"model time": "api_s", "thinking tokens": "thinking", "output tokens": "output"})]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figures
def figures(gen: dict | None, eff: dict | None, out: Path) -> list[Path]:
    """generalisation.png: Log accuracy per system on test / real_chart / reencode (small multiples);
    effort_test.png: Log accuracy and mean cost per call at each effort, per arm (two panels, one axis each)."""
    from camlog import figures as F
    plt = F.plt
    written = []
    if gen:
        ref = gen.get("test_reference")
        panels = [("test slice", ref["n_log"], ref["systems"], ref["majority"]["acc"])] if ref else []
        panels += [(k, s["n_log"], s["systems"], s["majority"]["acc"]) for k, s in gen["subsets"].items()]
        names = [n for n in GEN_SYSTEMS if any(n in p[2] for p in panels)][::-1]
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
        ax0.set_yticks(range(len(names)), [LABEL.get(n, n) for n in names], color=F.INK, fontsize=9)
        ax0.set_ylim(-1.15, len(names) - 0.3)
        fig.supxlabel("Accuracy on Log clips (95 % clip-bootstrap CI)", color=F.INK2, fontsize=9)
        fig.tight_layout()
        F._save(fig, out, "generalisation")
        written.append(out / "generalisation.png")
    if eff:
        efforts = eff["efforts"]
        color = dict(zip(efforts, ["#2a78d6", "#f47230", "#00b894"], strict=False))
        marker = dict(zip(efforts, ["o", "s", "^"], strict=False))
        arms = [a for a in ARMS if any(n.endswith(":" + a) for n in eff["systems"])][::-1]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 0.6 * len(arms) + 1.6), sharey=True, facecolor=F.SURFACE,
                                     gridspec_kw=dict(width_ratios=[1.3, 1]))
        off = {e: ((len(efforts) - 1) / 2 - i) * 0.22 for i, e in enumerate(efforts)}  # lowest effort on top
        for ax in (a1, a2):
            F._style(ax)
        for i, arm in enumerate(arms):
            for e in efforts:
                n = f"{e}:{arm}"
                if n not in eff["systems"]:
                    continue
                y = i + off[e]
                m, lo, hi = eff["systems"][n]["log_acc"]
                a1.plot([lo, hi], [y, y], color=color[e], linewidth=2, solid_capstyle="round")
                a1.plot(m, y, marker[e], color=color[e], markersize=8, markeredgecolor=F.SURFACE, markeredgewidth=2,
                        label=f"{e} effort" if i == 0 else None)
                c = eff["usage"][n]["cost_usd"]["mean"]
                a2.plot([0, c], [y, y], color=color[e], linewidth=2, solid_capstyle="round")
                a2.plot(c, y, marker[e], color=color[e], markersize=8, markeredgecolor=F.SURFACE, markeredgewidth=2)
                a2.text(c + 0.004, y, f"{c:.3f}", va="center", fontsize=8, color=F.INK)
        a1.set_yticks(range(len(arms)), [f"Opus, {ARM_LABEL[a]}" for a in arms], color=F.INK, fontsize=9)
        a1.set_xlim(0, max(s["log_acc"][2] for s in eff["systems"].values()) + 0.04)
        a2.set_xlim(0, max(u["cost_usd"]["mean"] for u in eff["usage"].values()) * 1.3)
        a1.set_xlabel("Accuracy on Log clips (95 % clip-bootstrap CI)", color=F.INK2, fontsize=9)
        a2.set_xlabel("Mean cost per call, USD (CLI list-price equivalent)", color=F.INK2, fontsize=9)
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
    e = sub.add_parser("effort", help="reasoning efforts on one split, paired on clips and option orders")
    e.add_argument("--run", action="append", required=True, metavar="EFFORT=PATH")
    e.add_argument("--reference", default="medium", help="the effort every other one is paired against")
    t = sub.add_parser("traces", help="per-call traces of the effort runs: model time, thinking tokens")
    t.add_argument("--run", action="append", required=True, metavar="EFFORT=TRACE_DIR")
    t.add_argument("--reference", default="medium")
    for p in (g, e, t):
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
    elif a.cmd == "traces":
        res = traces(parse_runs(a.run), a.boot, a.seed, a.reference)
        _write(a.out, res, render_traces(res))
    else:
        gen, eff = (json.loads(p.read_text()) if p else None for p in (a.generalisation, a.effort))
        for p in figures(gen, eff, a.out):
            print(p)


if __name__ == "__main__":
    main()
