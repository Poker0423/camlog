"""Clip-level statistics for the real-footage curve task: bootstrap CIs, paired tests and error analysis.

All systems are reduced to one score per clip (the mean over option-order rotations for LLM arms, over seeds for
the specialist), so every comparison is paired on the same clips and the bootstrap resamples clips, not calls.

    python -m camlog.analysis --split test \
        --agent runs/test/test__opus_med.jsonl --formula runs/test/test__formula.jsonl \
        --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \
        --out runs/analysis/test

Writes <out>.json (all numbers) and <out>.md (report tables). ``--usage`` adds per-system coverage (missing and
failed calls), latency, tool-call and token statistics read from the agent records; ``--rotation N`` keeps only
option order N of the LLM arms (to compare a one-order run with a two-order run on identical prompts);
``--exclude SYSTEM`` (e.g. ``sol:view``) drops a system that did not finish (a partial arm would be scored on a
biased clip subset).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPECIAL = ("not_log", "undetermined")
# The curve the LLMs fall back on without evidence (docs/findings_test.md, finding 4); its answer share on Log clips,
# next to its gold share, measures that prior.
PRIOR = "sony_slog3"
MODEL_SHORT = {"claude-opus-5-5": "opus", "gpt-6.2-sol": "sol"}
ARM_ORDER = ("view", "measure", "full", "expert")
# camlog.agent_cli's default --timeout. A call's latency_s is wall-clock from its first attempt to its record and
# includes retry back-off and usage-guard pauses (hours when a subscription cap was hit); a latency above the
# timeout therefore cannot be model time and is reported as a wait, not averaged in.
WAIT_CAP_S = 1500.0


def family(cid: str | None) -> str:
    if cid is None:
        return "none"
    return cid if cid in SPECIAL else cid.split("_")[0]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- loading: one list of calls per system
def system_name(r: dict) -> str:
    """'opus:full' from model 'claude-opus-5-5' and tier 'cc_full' (the tier prefix names the backend)."""
    return f"{MODEL_SHORT.get(r['model'], r['model'])}:{r['tier'].split('_', 1)[1]}"


def load_agent(path: Path) -> tuple[dict, dict]:
    """-> curve calls and curve_absent calls, keyed by system name ('opus:full')."""
    return agent_calls(_jsonl(path))


def latest_records(records: list[dict]) -> list[dict]:
    """Keep the last record per (system, task, clip, option order), in file order; dry runs are dropped.

    ``camlog.agent_cli`` appends a fresh record when a resumed run retries a failed call, so an output file can hold
    an error record and its retry for the same question. Scoring both would count the retried question twice (once
    as wrong); ``camlog.summary`` keeps the latest record too.
    """
    last: dict[tuple, int] = {}
    kept = [r for r in records if not r.get("dry_run")]
    for i, r in enumerate(kept):
        last[(system_name(r), r["task"], r["clip_id"], r.get("rotation"))] = i
    return [kept[i] for i in sorted(last.values())]


def agent_calls(records: list[dict]) -> tuple[dict, dict]:
    """Agent records -> curve calls and curve_absent calls, keyed by system name.

    Dry runs are skipped and only the latest record of each question is scored (``latest_records``).
    """
    curve, absent = defaultdict(list), defaultdict(list)
    for r in latest_records(records):
        name = system_name(r)
        call = dict(clip=r["clip_id"], gold=r["gold"]["primary"], accept=r["accept_ids"], pred=r.get("choice_id"),
                    top2=r.get("top2_ids") or [], err=bool(r.get("error")), rot=r.get("rotation"))
        (curve if r["task"] == "curve" else absent)[name].append(call)
    return dict(curve), dict(absent)


def load_formula(path: Path) -> list[dict]:
    return [dict(clip=r["clip_id"], gold=r["gold"]["primary"], accept=r["accept_ids"], pred=r.get("choice_id"),
                 top2=r.get("top2_ids") or [], err=bool(r.get("error")), rot=0)
            for r in _jsonl(path) if r["task"] == "curve"]


def load_specialist(run_dirs: list[Path], split: str, preds: str | None = None) -> dict[str, list[dict]]:
    """Each seed's predictions as ``specialist:<run dir name>``, plus ``specialist:seeds`` pooling them all.

    Reads ``preds_real_<split>.jsonl`` from each run directory, or the file named by ``preds`` (the benchmark's
    other subsets are stored as ``preds_<subset>.jsonl``). Systems are named by the directory's base name, so two
    runs with the same name would overwrite each other; that is refused instead.
    """
    names = [d.name for d in run_dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"specialist run directories must have distinct names, got {[str(d) for d in run_dirs]}")
    out, pooled = {}, []
    for i, d in enumerate(run_dirs):
        calls = [dict(clip=r["clip_id"], gold=r["gold"], accept=r["accept"], pred=r["pred"], top2=r["top2"],
                      err=False, rot=i, probs=r["probs"]) for r in _jsonl(d / (preds or f"preds_real_{split}.jsonl"))]
        out[f"specialist:{d.name}"] = calls
        pooled += calls
    if len(run_dirs) > 1:
        out["specialist:seeds"] = pooled
    return out


# ---------------------------------------------------------------- per-clip scores
def clip_scores(calls: list[dict], clips: list[str]) -> dict[str, np.ndarray]:
    """Per-clip mean of several indicators over the calls of that clip (NaN if the clip has none)."""
    keys = ("correct", "top2", "family", "pred_notlog", "pred_undet", "pred_prior")
    acc = {k: defaultdict(list) for k in keys}
    for c in calls:
        acc["correct"][c["clip"]].append(c["pred"] in c["accept"])
        acc["top2"][c["clip"]].append(any(p in c["accept"] for p in c["top2"][:2]) or c["pred"] in c["accept"])
        acc["family"][c["clip"]].append(family(c["pred"]) in {family(a) for a in c["accept"]})
        acc["pred_notlog"][c["clip"]].append(c["pred"] == "not_log")
        acc["pred_undet"][c["clip"]].append(c["pred"] == "undetermined")
        acc["pred_prior"][c["clip"]].append(c["pred"] == PRIOR)
    return {k: np.array([np.mean(v[c]) if v[c] else np.nan for c in clips]) for k, v in acc.items()}


def boot_ci(x: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95 % percentile CI of x over clip resamples idx (B x n)."""
    m = np.nanmean(x[idx], axis=1)
    return float(np.nanmean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator) -> dict:
    """Difference a - b on the clips both systems answered: mean, 95 % CI, two-sided bootstrap p."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    if not len(d):
        raise ValueError("paired test: the two systems share no answered clip")
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                p=float(min(1.0, max(p, 1 / len(m)))), n=int(ok.sum()),
                a_only=int(((a > b) & ok).sum()), b_only=int(((b > a) & ok).sum()))


def sign_flip(a: np.ndarray, b: np.ndarray, n_perm: int, rng: np.random.Generator) -> dict:
    """Paired sign-flip permutation test of mean(a - b) = 0 on the clips both systems answered.

    A second opinion on ``paired``: its p inverts a bootstrap CI centred on the observed difference, which is an
    approximation. Under the null of exchangeable systems each clip's difference is symmetric around 0, so
    flipping its sign at random gives the null distribution of the mean without a normal or bootstrap
    approximation. Two-sided, with the +1 correction that keeps a Monte Carlo p valid (never 0).
    """
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    obs = abs(d.mean()) if len(d) else 0.0
    hits = 0
    for start in range(0, n_perm, 10000):          # chunks bound the memory of the (perm x clips) sign matrix
        k = min(10000, n_perm - start)
        signs = rng.integers(0, 2, (k, len(d))) * 2 - 1
        hits += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum())
    return dict(diff=float(d.mean()) if len(d) else 0.0, p=(hits + 1) / (n_perm + 1), n=int(ok.sum()),
                n_perm=n_perm)


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order.

    The report runs several paired tests on the same clips; a raw p < 0.05 in one of nine tests is weak
    evidence. Holm's step-down adjustment controls the family-wise error rate over all of them without
    assuming independence (Holm 1979), and is uniformly more powerful than plain Bonferroni.
    """
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        out[i] = running
    return out


# ---------------------------------------------------------------- error analysis
def confusion(calls: list[dict]) -> Counter:
    return Counter((c["gold"], c["pred"] or "ERR") for c in calls)


def per_curve_recall(calls: list[dict]) -> dict[str, float]:
    tot, hit = Counter(), Counter()
    for c in calls:
        tot[c["gold"]] += 1
        hit[c["gold"]] += c["pred"] in c["accept"]
    return {g: hit[g] / tot[g] for g in tot}


def top_confusions(calls: list[dict], k: int = 8) -> list[tuple[str, str, int, float]]:
    conf, tot = confusion(calls), Counter(c["gold"] for c in calls)
    off = [(g, p, n, n / tot[g]) for (g, p), n in conf.items() if g != p and g != "not_log"]
    return sorted(off, key=lambda t: -t[2])[:k]


def pred_bias(calls: list[dict]) -> dict:
    """How concentrated the predictions on Log clips are (a model that always answers the same curve)."""
    preds = Counter(c["pred"] or "ERR" for c in calls if c["gold"] != "not_log")
    n = sum(preds.values())
    p = np.array(list(preds.values())) / n
    return dict(top=preds.most_common(3), top_share=preds.most_common(1)[0][1] / n,
                entropy_bits=float(-(p * np.log2(p)).sum()), n_distinct=len(preds))


def rotation_consistency(calls: list[dict]) -> float | None:
    by = defaultdict(list)
    for c in calls:
        by[c["clip"]].append(c["pred"])
    multi = [v for v in by.values() if len(v) > 1]
    return float(np.mean([len(set(v)) == 1 for v in multi])) if multi else None


def expert_vs_specialist(expert: list[dict], spec: list[dict]) -> dict:
    sp = {c["clip"]: c["pred"] for c in spec}
    rows = [(c, sp[c["clip"]]) for c in expert if c["clip"] in sp and c["gold"] != "not_log"]
    agree = [c for c, s in rows if c["pred"] == s]
    dis = [(c, s) for c, s in rows if c["pred"] != s]
    return dict(n=len(rows), agree_rate=len(agree) / len(rows),
                acc_when_agree=float(np.mean([c["pred"] in c["accept"] for c in agree])) if agree else None,
                n_disagree=len(dis),
                disagree_expert_right=sum(c["pred"] in c["accept"] for c, _ in dis),
                disagree_specialist_right=sum(s in c["accept"] for c, s in dis),
                disagree_both_wrong=sum(c["pred"] not in c["accept"] and s not in c["accept"] for c, s in dis))


def model_agreement(a: list[dict], b: list[dict]) -> dict | None:
    """How often two LLM systems give the same answer on the same Log question, and who is right when they differ.

    Calls are matched on (clip, option order), so a two-order run is compared with a one-order run only on the
    order both saw (identical prompts). Returns None if the two share no Log question.
    """
    bm = {(c["clip"], c["rot"]): c for c in b if c["gold"] != "not_log"}
    rows = [(c, bm[(c["clip"], c["rot"])]) for c in a if c["gold"] != "not_log" and (c["clip"], c["rot"]) in bm]
    if not rows:
        return None
    right = [(x["pred"] in x["accept"], y["pred"] in y["accept"]) for x, y in rows]
    agree = [x["pred"] == y["pred"] for x, y in rows]
    return dict(n=len(rows), rotations=sorted({x["rot"] for x, _ in rows}),
                agree_rate=float(np.mean(agree)),
                acc_when_agree=float(np.mean([ra for (ra, _), g in zip(right, agree, strict=True) if g]))
                if any(agree) else None,
                both_right=sum(ra and rb for ra, rb in right), a_only_right=sum(ra and not rb for ra, rb in right),
                b_only_right=sum(rb and not ra for ra, rb in right),
                both_wrong=sum(not ra and not rb for ra, rb in right))


def model_pairs(names: list[str]) -> list[tuple[str, str]]:
    """Every (a, b) of LLM systems with the same arm and different models, a after b in ``sort_key`` order."""
    llm = sorted((n for n in names if n.split(":")[0] not in ("formula", "specialist")), key=sort_key)
    return [(a, b) for i, b in enumerate(llm) for a in llm[i + 1:]
            if a.split(":")[1] == b.split(":")[1] and a.split(":")[0] != b.split(":")[0]]


# ---------------------------------------------------------------- coverage, latency, tool use, tokens
def tokens(usage: dict | None) -> dict:
    """Normalise one record's ``usage`` to input (all prompt tokens), cached, output and reasoning tokens.

    The two CLIs report session totals in different conventions: Claude Code (Anthropic) counts uncached input,
    cache writes and cache reads as disjoint fields; Codex (OpenAI) reports ``input_tokens`` with
    ``cached_input_tokens`` as a subset. Reasoning/thinking tokens are part of the output count in both. Missing
    fields (e.g. the nested thinking count dropped by ``camlog.results export``) give None, not 0.
    """
    u = usage or {}
    if not u:
        return dict(input=None, cached=None, output=None, reasoning=None)
    if "cached_input_tokens" in u:
        inp, cached, reasoning = u.get("input_tokens"), u.get("cached_input_tokens"), u.get("reasoning_output_tokens")
    else:
        parts = [u.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        inp = sum(x for x in parts if x is not None) if any(x is not None for x in parts) else None
        cached = u.get("cache_read_input_tokens")
        reasoning = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    return dict(input=inp, cached=cached, output=u.get("output_tokens"), reasoning=reasoning)


def _dist(x: list[float]) -> dict | None:
    """Median, quartiles, 90th percentile, mean and max of x (None if empty)."""
    if not x:
        return None
    a = np.asarray(x, float)
    q25, q50, q75, q90 = np.percentile(a, [25, 50, 75, 90])
    return dict(n=len(a), median=float(q50), q25=float(q25), q75=float(q75), p90=float(q90),
                mean=float(a.mean()), max=float(a.max()), total=float(a.sum()))


def usage_stats(records: list[dict], clips: set[str], log_clips: set[str], wait_cap: float = WAIT_CAP_S) -> dict:
    """Per agent system: coverage against the analysed clips, retries, latency, tool calls, tokens and cost.

    Coverage expects one ``curve`` call per clip and one ``curve_absent`` call per Log clip for each option order
    the run used (``n_rotations``), so missing records show up as a shortfall instead of silently shrinking n.
    Latency statistics use only calls that needed one attempt and finished within ``wait_cap`` seconds; the
    others are counted, because their wall-clock includes retry back-off or usage-cap pauses.
    """
    by = defaultdict(list)
    for r in records:
        if not r.get("dry_run") and r["clip_id"] in clips:
            by[system_name(r)].append(r)
    out = {}
    for name in sorted(by, key=sort_key):
        rs = by[name]
        rots = sorted({r.get("rotation") for r in rs})
        n_rot = max(len(rots), max((r.get("n_rotations") or 1) for r in rs))
        got = Counter((r["task"], r["clip_id"], r.get("rotation")) for r in rs)
        tasks = Counter(r["task"] for r in rs)
        expected = {"curve": len(clips) * len(rots), "curve_absent": len(log_clips) * len(rots)}
        retried = [r for r in rs if (r.get("attempts") or 1) > 1]
        waited = [r for r in rs if (r.get("attempts") or 1) == 1 and (r.get("latency_s") or 0) > wait_cap]
        clean = [r for r in rs if (r.get("attempts") or 1) == 1 and r.get("latency_s") is not None
                 and r["latency_s"] <= wait_cap]
        tools = [len(r.get("tool_calls") or []) for r in rs]
        per_tool = Counter(t for r in rs for t in (r.get("tool_calls") or []))
        tok = [tokens(r.get("usage")) for r in rs]
        costs = [r["cost_usd_equiv"] for r in rs if r.get("cost_usd_equiv") is not None]
        out[name] = dict(
            n_records=len(rs), transport=sorted({str(r.get("transport")) for r in rs}),
            rotations=rots, n_rotations=n_rot,
            calls={t: dict(got=tasks.get(t, 0), expected=expected[t]) for t in expected},
            duplicates=sum(n - 1 for n in got.values() if n > 1),
            errors=sum(bool(r.get("error")) for r in rs),
            unparsed=sum(r.get("parse_status") not in (None, "json") for r in rs),
            no_answer=sum(r.get("choice_id") is None for r in rs),
            retried=len(retried), waited=len(waited),
            latency_s=_dist([r["latency_s"] for r in clean]),
            tool_calls=_dist(tools), zero_tool_calls=sum(t == 0 for t in tools),
            tool_mix={t: n / len(rs) for t, n in per_tool.most_common()},
            **{f"{k}_tokens": _dist([t[k] for t in tok if t[k] is not None]) for k in
               ("input", "cached", "output", "reasoning")},
            cost_usd=_dist(costs), n_cost=len(costs))
    return out


def render_usage(U: dict, wait_cap: float = WAIT_CAP_S) -> str:
    """Markdown tables for usage_stats(): coverage first (what is missing or failed), then cost and latency."""
    def med(d: dict | None, f: str = "{:.0f}") -> str:
        return "-" if d is None else f"{f.format(d['median'])} [{f.format(d['q25'])}, {f.format(d['q75'])}]"

    def mean(d: dict | None, f: str = "{:.0f}") -> str:
        return "-" if d is None else f.format(d["mean"])

    L = ["", "## Coverage of the agent runs", "",
         "Expected = one `curve` call per clip and one `curve_absent` call per Log clip, per option order. "
         "Retried = needed a second attempt after an error; errors = still failed after the retries.", "",
         "| system | transport | option orders (kept / run) | curve calls | curve_absent calls | duplicates | errors | "
         "unparsed | no answer | retried |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, u in U.items():
        c = u["calls"]
        L.append(f"| {n} | {', '.join(u['transport'])} | {len(u['rotations'])} / {u['n_rotations']} | "
                 f"{c['curve']['got']} / "
                 f"{c['curve']['expected']} | {c['curve_absent']['got']} / {c['curve_absent']['expected']} | "
                 f"{u['duplicates']} | {u['errors']} | {u['unparsed']} | {u['no_answer']} | {u['retried']} |")
    L += ["", "## Latency, tool use, tokens and cost per call (curve + curve_absent)", "",
          f"Median [quartiles] over calls. Latency is wall-clock per call (CLI start-up, model and tool time) "
          f"over calls that needed one attempt and took at most {wait_cap:.0f} s; *waits* counts single-attempt "
          f"calls above that, whose clock includes a usage-cap pause. Tokens are session totals as each CLI "
          f"reports them (input includes cached prompt tokens; output includes reasoning). Cost is the CLI's "
          f"list-price estimate; the Codex CLI reports none.", "",
          "| system | latency s | waits | tool calls | mean tool calls | max tool calls | input tokens (k) | "
          "cached share | output tokens | mean cost USD |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, u in U.items():
        it, ct = u["input_tokens"], u["cached_tokens"]
        share = "-" if not (it and ct and it["total"]) else f"{ct['total'] / it['total']:.2f}"
        k = None if it is None else {q: it[q] / 1000 for q in ("median", "q25", "q75")}
        cost = "not recorded" if not u["n_cost"] else f"{u['cost_usd']['mean']:.3f} (n={u['n_cost']})"
        L.append(f"| {n} | {med(u['latency_s'], '{:.1f}')} | {u['waited']} | {med(u['tool_calls'])} | "
                 f"{mean(u['tool_calls'], '{:.1f}')} | {u['tool_calls']['max']:.0f} | {med(k, '{:.1f}')} | {share} | "
                 f"{med(u['output_tokens'])} | {cost} |")
    L += ["", "## Tool mix (mean calls per record)", ""]
    for n, u in U.items():
        L.append(f"- **{n}**: " + ", ".join(f"{t} {m:.1f}" for t, m in u["tool_mix"].items()))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def sort_key(name: str) -> tuple:
    who, arm = name.split(":")
    order = {"formula": 0, "specialist": 1}.get(who, 2)
    return (order, who, ARM_ORDER.index(arm) if arm in ARM_ORDER else 9, arm)


def analyse(curve: dict[str, list[dict]], absent: dict[str, list[dict]], B: int, seed: int,
            pairs: list[tuple[str, str]]) -> dict:
    clips = sorted({c["clip"] for calls in curve.values() for c in calls})
    gold = {c["clip"]: c["gold"] for calls in curve.values() for c in calls}
    log_clips = [c for c in clips if gold[c] != "not_log"]
    neg_clips = [c for c in clips if gold[c] == "not_log"]
    rng = np.random.default_rng(seed)
    idx_log = rng.integers(0, len(log_clips), (B, len(log_clips)))
    # a subset without not-Log clips (the benchmark's real_chart) has no not-Log recall; drawing no indices for it
    # keeps the random stream, and so every CI, identical to earlier runs on sets that have both kinds
    idx_neg = rng.integers(0, len(neg_clips), (B, len(neg_clips))) if neg_clips else None
    res = dict(n_clips=len(clips), n_log=len(log_clips), n_notlog=len(neg_clips), B=B,
               gold_prior_share=float(np.mean([gold[c] == PRIOR for c in log_clips])), systems={}, pairs={})
    scores = {}
    for name in sorted(curve, key=sort_key):
        calls = curve[name]
        sl, sn = clip_scores(calls, log_clips), clip_scores(calls, neg_clips)
        scores[name] = sl
        log_calls = [c for c in calls if c["gold"] != "not_log"]
        s = dict(n_calls=len(calls), errors=sum(c["err"] for c in calls),
                 log_acc=boot_ci(sl["correct"], idx_log), log_top2=boot_ci(sl["top2"], idx_log),
                 log_family=boot_ci(sl["family"], idx_log),
                 log_false_notlog=boot_ci(sl["pred_notlog"], idx_log),
                 log_undetermined=boot_ci(sl["pred_undet"], idx_log), log_prior=boot_ci(sl["pred_prior"], idx_log),
                 notlog_recall=boot_ci(sn["pred_notlog"], idx_neg) if neg_clips else None,
                 macro_recall=float(np.mean(list(per_curve_recall(log_calls).values()))),
                 per_curve=per_curve_recall(calls), top_confusions=top_confusions(calls),
                 bias=pred_bias(calls), rotation_consistency=rotation_consistency(calls),
                 confusion={f"{g}|{p}": n for (g, p), n in confusion(calls).items()})
        if name in absent:
            a = absent[name]
            s["absent"] = dict(n=len(a), abstain=float(np.mean([c["pred"] == "undetermined" for c in a])),
                               chose_notlog=float(np.mean([c["pred"] == "not_log" for c in a])),
                               top_wrong=Counter(c["pred"] for c in a).most_common(3))
        res["systems"][name] = s
    for a, b in pairs:
        if a in scores and b in scores:
            res["pairs"][f"{a} - {b}"] = paired(scores[a]["correct"], scores[b]["correct"], B, rng)
    for d, p_adj in zip(res["pairs"].values(), holm([d["p"] for d in res["pairs"].values()]), strict=True):
        d["p_holm"] = p_adj
    spec = curve.get("specialist:camera_both")
    for name in curve:
        if name.endswith(":expert") and spec:
            res["systems"][name]["vs_specialist"] = expert_vs_specialist(curve[name], spec)
    agreement = {f"{a} ~ {b}": model_agreement(curve[a], curve[b]) for a, b in model_pairs(list(curve))}
    res["agreement"] = {k: v for k, v in agreement.items() if v is not None}
    return res


def pct(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if t else "-"


def render(res: dict, title: str) -> str:
    S = res["systems"]
    L = [f"# {title}", "",
         f"{res['n_log']} Log clips, {res['n_notlog']} not-Log (graded) clips. Scores are per clip (mean over "
         f"option-order rotations or seeds); 95 % CIs from {res['B']} clip-bootstrap resamples.", ""]
    if res.get("excluded"):
        L += ["Not scored (incomplete run): " + "; ".join(
            f"{k} (`curve` answers for {x['curve_clips']} of {res['n_clips']} clips, `curve_absent` for "
            f"{x['absent_clips']} of {res['n_log']} Log clips)" for k, x in res["excluded"].items()) + ".", ""]
    L += ["## Accuracy on Log clips", "",
          "| system | acc | top-2 | right brand | macro recall | not-Log recall | Log called not-Log | errors |",
          "|---|---|---|---|---|---|---|---|"]
    for n, s in S.items():
        L.append(f"| {n} | {pct(s['log_acc'])} | {pct(s['log_top2'])} | {pct(s['log_family'])} | "
                 f"{s['macro_recall']:.3f} | {pct(s['notlog_recall'])} | {pct(s['log_false_notlog'])} | "
                 f"{s['errors']} |")
    L += ["", "## Paired differences in Log accuracy (same clips)", "",
          f"p = two-sided paired bootstrap p (floored at 1/{res['B']}); p (Holm) = Holm-Bonferroni adjusted over "
          f"all {len(res['pairs'])} tests in this table.", "",
          "| a - b | diff | 95 % CI | p | p (Holm) | clips a better / b better |", "|---|---|---|---|---|---|"]
    for k, d in res["pairs"].items():
        L.append(f"| {k} | {d['diff']:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] | {d['p']:.4f} | "
                 f"{d['p_holm']:.4f} | {d['a_only']} / {d['b_only']} |")
    L += ["", "## Abstention probe (true curve removed; correct answer = undetermined)", "",
          "| system | abstain | chose not-Log | most common answers |", "|---|---|---|---|"]
    for n, s in S.items():
        if "absent" in s:
            a = s["absent"]
            L.append(f"| {n} | {a['abstain']:.3f} | {a['chose_notlog']:.3f} | "
                     + ", ".join(f"{p} {c}" for p, c in a["top_wrong"]) + " |")
    L += ["", "## Prediction bias and stability on Log clips", "",
          "| system | most common answers | top share | entropy (bits) | distinct | same answer across orders |",
          "|---|---|---|---|---|---|"]
    for n, s in S.items():
        b, rc = s["bias"], s["rotation_consistency"]
        L.append(f"| {n} | " + ", ".join(f"{p} {c}" for p, c in b["top"]) +
                 f" | {b['top_share']:.2f} | {b['entropy_bits']:.2f} | {b['n_distinct']} | "
                 f"{'-' if rc is None else f'{rc:.2f}'} |")
    L += ["", "## Prior and abstention on Log clips (the true curve is offered)", "",
          f"Share of Log clips answered `{PRIOR}` (gold share {res['gold_prior_share']:.3f}) and `undetermined`, "
          "with 95 % clip-bootstrap CIs.", "",
          f"| system | answers {PRIOR} | answers undetermined |", "|---|---|---|"]
    for n, s in S.items():
        L.append(f"| {n} | {pct(s['log_prior'])} | {pct(s['log_undetermined'])} |")
    if res.get("agreement"):
        L += ["", "## Agreement between models (same arm, same Log question and option order)", "",
              "| a ~ b | Log questions | same answer | acc when same | both right | only a right | only b right | "
              "both wrong |", "|---|---|---|---|---|---|---|---|"]
        for k, g in res["agreement"].items():
            acc = "-" if g["acc_when_agree"] is None else f"{g['acc_when_agree']:.3f}"
            L.append(f"| {k} | {g['n']} | {g['agree_rate']:.3f} | {acc} | {g['both_right']} | {g['a_only_right']} | "
                     f"{g['b_only_right']} | {g['both_wrong']} |")
    for n, s in S.items():
        if "vs_specialist" in s:
            v = s["vs_specialist"]
            L += ["", f"## {n} vs the specialist it was offered", "",
                  f"Agrees on {v['agree_rate']:.0%} of {v['n']} Log calls (accuracy when agreeing "
                  f"{v['acc_when_agree']:.3f}). Of {v['n_disagree']} disagreements: the LLM was right "
                  f"{v['disagree_expert_right']}, the specialist was right {v['disagree_specialist_right']}, "
                  f"both wrong {v['disagree_both_wrong']}."]
    golds = sorted({g for s in S.values() for g in s["per_curve"]})
    L += ["", "## Recall per gold curve", "", "| gold | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for g in golds:
        L.append(f"| {g} | " + " | ".join(f"{s['per_curve'].get(g, float('nan')):.2f}" for s in S.values()) + " |")
    L += ["", "## Most frequent confusions (Log clips; share of that gold curve's calls)", ""]
    for n, s in S.items():
        L.append(f"- **{n}**: " + "; ".join(f"{g} -> {p} {r:.0%}" for g, p, _, r in s["top_confusions"][:6]))
    return "\n".join(L) + "\n"


DEFAULT_PAIRS = [("opus:full", "opus:view"), ("opus:expert", "opus:full"), ("opus:expert", "opus:view"),
                 ("opus:expert", "specialist:seeds"), ("opus:expert", "specialist:camera_both"),
                 ("specialist:seeds", "formula:formula"),
                 ("opus:view", "formula:formula"), ("specialist:seeds", "opus:view"),
                 ("specialist:seeds", "opus:full"),
                 ("sol:full", "sol:view"), ("sol:expert", "sol:full"), ("sol:expert", "sol:view"),
                 ("sol:view", "opus:view"), ("sol:full", "opus:full"), ("sol:expert", "opus:expert")]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", help="real_<split> specialist predictions to load")
    ap.add_argument("--agent", nargs="*", default=[], type=Path)
    ap.add_argument("--formula", type=Path)
    ap.add_argument("--specialist", nargs="*", default=[], type=Path)
    ap.add_argument("--only-clips", type=Path, help="restrict to clips of this annotations jsonl")
    ap.add_argument("--rotation", type=int, help="keep only this option order of the LLM arms")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="SYSTEM",
                    help="drop these systems from the scores (e.g. an unfinished arm, sol:view); --usage still "
                         "lists their coverage")
    ap.add_argument("--usage", action="store_true",
                    help="add coverage, latency, tool-call and token tables from the agent records")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    records: list[dict] = []
    for p in a.agent:            # one pool over all files, so a system split over several files is scored whole
        records += [r for r in _jsonl(p) if a.rotation is None or r.get("rotation") == a.rotation]
    curve, absent = agent_calls(records)     # scores the latest record per question; --usage still sees duplicates
    if a.formula:
        curve["formula:formula"] = load_formula(a.formula)
    if a.specialist:
        curve.update(load_specialist(a.specialist, a.split))
    if a.only_clips:
        keep = {json.loads(line).get("clip_id") for line in a.only_clips.read_text().splitlines() if line.strip()}
        curve = {k: [c for c in v if c["clip"] in keep] for k, v in curve.items()}
        absent = {k: [c for c in v if c["clip"] in keep] for k, v in absent.items()}
    unknown = sorted(set(a.exclude) - set(curve))
    if unknown:
        ap.error(f"--exclude: no such system {unknown} (have {sorted(curve, key=sort_key)})")
    def n_clips(calls: list[dict]) -> int:
        return len({c["clip"] for c in calls})

    excluded = {k: dict(curve_clips=n_clips(curve[k]), absent_clips=n_clips(absent.get(k, [])))
                for k in sorted(a.exclude, key=sort_key)}
    curve = {k: v for k, v in curve.items() if k not in excluded}
    absent = {k: v for k, v in absent.items() if k not in excluded}
    res = analyse(curve, absent, a.boot, a.seed, DEFAULT_PAIRS)
    res["excluded"] = excluded
    title = f"CameraLogBench real {a.split}: statistics"
    if a.rotation is not None:
        title += f" (LLM arms: option order {a.rotation} only)"
    md = render(res, title)
    if a.usage:
        clips = {c["clip"] for calls in curve.values() for c in calls}
        log_clips = {c["clip"] for calls in curve.values() for c in calls if c["gold"] != "not_log"}
        res["usage"] = usage_stats(records, clips, log_clips)
        md += render_usage(res["usage"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text(md)
    print(a.out.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
