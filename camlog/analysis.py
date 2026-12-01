"""Clip-level statistics for the real-footage curve task: bootstrap CIs, paired tests and error analysis.

All systems are reduced to one score per clip (the mean over option-order rotations for LLM arms, over seeds for
the specialist), so every comparison is paired on the same clips and the bootstrap resamples clips, not calls.

    python -m camlog.analysis --split test \
        --agent runs/test/test__opus_med.jsonl --formula runs/test/test__formula.jsonl \
        --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \
        --out runs/analysis/test

Writes <out>.json (all numbers) and <out>.md (report tables).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPECIAL = ("not_log", "undetermined")
MODEL_SHORT = {"claude-opus-5-5": "opus", "gpt-6.2-sol": "sol"}
ARM_ORDER = ("view", "measure", "full", "expert")


def family(cid: str | None) -> str:
    if cid is None:
        return "none"
    return cid if cid in SPECIAL else cid.split("_")[0]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- loading: one list of calls per system
def load_agent(path: Path) -> tuple[dict, dict]:
    """-> curve calls and curve_absent calls, keyed by system name ('opus:full')."""
    curve, absent = defaultdict(list), defaultdict(list)
    for r in _jsonl(path):
        if r.get("dry_run"):
            continue
        arm = r["tier"].split("_", 1)[1]
        name = f"{MODEL_SHORT.get(r['model'], r['model'])}:{arm}"
        call = dict(clip=r["clip_id"], gold=r["gold"]["primary"], accept=r["accept_ids"], pred=r.get("choice_id"),
                    top2=r.get("top2_ids") or [], err=bool(r.get("error")), rot=r.get("rotation"))
        (curve if r["task"] == "curve" else absent)[name].append(call)
    return dict(curve), dict(absent)


def load_formula(path: Path) -> list[dict]:
    return [dict(clip=r["clip_id"], gold=r["gold"]["primary"], accept=r["accept_ids"], pred=r.get("choice_id"),
                 top2=r.get("top2_ids") or [], err=bool(r.get("error")), rot=0)
            for r in _jsonl(path) if r["task"] == "curve"]


def load_specialist(run_dirs: list[Path], split: str) -> dict[str, list[dict]]:
    out, pooled = {}, []
    for i, d in enumerate(run_dirs):
        calls = [dict(clip=r["clip_id"], gold=r["gold"], accept=r["accept"], pred=r["pred"], top2=r["top2"],
                      err=False, rot=i, probs=r["probs"]) for r in _jsonl(d / f"preds_real_{split}.jsonl")]
        out[f"specialist:{d.name}"] = calls
        pooled += calls
    if len(run_dirs) > 1:
        out["specialist:seeds"] = pooled
    return out


# ---------------------------------------------------------------- per-clip scores
def clip_scores(calls: list[dict], clips: list[str]) -> dict[str, np.ndarray]:
    """Per-clip mean of several indicators over the calls of that clip (NaN if the clip has none)."""
    keys = ("correct", "top2", "family", "pred_notlog", "pred_undet")
    acc = {k: defaultdict(list) for k in keys}
    for c in calls:
        acc["correct"][c["clip"]].append(c["pred"] in c["accept"])
        acc["top2"][c["clip"]].append(any(p in c["accept"] for p in c["top2"][:2]) or c["pred"] in c["accept"])
        acc["family"][c["clip"]].append(family(c["pred"]) in {family(a) for a in c["accept"]})
        acc["pred_notlog"][c["clip"]].append(c["pred"] == "not_log")
        acc["pred_undet"][c["clip"]].append(c["pred"] == "undetermined")
    return {k: np.array([np.mean(v[c]) if v[c] else np.nan for c in clips]) for k, v in acc.items()}


def boot_ci(x: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95 % percentile CI of x over clip resamples idx (B x n)."""
    m = np.nanmean(x[idx], axis=1)
    return float(np.nanmean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator) -> dict:
    """Difference a - b on the clips both systems answered: mean, 95 % CI, two-sided bootstrap p."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                p=float(min(1.0, max(p, 1 / len(m)))), n=int(ok.sum()),
                a_only=int(((a > b) & ok).sum()), b_only=int(((b > a) & ok).sum()))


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
    idx_neg = rng.integers(0, len(neg_clips), (B, len(neg_clips)))
    res = dict(n_clips=len(clips), n_log=len(log_clips), n_notlog=len(neg_clips), B=B, systems={}, pairs={})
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
    return res


def pct(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if t else "-"


def render(res: dict, title: str) -> str:
    S = res["systems"]
    L = [f"# {title}", "",
         f"{res['n_log']} Log clips, {res['n_notlog']} not-Log (graded) clips. Scores are per clip (mean over "
         f"option-order rotations or seeds); 95 % CIs from {res['B']} clip-bootstrap resamples.", "",
         "## Accuracy on Log clips", "",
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
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    curve, absent = {}, {}
    for p in a.agent:
        c, ab = load_agent(p)
        curve.update(c)
        absent.update(ab)
    if a.formula:
        curve["formula:formula"] = load_formula(a.formula)
    if a.specialist:
        curve.update(load_specialist(a.specialist, a.split))
    if a.only_clips:
        keep = {json.loads(line).get("clip_id") for line in a.only_clips.read_text().splitlines() if line.strip()}
        curve = {k: [c for c in v if c["clip"] in keep] for k, v in curve.items()}
        absent = {k: [c for c in v if c["clip"] in keep] for k, v in absent.items()}
    res = analyse(curve, absent, a.boot, a.seed, DEFAULT_PAIRS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text(render(res, f"CameraLogBench real {a.split}: statistics"))
    print(a.out.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
