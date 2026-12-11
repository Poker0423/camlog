"""Tables of the technical report (docs/report.md), generated so that its numbers cannot drift from the statistics.

    python scripts/make_report_tables.py collect --runs runs   # runs/ -> docs/stats/report_{ablations,effort}.json
    python scripts/make_report_tables.py build                 # docs/stats -> docs/tables/report_*.md + docs/report.md
    python scripts/make_report_tables.py build --check         # exit 1 if a table or the report is out of date

Two steps, so that the report can be rebuilt (and checked by the tests) on a clone without ``runs/``:

- ``collect`` reads what is not yet summarised in docs/stats: the design ablations of the specialist
  (``<runs>/model/<run>/metrics.json``: render arm, network branches, training length; real_dev and synthetic sets
  only) and the reasoning-effort comparison of Claude Opus 5.5 on the dev slice (``<runs>/agent/dev__opus.jsonl``,
  high effort, and ``dev__opus_med.jsonl``, medium). It never reads a test-slice file.
- ``build`` writes every ``docs/tables/report_*.md`` (and the reference baselines the prose quotes,
  ``docs/stats/report_reference.json``) from ``docs/stats/*.json``, and copies each table verbatim into
  docs/report.md between ``<!-- BEGIN table:NAME -->`` and ``<!-- END table:NAME -->``. It also writes the
  reference list of the report from docs/references.bib between ``<!-- BEGIN references -->`` and
  ``<!-- END references -->``.

Every value in a table is read from a generated file named in the table's caption line; nothing is typed in.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "docs" / "stats"
TABLES = ROOT / "docs" / "tables"
REPORT = ROOT / "docs" / "report.md"
BIB = ROOT / "docs" / "references.bib"

# The benchmark's curve question offers 17 options: 15 Log encodings, not_log and undetermined
# (cameralogbench.taxonomy.OPTION_SET_CURVE_EXT2); a uniform guess is right with probability 1/17.
N_OPTIONS = 17
# The specialist's design ablations, all seed 0 and evaluated on real_dev and the synthetic sets only.
ABLATION_RUNS = ("camera_both", "exposure_both", "formula_both", "camera_image", "camera_hist", "camera_both_long")
SYNTH_ARMS = ("formula", "exposure", "camera")
EFFORT_FILES = {"high": "dev__opus.jsonl", "medium": "dev__opus_med.jsonl"}
ARMS = ("view", "measure", "full", "expert")
PRIOR = "sony_slog3"  # camlog.analysis.PRIOR: the curve the LLMs answer without evidence
ARM_NAME = {"view": "frames only", "measure": "+ image statistics", "full": "+ measurement tools",
            "expert": "+ tools + specialist"}


def _script(name: str) -> ModuleType:
    """A sibling script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- formatting
def ci(v: list[float] | None, d: int = 3) -> str:
    """``0.230 [0.185, 0.279]`` from ``[estimate, low, high]``; ``-`` when missing."""
    if v is None:
        return "-"
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def num(v: float | None, d: int = 3) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def signed_ci(p: dict) -> str:
    """A paired difference ``+0.062 [+0.025, +0.102]``."""
    return f"{p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]"


def pval(p: float) -> str:
    return f"{p:.4f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |"
                                                                            for r in rows]


def label(system: str) -> str:
    """Readable row label for an analysis system name (``opus:full``)."""
    who, arm = system.split(":")
    if who == "formula":
        return "Formula baseline (training-free)"
    if who == "specialist":
        return "Specialist, mean of 3 seeds" if arm == "seeds" else f"Specialist `{arm}`"
    model = {"opus": "Claude Opus 5.5", "sol": "GPT-6.2 Sol"}.get(who, who)
    return f"{model}, {ARM_NAME.get(arm, arm)}"


# ---------------------------------------------------------------- reference baselines
def gold_counts(system: dict) -> Counter:
    """Clips per gold curve, from the confusion counts of a system with one call per clip (the formula baseline)."""
    out: Counter = Counter()
    for key, n in system["confusion"].items():
        out[key.split("|")[0]] += n
    return out


def majority_baseline(counts: Counter) -> dict:
    """Always answering the most frequent gold Log curve: its Log accuracy and macro recall (no CI: no choice)."""
    log = {k: n for k, n in counts.items() if k != "not_log"}
    top = max(log, key=lambda k: (log[k], k))
    return {"curve": top, "log_acc": log[top] / sum(log.values()), "macro_recall": 1 / len(log)}


# ---------------------------------------------------------------- tables from docs/stats
def reference_baselines(s: dict) -> dict:
    """Uniform guess and majority-curve baselines on the test and dev slices (docs/stats/report_reference.json)."""
    return {"uniform": 1 / N_OPTIONS,
            **{split: majority_baseline(gold_counts(s[f"{split}.json"]["systems"]["formula:formula"]))
               for split in ("test", "dev")}}


def t_main(s: dict) -> list[str]:
    """Main result on the held-out test slice."""
    test = s["test.json"]
    maj = reference_baselines(s)["test"]
    rows = [[f"Uniform guess over the {N_OPTIONS} options", num(1 / N_OPTIONS), "-", num(1 / N_OPTIONS), "-", "-",
             "-"],
            [f"Always `{maj['curve']}` (most frequent gold curve)", num(maj["log_acc"]), "-", num(maj["macro_recall"]),
             "0.000", "-", "-"]]
    for name, sy in test["systems"].items():
        if name.startswith("specialist:camera_both"):
            continue  # single seeds are in the seed table
        ab = sy.get("absent")
        top, share = sy["bias"]["top"][0][0], sy["bias"]["top_share"]
        rows.append([label(name), ci(sy["log_acc"]), ci(sy["log_top2"]), num(sy["macro_recall"]),
                     ci(sy["notlog_recall"]), num(ab["abstain"]) if ab else "n/a", f"`{top}` {share:.0%}"])
    return [f"Held-out real test slice: {test['n_log']} Log and {test['n_notlog']} graded not-Log clips, one score "
            f"per clip, 95 % clip-bootstrap CIs ({test['B']} resamples). Opus rows average 2 option orders, GPT-6.2 "
            f"Sol rows have 1 (order 0){_excluded_note(test)}. Probe: share of `curve_absent` calls answered "
            "`undetermined` (the correct answer). Source: `docs/stats/test.json`; the two reference rows are "
            "computed from its gold counts.", "",
            *table(["system", "Log acc", "top-2", "macro recall", "not-Log recall", "probe: abstains",
                    "most common answer on Log clips"], rows)]


def _excluded_note(stats: dict) -> str:
    """'; Sol frames only is not scored (its run did not finish)' for the systems camlog.analysis --exclude dropped."""
    names = [label(k).replace("GPT-6.2 Sol, ", "Sol ") for k in stats.get("excluded") or {}]
    return f"; {', '.join(names)} is not scored (its run did not finish)" if names else ""


def t_test_models(s: dict) -> list[str]:
    """Opus vs GPT-6.2 Sol on the test slice, paired on the option order both ran (docs/stats/test_r0.json)."""
    both, r0 = s["test.json"], s["test_r0.json"]
    rows = []
    for arm in ARMS:
        a, b = f"sol:{arm}", f"opus:{arm}"
        if a not in r0["systems"] or b not in r0["systems"]:
            continue
        pr, ag = r0["pairs"][f"{a} - {b}"], r0["agreement"][f"{a} ~ {b}"]
        rows.append([ARM_NAME[arm], ci(both["systems"][b]["log_acc"]), ci(r0["systems"][b]["log_acc"]),
                     ci(r0["systems"][a]["log_acc"]), signed_ci(pr), pval(pr["p_holm"]), num(ag["agree_rate"])])
    prior = r0["systems"]
    prow = [[label(n), ci(prior[n]["log_prior"]), ci(prior[n]["log_undetermined"])]
            for n in prior if n.split(":")[0] in ("opus", "sol")]
    return [f"Claude Opus 5.5 vs GPT-6.2 Sol on the held-out test slice ({r0['n_log']} Log clips), both at medium "
            "effort. Sol ran one option order (order 0), so the comparison is paired on that order, the identical "
            "prompt for both models; the Opus column with 2 orders is the headline number of Table 1. p (Holm) is "
            f"adjusted over the {len(r0['pairs'])} tests of `docs/stats/test_r0.md`; *same answer* is the share of "
            f"Log questions where both models chose the same option{_excluded_note(both)}. Source: "
            "`docs/stats/test_r0.json` and `docs/stats/test.json`.", "",
            *table(["arm", "Opus Log acc (2 orders)", "Opus Log acc (order 0)", "Sol Log acc (order 0)",
                    "Sol − Opus (order 0)", "p (Holm)", "same answer"], rows), "",
            f"Answers on Log clips when the true curve is offered (order 0): share answered `{PRIOR}` (its gold "
            f"share is {r0['gold_prior_share']:.3f}) and share answered `undetermined`, with 95 % clip-bootstrap "
            "CIs.", "",
            *table(["system", f"answers `{PRIOR}`", "answers `undetermined`"], prow)]


def _pairs(stats: dict, source: str) -> list[str]:
    rows = [[f"`{k}`", signed_ci(p), pval(p["p"]), pval(p["p_holm"]), f"{p['a_only']} / {p['b_only']}"]
            for k, p in stats["pairs"].items()]
    return [f"Paired differences in Log accuracy on the same clips; p is the two-sided paired bootstrap p (floored "
            f"at 1/B), p (Holm) is Holm-Bonferroni adjusted over all {len(rows)} tests of the table. Source: "
            f"`{source}`.", "",
            *table(["a - b", "difference [95 % CI]", "p", "p (Holm)", "clips a better / b better"], rows)]


def t_pairs(s: dict) -> list[str]:
    return _pairs(s["test.json"], "docs/stats/test.json")


def t_dev(s: dict) -> list[str]:
    """Opus vs Sol per arm on the dev slice."""
    dev = s["dev.json"]["systems"]
    rows = []
    for arm in ("view", "full", "expert"):
        o, g = dev[f"opus:{arm}"], dev[f"sol:{arm}"]
        rows.append([ARM_NAME[arm], ci(o["log_acc"]), ci(g["log_acc"]), num(o["notlog_recall"][0]),
                     num(g["notlog_recall"][0]), num(o["absent"]["abstain"]), num(g["absent"]["abstain"])])
    for name in ("specialist:seeds", "formula:formula"):
        rows.append([label(name), ci(dev[name]["log_acc"]), "", num(dev[name]["notlog_recall"][0]), "", "n/a", ""])
    d = s["dev.json"]
    return [f"Dev slice: {d['n_log']} Log and {d['n_notlog']} not-Log clips, both models at medium effort; Opus ran "
            "2 option orders, Sol 1. 95 % clip-bootstrap CIs. Source: `docs/stats/dev.json`.", "",
            *table(["arm", "Opus Log acc", "Sol Log acc", "Opus not-Log recall", "Sol not-Log recall",
                    "Opus probe: abstains", "Sol probe: abstains"], rows)]


def t_dev_pairs(s: dict) -> list[str]:
    return _pairs(s["dev.json"], "docs/stats/dev.json")


def t_usage(s: dict) -> list[str]:
    """Latency, tool calls, tokens and cost per call on the dev slice."""
    u = s["dev.json"]["usage"]
    rows = []
    for name, x in u.items():
        cost = x.get("cost_usd")
        rows.append([label(name), str(x["n_records"]), num(x["latency_s"]["median"], 1),
                     num(x["tool_calls"]["median"], 0), num(x["input_tokens"]["median"], 0),
                     num(x["output_tokens"]["median"], 0), num(cost["mean"]) if cost else "not reported"])
    return ["Per call on the dev slice (`curve` and `curve_absent`), medians unless noted. Latency is wall-clock "
            "and includes CLI start-up; calls that waited on a usage cap or were retried are excluded from it. "
            "Token counts are session totals as each CLI reports them (cached prompt tokens are counted "
            "differently), so compare orders of magnitude. Cost is the Claude Code CLI's list-price equivalent; "
            "both runs used subscriptions. Source: `docs/stats/dev.json` (`usage`).", "",
            *table(["system", "records", "latency (s)", "tool calls", "input tokens", "output tokens",
                    "mean cost (USD)"], rows)]


def t_selective(s: dict) -> list[str]:
    """Reject option and conformal sets of the specialist ensemble."""
    x = s["selective_test.json"]
    rc, sel, cf = x["risk_coverage"], x["selective"]["msp"], x["conformal"]
    rows = [["accuracy at full coverage (ensemble argmax)", ci(x["full_coverage"]["acc_ensemble"])],
            ["AURC, max softmax (no-information scorer / oracle)",
             f"{ci(rc['msp']['aurc'])} ({num(rc['msp']['aurc_random'][0])} / {num(rc['msp']['aurc_oracle'][0])})"],
            ["selective accuracy at 20 % / 50 % coverage",
             f"{ci(rc['msp']['sel_acc_at_coverage']['0.2'])} / {ci(rc['msp']['sel_acc_at_coverage']['0.5'])}"]]
    for target in ("0.8", "0.9"):
        t = sel[target]
        rows += [[f"{float(target):.0%} target: test coverage (dev coverage)",
                  f"{ci(t['test_coverage_all'])} ({num(t['dev_coverage'][0])})"],
                 [f"{float(target):.0%} target: probe abstention, `raw` rule (minus normal questions)",
                  f"{ci(t['raw_abstain'])} ({signed_ci(t['probe_vs_normal_paired']['raw'])})"],
                 [f"{float(target):.0%} target: dual metric (right, and abstains on the probe twin)",
                  ci(t["raw_dual"])]]
    for kind in ("lac", "aps"):
        for alpha in ("0.1", "0.2"):
            c = cf[kind][alpha]
            rows.append([f"conformal {kind.upper()}, alpha = {alpha}: coverage / mean set size (of 15)",
                         f"{ci(c['coverage'])} / {ci(c['mean_size'], 1)}"])
    return [f"Specialist seed ensemble with a reject option; thresholds and conformal quantiles calibrated on real_dev "
            f"({x['n_dev']} clips), evaluated on the test slice; 95 % clip-bootstrap CIs ({x['B']} resamples, each "
            "re-calibrating on resampled dev clips). Source: `docs/stats/selective_test.json`.", "",
            *table(["quantity", "value"], rows)]


CURVE_COL = {"specialist:seeds": "specialist (3 seeds)", "opus:view": "Opus frames", "opus:full": "Opus tools",
             "opus:expert": "Opus tools + spec.", "sol:expert": "Sol tools + spec."}


def t_curves(s: dict) -> list[str]:
    """Recall per gold curve on the test slice, with the number of clips."""
    sy = s["test.json"]["systems"]
    counts = gold_counts(sy["formula:formula"])
    names = [n for n in ("specialist:seeds", "opus:view", "opus:full", "opus:expert", "sol:expert") if n in sy]
    rows = []
    for g in sorted(counts, key=lambda k: (k == "not_log", -counts[k], k)):
        conf = [f"`{b}` {share:.0%}" for a, b, _, share in sy["opus:full"]["top_confusions"] if a == g][:1]
        rows.append([f"`{g}`", str(counts[g])] + [num(sy[n]["per_curve"].get(g), 2) for n in names]
                    + [conf[0] if conf else "-"])
    return ["Recall per gold curve on the test slice (descriptive: several curves have few clips). Rows sorted by "
            "number of clips. Last column: the most frequent wrong answer of Opus with tools on that curve, among "
            "its eight most frequent confusions. Source: `docs/stats/test.json`.", "",
            *table(["gold curve", "clips"] + [CURVE_COL[n] for n in names] + ["Opus tools: top confusion"], rows)]


def t_seeds(s: dict) -> list[str]:
    """Training-seed spread of the frozen specialist config."""
    x = s["seed_spread.json"]
    rows = []
    for name, st in x["sets"].items():
        a = st["acc"]
        rows.append([f"`{name}`", str(st["n_log"]), " / ".join(f"{v:.3f}" for v in a["values"]), num(a["mean"]),
                     num(a["sd"]), f"{a['min']:.3f} - {a['max']:.3f}"])
    v = x["synth_val"]["camera"]
    rows.append(["synthetic validation (`camera` arm)", "-", " / ".join(f"{u:.3f}" for u in v["values"]),
                 num(v["mean"]), num(v["sd"]), f"{v['min']:.3f} - {v['max']:.3f}"])
    return ["Log accuracy of the five training seeds of the frozen specialist config (seeds 0-4; seeds 3 and 4 "
            "trained after the headline evaluation, nothing re-tuned). sd is over seeds (training noise only). "
            "Source: `docs/stats/seed_spread.json`.", "",
            *table(["set", "Log clips", "seeds 0 / 1 / 2 / 3 / 4", "mean", "sd", "min - max"], rows)]


def t_robustness(s: dict) -> list[str]:
    """Strongest level of each delivery degradation on real_dev."""
    x = s["robustness.json"]["sets"]["real_dev"]["kinds"]
    clean = x["jpeg"][0]
    rows = [["clean", "-", f"{clean['acc']['mean']:.3f} ± {clean['acc']['sd']:.3f}", "-",
             num(clean["said_not_log"]["mean"]), num(clean["not_log_recall"]["mean"])]]
    for kind, levels in x.items():
        for lv in (levels[1], levels[-1]):
            rows.append([kind, lv["label"], f"{lv['acc']['mean']:.3f} ± {lv['acc']['sd']:.3f}",
                         num(lv["changed"]["mean"]), num(lv["said_not_log"]["mean"]),
                         num(lv["not_log_recall"]["mean"])])
    return ["Frozen specialist under one delivery degradation at a time, on real_dev (mildest and strongest level "
            "of each knob; all levels in `docs/tables/robustness.md`). Mean ± sd over the five seed checkpoints. "
            "Source: `docs/stats/robustness.json`.", "",
            *table(["degradation", "level", "Log acc", "answers changed", "Log called not-Log", "not-Log recall"],
                   rows)]


def t_ablations(s: dict) -> list[str]:
    """Design ablations of the specialist (dev and synthetic sets only)."""
    x = s["report_ablations.json"]
    rows = []
    for r in x["runs"]:
        sv = " / ".join(f"{r['synth_val'][a]:.2f}" for a in SYNTH_ARMS)
        rows.append([f"`{r['run']}`", r["arm"], r["branches"], str(r["steps"]), sv, ci(r["real_dev"]["acc"]),
                     num(r["real_dev"]["macro_acc"]), num(r["real_dev"]["not_log_detected"]),
                     num(r["synth_scene"]["acc"])])
    b = s["seed_spread.json"]
    rows.append(["5 seeds of `camera_both`", "camera", "both", "20000",
                 " / ".join(f"{b['synth_val'][a]['mean']:.2f}" for a in SYNTH_ARMS),
                 f"{b['sets']['real_dev']['acc']['min']:.3f} - {b['sets']['real_dev']['acc']['max']:.3f}", "-", "-",
                 f"{b['sets']['synth_scene']['acc']['min']:.3f} - {b['sets']['synth_scene']['acc']['max']:.3f}"])
    return ["Specialist design ablations, seed 0 each, chosen and evaluated on real_dev "
            f"({x['n_log_dev']} Log clips; Wilson 95 % CI) and the benchmark's synthetic scenes "
            f"(`synth_scene`, {x['n_log_synth_scene']} Log clips), never on the test slice. Synthetic validation is "
            "on held-out panoramas rendered with each arm. The last row is the range over the five seeds of the "
            "frozen config. Source: `docs/stats/report_ablations.json` (from `runs/model/*/metrics.json`) and "
            "`docs/stats/seed_spread.json`.", "",
            *table(["run", "render arm", "branches", "steps", "synth val (formula / exposure / camera)",
                    "real_dev Log acc", "real_dev macro", "real_dev not-Log recall", "synth_scene Log acc"], rows)]


def t_effort(s: dict) -> list[str]:
    """Opus at high vs medium reasoning effort on the dev slice."""
    x = s["report_effort.json"]
    rows = []
    for key, sy in x["systems"].items():
        effort, arm = key.split(":")
        u = x["usage"][key]
        rows.append([effort, ARM_NAME[arm], ci(sy["log_acc"]), num(sy["notlog_recall"][0]),
                     num(sy["absent"]["abstain"]), num(u["tool_calls"]["median"], 0), num(u["latency_s"]["median"], 1),
                     num(u["cost_usd"]["mean"]) if u.get("cost_usd") else "-"])
    prow = [[f"`{k}`", signed_ci(p), pval(p["p"]), f"{p['a_only']} / {p['b_only']}"] for k, p in x["pairs"].items()]
    return [f"Claude Opus 5.5 on the dev slice at two reasoning efforts (same prompt version, same harness; the "
            f"high-effort queue ran `view` / `measure` / `full`, the medium one `view` / `full` / `expert`). "
            f"{x['n_log']} Log and {x['n_notlog']} not-Log clips, 2 option orders, 95 % clip-bootstrap CIs. Source: "
            "`docs/stats/report_effort.json` (from `runs/agent/dev__opus.jsonl`, `dev__opus_med.jsonl`).", "",
            *table(["effort", "arm", "Log acc", "not-Log recall", "probe: abstains", "median tool calls",
                    "median latency (s)", "mean cost (USD)"], rows), "",
            *table(["a - b (paired, dev)", "difference [95 % CI]", "p", "clips a better / b better"], prow)]


def t_generalisation(s: dict) -> list[str]:
    """Opus arms vs the specialist and the formula baseline on the benchmark's real_chart and reencode subsets,
    plus the expert arm at high effort (its own family of tests per subset)."""
    g = s["generalisation.json"]
    subs, ref = g["subsets"], g["test_reference"]
    names = ["formula:formula", "specialist:seeds", "opus:view", "opus:full", "opus:expert"]
    rows = [[label(n), ci(ref["systems"][n]["log_acc"]),
             *(ci(x["systems"][n]["log_acc"]) for x in subs.values())] for n in names]
    for n in g.get("other_efforts", []):
        eff = n.split(":")[0].split("@")[1]
        rows.append([f"{label(n.replace('@' + eff, ''))}, {eff} effort",
                     ci(ref["systems"].get(n, {}).get("log_acc")),
                     *(ci(x.get("other_efforts", {}).get(n, {}).get("system", {}).get("log_acc"))
                       for x in subs.values())])

    def maj(m: dict) -> str:
        return f"{num(m['acc'])} (`{m['curve']}`)" if m["curve"] else f"{num(m['acc'])} ({m['n_tied']} curves tied)"
    rows.append(["Always the most frequent gold curve", maj(ref["majority"]), *(maj(x["majority"])
                                                                               for x in subs.values())])
    prow = [[k, f"`{p}`", signed_ci(d), pval(d["p_holm"]), f"{d['a_only']} / {d['b_only']}"]
            for k, x in subs.items() for p, d in x["pairs"].items()
            if p in ("opus:expert - specialist:seeds", "opus:full - opus:view", "opus:expert - opus:full")]
    prow += [[k, f"`{p}`", signed_ci(d), f"{pval(d['p_holm'])} (own family)", f"{d['a_only']} / {d['b_only']}"]
             for k, x in subs.items() for b in x.get("other_efforts", {}).values() for p, d in b["pairs"].items()]
    rec = subs["reencode"]
    other = ""
    if g.get("other_efforts"):
        other = (" The high-effort row (expert arm only) ran after the medium-effort arms; its two tests per subset "
                 "(vs medium effort, vs the specialist) are Holm-adjusted as a family of their own, so the planned "
                 "tests keep their p-values. Its test-slice value is from `docs/stats/effort_test.json`.")
    return [f"Log accuracy on the benchmark's two other real subsets, with the test slice (Table 1) for reference. "
            f"`real_chart`: {subs['real_chart']['n_log']} Log clips of colour charts shot in camera; `reencode`: "
            f"{rec['n_log']} Log and {rec['n_notlog']} not-Log frames re-encoded from {rec['n_scenes']} source scenes. "
            f"Opus ran at {'/'.join(g['efforts'])} effort with 2 option orders on a single frame per item (these "
            "subsets ship one); the specialist and the formula baseline saw the same frame. 95 % clip-bootstrap "
            f"CIs.{other} Source: `docs/stats/generalisation.json`.", "",
            *table(["system", f"test slice ({ref['n_log']})", *(f"`{k}` ({x['n_log']})" for k, x in subs.items())],
                   rows), "",
            *table(["subset", "a - b (paired)", "difference [95 % CI]", "p (Holm, per subset)",
                    "clips a better / b better"], prow)]


def _n_tests(n: int) -> str:
    return f"{n} test" + ("" if n == 1 else "s")


def t_effort_test(s: dict) -> list[str]:
    """Opus at low, medium and high reasoning effort on the test slice, paired, with coverage and per-call cost."""
    e, t = s["effort_test.json"], s["effort_traces.json"]
    rows = []
    for n, sy in e["systems"].items():
        eff, arm = n.split(":")
        u, tr, cov = e["usage"][n], t["systems"][n], e["coverage"][n]
        rows.append([eff, ARM_NAME[arm], ci(sy["log_acc"]), num(sy["notlog_recall"][0]), num(sy["absent"]["abstain"]),
                     num(cov["answered_share"]), num(u["tool_calls"]["median"], 0), num(tr["thinking"]["median"], 0),
                     num(u["latency_s"]["median"], 1), num(u["cost_usd"]["mean"])])
    prow = []
    for (k, d), r, rt in zip(e["pairs"].items(), e["ratios"].values(), t["ratios"].values(), strict=True):
        a = k.split(" - ")[0]
        prow.append([a.split(":")[0], ARM_NAME[a.split(":")[1]], signed_ci(d), pval(d["p_holm"]),
                     f"{d['a_only']} / {d['b_only']}",
                     signed_ci(e["pairs_answered"][k]) if k in e["pairs_answered"] else "-",
                     *(f"{x['ratio']:.2f}×" for x in (r["cost_usd_equiv"], rt["thinking"], r["latency_s"]))])
    partial = [n for n, c in e["coverage"].items() if c["answered_share"] < 1]
    note = ""
    if partial:
        note = (" *answered*: share of questions with a valid answer (the protocol rejects an answer given without "
                f"viewing a frame; only {', '.join(partial)} has such questions). A question without a valid answer "
                "counts as wrong; *on answered questions* pairs only the questions both runs answered, a subset the "
                "failing run selected. Usage columns cover answered calls.")
    levels = ", ".join(e["levels"][:-1]) + " and " + e["levels"][-1] if len(e["levels"]) > 1 else e["levels"][0]
    return [f"Claude Opus 5.5 on the held-out test slice at {levels} reasoning effort (medium is "
            f"Table 1), same prompt, tools and harness; {e['n_log']} Log and {e['n_notlog']} not-Log clips, 2 option "
            "orders each, 95 % clip-bootstrap CIs. Per call (`curve` and `curve_absent`): median tool calls, thinking "
            "tokens and wall-clock latency; mean cost is the Claude Code CLI's list-price equivalent." + note +
            " Source: `docs/stats/effort_test.json`, thinking tokens from `docs/stats/effort_traces.json` (per-call "
            "traces).",
            "",
            *table(["effort", "arm", "Log acc", "not-Log recall", "probe: abstains", "answered", "tool calls",
                    "thinking tokens", "latency (s)", "mean cost (USD)"], rows), "",
            *table(["effort", "arm", f"− {e['reference']} (paired)", f"p (Holm, {_n_tests(len(e['pairs']))})",
                    f"clips better / {e['reference']} better", "on answered questions", "cost ratio",
                    "thinking ratio", "latency ratio"], prow)]


def t_frames_test(s: dict) -> list[str]:
    """Opus with the middle frame only vs the default three frames on the test slice, paired."""
    f = s["frames_test.json"]
    rows = []
    for n, sy in f["systems"].items():
        lev, arm = n.split(":")
        u = f["usage"][n]
        rows.append([lev, ARM_NAME[arm], ci(sy["log_acc"]), num(sy["notlog_recall"][0]), num(sy["log_prior"][0]),
                     num(u["tool_calls"]["median"], 0), num(u["latency_s"]["median"], 1), num(u["cost_usd"]["mean"])])
    prow = [[k, signed_ci(d), pval(d["p_holm"]), f"{d['a_only']} / {d['b_only']}",
             f"{g['same_answer']:.3f}",
             *(f"{r[x]['ratio']:.2f}×" for x in ("cost_usd_equiv", "tool_calls", "latency_s"))]
            for (k, d), g, r in zip(f["pairs"].items(), f["agreement"].values(), f["ratios"].values(), strict=True)]
    held = ", ".join(f"{'/'.join(v)} {k.split('_')[0]}" for k, v in f["held"].items())
    return [f"Claude Opus 5.5 on the held-out test slice with one frame (the clip's middle frame, `single`) instead "
            f"of the default three (`k3`), {held}; {f['n_log']} Log and {f['n_notlog']} not-Log clips, 2 option "
            f"orders each, 95 % clip-bootstrap CIs. *same answer*: share of Log questions answered identically. "
            "Source: `docs/stats/frames_test.json`.", "",
            *table(["frames", "arm", "Log acc", "not-Log recall", "answers S-Log3 (Log clips)", "tool calls",
                    "latency (s)", "mean cost (USD)"], rows), "",
            *table(["a - b (paired)", "difference [95 % CI]", f"p (Holm, {_n_tests(len(f['pairs']))})",
                    "clips a better / b better", "same answer", "cost ratio", "tool-call ratio", "latency ratio"],
                   prow)]


TABLE_BUILDERS: dict[str, tuple[Callable[[dict], list[str]], tuple[str, ...]]] = {
    "report_main": (t_main, ("test.json", "dev.json")),
    "report_pairs": (t_pairs, ("test.json",)),
    "report_curves": (t_curves, ("test.json",)),
    "report_selective": (t_selective, ("selective_test.json",)),
    "report_seeds": (t_seeds, ("seed_spread.json",)),
    "report_ablations": (t_ablations, ("report_ablations.json", "seed_spread.json")),
    "report_robustness": (t_robustness, ("robustness.json",)),
    "report_test_models": (t_test_models, ("test.json", "test_r0.json")),
    "report_dev": (t_dev, ("dev.json",)),
    "report_dev_pairs": (t_dev_pairs, ("dev.json",)),
    "report_usage": (t_usage, ("dev.json",)),
    "report_effort": (t_effort, ("report_effort.json",)),
    "report_generalisation": (t_generalisation, ("generalisation.json",)),
    "report_effort_test": (t_effort_test, ("effort_test.json", "effort_traces.json")),
    "report_frames_test": (t_frames_test, ("frames_test.json",)),
}


def _load_stats(stats_dir: Path) -> dict[str, dict]:
    files = {f for _, fs in TABLE_BUILDERS.values() for f in fs}
    return {f: json.loads((stats_dir / f).read_text()) for f in sorted(files)}


def build_tables(stats_dir: Path = STATS) -> dict[str, str]:
    """{table name: markdown} from the JSON files in ``stats_dir``."""
    stats = _load_stats(stats_dir)
    return {name: "\n".join(fn(stats)) + "\n" for name, (fn, _) in TABLE_BUILDERS.items()}


# ---------------------------------------------------------------- references from BibTeX
_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")


def parse_bib(text: str) -> dict[str, dict[str, str]]:
    """{key: {field: value, 'type': entry type}} for a BibTeX file whose values are in braces or bare numbers."""
    out: dict[str, dict[str, str]] = {}
    for m in _ENTRY.finditer(text):
        fields: dict[str, str] = {"type": m.group(1).lower()}
        i = m.end()
        depth = 1
        body_start = i
        while depth and i < len(text):  # find the closing brace of the entry
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[body_start:i - 1]
        pos = 0
        while f := re.compile(r"[\s,]*(\w+)\s*=\s*").match(body, pos):  # fields in order, values skipped whole
            j = f.end()
            if j < len(body) and body[j] == "{":
                depth, k = 1, j + 1
                while depth and k < len(body):
                    depth += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                val, pos = body[j + 1:k - 1], k
            else:
                val = re.match(r"[^,\n]*", body[j:]).group(0).strip()
                pos = j + len(val)
            fields[f.group(1).lower()] = val
        out[m.group(2)] = fields
    return out


_ACCENTS = {r"\'": "́", r"\`": "̀", r"\"": "̈", r"\^": "̂", r"\~": "̃", r"\v": "̌",
            r"\c": "̧"}


def detex(s: str) -> str:
    """Plain text from the BibTeX markup used in docs/references.bib: accents, braces, ``--``."""
    def accent(m: re.Match) -> str:
        return unicodedata.normalize("NFC", m.group(2) + _ACCENTS[m.group(1)])
    s = re.sub(r"\\i(?![A-Za-z])", "i", s)  # dotless i, as in {\'\i}
    s = re.sub(r"\{?(\\['`\"^~vc])\s*\{?(\w)\}?\}?", accent, s)
    s = s.replace(r"\&", "&").replace("--", "-").replace("~", " ")
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def authors(field: str) -> str:
    """``Surname, I., Surname, I. and Surname, I.`` style author list (et al. after six)."""
    names = []
    for a in (x.strip() for x in field.split(" and ")):
        if a == "others":
            names.append("others")
            continue
        last, _, first = a.partition(",") if "," in a else (a.split()[-1], "", " ".join(a.split()[:-1]))
        initials = " ".join(f"{p[0]}." for p in re.split(r"[\s-]+", detex(first)) if p)
        names.append(f"{detex(last)}, {initials}".rstrip(", "))
    if "others" in names or len(names) > 6:
        return ", ".join(n for n in names[:6] if n != "others") + " et al."
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def reference(key: str, e: dict[str, str]) -> str:
    """One reference line in the report's style."""
    title = detex(e["title"])
    parts = [f"{authors(e['author'])} ({e['year']}). {title}{'' if title[-1] in '?!.' else '.'}"]
    venue = e.get("journal") or e.get("booktitle") or e.get("publisher") or e.get("howpublished")
    if venue:
        v = f"*{detex(venue)}*"
        if e.get("volume"):
            v += f" {e['volume']}" + (f"({e['number']})" if e.get("number") else "")
        if e.get("pages"):
            v += f", {detex(e['pages'])}"
        parts.append(v + ".")
    if e.get("eprint"):
        parts.append(f"arXiv:{e['eprint']}.")
    link = f"https://doi.org/{e['doi']}" if e.get("doi") else e.get("url")
    if link:
        parts.append(f"<{link}>")
    return f"- <a id=\"ref-{key}\"></a>" + " ".join(parts)


def build_references(bib_text: str) -> str:
    entries = parse_bib(bib_text)
    lines = [reference(k, e) for k, e in sorted(entries.items(), key=lambda kv: (detex(kv[1]["author"]).lower(),
                                                                                  kv[1]["year"]))]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- splicing into the report
def splice(text: str, tag: str, body: str) -> str:
    """Replace what sits between ``<!-- BEGIN tag -->`` and ``<!-- END tag -->`` with ``body``."""
    pat = re.compile(rf"(<!-- BEGIN {re.escape(tag)} -->\n).*?(<!-- END {re.escape(tag)} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"{REPORT.name}: no <!-- BEGIN {tag} --> ... <!-- END {tag} --> block")
    return pat.sub(lambda m: m.group(1) + body + m.group(2), text)


def build_report(report: str, tables: dict[str, str], bib_text: str) -> str:
    for name, md in tables.items():
        report = splice(report, f"table:{name}", md)
    return splice(report, "references", build_references(bib_text))


# ---------------------------------------------------------------- collect (needs runs/)
def collect_ablations(runs: Path) -> dict:
    """Design-ablation rows from ``<runs>/model/<run>/metrics.json`` (real_dev and synth_scene only)."""
    ds = _script("data_scaling")
    rows, n_dev, n_syn = [], set(), set()
    for run in ABLATION_RUNS:
        m = json.loads((runs / "model" / run / "metrics.json").read_text())
        a = m["args"]
        row = {"run": run, "arm": a["arm"], "branches": a["branches"], "steps": a["steps"], "seed": a["seed"],
               "synth_val": {k: float(m["synth_val"][k]["acc"]) for k in SYNTH_ARMS}}
        dev, syn = m["real_dev"], m["synth_scene"]
        k = round(ds.ss.exact(dev, "acc") * dev["n_log"])
        row["real_dev"] = {"n_log": dev["n_log"], "acc": ds.wilson(k, dev["n_log"]),
                           "macro_acc": ds.ss.exact(dev, "macro_acc"),
                           "not_log_detected": ds.ss.exact(dev, "not_log_detected")}
        row["synth_scene"] = {"n_log": syn["n_log"], "acc": ds.ss.exact(syn, "acc")}
        n_dev.add(dev["n_log"])
        n_syn.add(syn["n_log"])
        rows.append(row)
    assert len(n_dev) == 1 and len(n_syn) == 1, "ablation runs were evaluated on different clip sets"
    return {"runs": rows, "n_log_dev": n_dev.pop(), "n_log_synth_scene": n_syn.pop()}


def collect_effort(runs: Path, boot: int = 10000, seed: int = 20261201) -> dict:
    """Opus at high vs medium effort on the dev slice, through camlog.analysis (systems named ``effort:arm``)."""
    from camlog import analysis
    curve: dict[str, list[dict]] = {}
    absent: dict[str, list[dict]] = {}
    records: dict[str, list[dict]] = {}
    for effort, fname in EFFORT_FILES.items():
        path = runs / "agent" / fname
        if "test" in fname:
            raise SystemExit(f"refusing a test-slice file: {path}")
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert {r["effort"] for r in recs} == {effort}, f"{path}: not all records at {effort} effort"
        c, ab = analysis.agent_calls(recs)
        for name, calls in c.items():
            arm = name.split(":")[1]
            curve[f"{effort}:{arm}"] = calls
            absent[f"{effort}:{arm}"] = ab[name]
            records[f"{effort}:{arm}"] = [r for r in recs if analysis.system_name(r) == name]
    # analysis.sort_key reads "high:view" as who = effort, arm = arm: high before medium, arms in ARM_ORDER
    names = sorted(curve, key=analysis.sort_key)
    pairs = [(f"high:{a}", f"medium:{a}") for a in ARMS if f"high:{a}" in curve and f"medium:{a}" in curve]
    res = analysis.analyse({n: curve[n] for n in names}, absent, boot, seed, pairs)
    clips = {c["clip"] for calls in curve.values() for c in calls}
    log_clips = {c["clip"] for calls in curve.values() for c in calls if c["gold"] != "not_log"}
    usage = {}
    for n in names:
        u = analysis.usage_stats(records[n], clips, log_clips)
        usage[n] = next(iter(u.values()))
    keep = ("n_calls", "errors", "log_acc", "log_top2", "notlog_recall", "macro_recall", "bias", "absent",
            "rotation_consistency")
    return {"n_log": res["n_log"], "n_notlog": res["n_notlog"], "B": res["B"],
            "systems": {n: {k: res["systems"][n][k] for k in keep} for n in names}, "pairs": res["pairs"],
            "usage": {n: {k: usage[n][k] for k in ("n_records", "errors", "retried", "waited", "latency_s",
                                                   "tool_calls", "cost_usd")} for n in names}}


# ---------------------------------------------------------------- CLI
def _write_or_check(want: dict[Path, str], check: bool, how: str) -> int:
    stale = [p for p, text in want.items() if not p.is_file() or p.read_text() != text]
    if check:
        for p in stale:
            print(f"{p} is out of date ({how})")
        return 1 if stale else 0
    for p in stale:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(want[p])
    print(f"wrote {len(stale)} of {len(want)} files", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="runs/ -> docs/stats/report_{ablations,effort}.json")
    c.add_argument("--runs", type=Path, default=ROOT / "runs", help="directory with model/ and agent/")
    c.add_argument("--stats-dir", type=Path, default=STATS)
    c.add_argument("--check", action="store_true", help="do not write; exit 1 if the stats are out of date")
    b = sub.add_parser("build", help="docs/stats -> docs/tables/report_*.md and the blocks of docs/report.md")
    b.add_argument("--stats-dir", type=Path, default=STATS)
    b.add_argument("--tables-dir", type=Path, default=TABLES)
    b.add_argument("--report", type=Path, default=REPORT)
    b.add_argument("--bib", type=Path, default=BIB)
    b.add_argument("--check", action="store_true", help="do not write; exit 1 if a table or the report is stale")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        want = {a.stats_dir / "report_ablations.json": json.dumps(collect_ablations(a.runs), indent=1) + "\n",
                a.stats_dir / "report_effort.json": json.dumps(collect_effort(a.runs), indent=1) + "\n"}
        return _write_or_check(want, a.check, f"run scripts/make_report_tables.py collect --runs {a.runs}")
    tables = build_tables(a.stats_dir)
    want = {a.tables_dir / f"{n}.md": md for n, md in tables.items()}
    want[a.stats_dir / "report_reference.json"] = json.dumps(reference_baselines(_load_stats(a.stats_dir)),
                                                             indent=1) + "\n"
    want[a.report] = build_report(a.report.read_text(), tables, a.bib.read_text())
    return _write_or_check(want, a.check, "run scripts/make_report_tables.py build")


if __name__ == "__main__":
    sys.exit(main())
