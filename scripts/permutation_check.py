"""Second opinion on the test report's paired p-values: a sign-flip permutation test on the same clip scores.

    python scripts/permutation_check.py --runs runs           # docs/stats/permutation_test.{json,md}
    python scripts/permutation_check.py --runs runs --check   # exit 1 if the committed files differ

``camlog.analysis.paired`` gets its p by inverting a bootstrap CI centred on the observed difference, an
approximation a referee may question for the borderline tests. This script rebuilds the per-clip Log scores of
the test report from the *recorded* predictions (the restored Opus and GPT-6.2 Sol records, the formula baseline
on real_test and the three headline specialist seeds; nothing is re-evaluated, no model or LLM runs) and tests
each of the report's paired differences with ``camlog.analysis.sign_flip``, then Holm-adjusts over the same
family. It also checks that the rebuilt differences equal those of ``docs/stats/test.json``, so both tests see
identical inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from camlog import analysis

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "docs" / "stats"
OUT = STATS / "permutation_test"
SEEDS = ("camera_both", "camera_both_s1", "camera_both_s2")
AGENT_RUNS = ("test__opus_med", "test__sol_med")   # Sol's file is optional (it joined the test report later)


def run(runs: Path, n_perm: int, seed: int, test_json: Path = STATS / "test.json") -> dict:
    """Bootstrap vs sign-flip p for every paired test of ``test_json``, from the recorded runs under ``runs``."""
    ref_doc = json.loads(test_json.read_text())
    records = []                 # pooled like camlog.analysis --agent, so a system is scored from the same records
    for name in AGENT_RUNS:
        path = runs / "test" / f"{name}.jsonl"
        if name == AGENT_RUNS[0] or path.exists():
            records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    curve, _ = analysis.agent_calls(records)
    curve["formula:formula"] = analysis.load_formula(runs / "test" / "test__formula.jsonl")
    curve.update(analysis.load_specialist([runs / "model" / s for s in SEEDS], "test"))
    clips = sorted({c["clip"] for calls in curve.values() for c in calls})
    gold = {c["clip"]: c["gold"] for calls in curve.values() for c in calls}
    log_clips = [c for c in clips if gold[c] != "not_log"]
    scores = {name: analysis.clip_scores(calls, log_clips)["correct"] for name, calls in curve.items()}

    ref = ref_doc["pairs"]
    rng = np.random.default_rng(seed)
    rows = {}
    for key, boot in ref.items():
        a, b = key.split(" - ")
        if a not in scores or b not in scores:
            raise SystemExit(f"{key}: system missing from the recorded runs under {runs}")
        sf = analysis.sign_flip(scores[a], scores[b], n_perm, rng)
        if abs(sf["diff"] - boot["diff"]) > 1e-9 or sf["n"] != boot["n"]:
            raise SystemExit(f"{key}: rebuilt difference {sf['diff']:+.6f} (n={sf['n']}) differs from "
                             f"{test_json.name} ({boot['diff']:+.6f}, n={boot['n']}); inputs do not match")
        rows[key] = dict(diff=boot["diff"], n=sf["n"], p_boot=boot["p"], p_boot_holm=boot["p_holm"], p_perm=sf["p"])
    for row, adj in zip(rows.values(), analysis.holm([r["p_perm"] for r in rows.values()]), strict=True):
        row["p_perm_holm"] = adj
    return dict(source="docs/stats/test.json pairs; clip scores rebuilt from runs/test/test__{opus,sol}_med.jsonl, "
                       "runs/test/test__formula.jsonl, runs/model/camera_both{,_s1,_s2}/preds_real_test.jsonl",
                n_perm=n_perm, seed=seed, n_log=len(log_clips), pairs=rows)


def fmt_p(p: float) -> str:
    """A p-value with 4 decimals; below 0.0001 as '< 0.0001' rather than a misleading 0.0000."""
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def render(res: dict) -> str:
    """Markdown table: bootstrap p (as reported) next to the sign-flip p, both raw and Holm-adjusted."""
    L = ["# Paired tests on the test slice: bootstrap vs sign-flip permutation", "",
         f"{res['n_log']} Log clips, the same per-clip scores as `docs/stats/test.md`. Bootstrap p as reported "
         f"there (CI inversion, 10 000 resamples); sign-flip p from {res['n_perm']} random sign flips of the "
         f"per-clip differences (two-sided, +1 corrected). Holm over the same {len(res['pairs'])} tests. Written by "
         "`scripts/permutation_check.py` from the recorded predictions; nothing was re-evaluated.", "",
         "| a - b | diff | p (bootstrap) | p (sign-flip) | Holm (bootstrap) | Holm (sign-flip) |",
         "|---|---|---|---|---|---|"]
    for k, r in res["pairs"].items():
        L.append(f"| `{k}` | {r['diff']:+.3f} | " + " | ".join(
            fmt_p(r[c]) for c in ("p_boot", "p_perm", "p_boot_holm", "p_perm_holm")) + " |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="experiment outputs (default: ./runs)")
    ap.add_argument("--perm", type=int, default=100000, help="random sign flips per test (default 100000)")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", type=Path, default=OUT, help="output stem: <out>.json and <out>.md")
    ap.add_argument("--check", action="store_true", help="compare with the existing files instead of writing")
    a = ap.parse_args(argv)
    res = run(a.runs, a.perm, a.seed)
    js, md = json.dumps(res, indent=1) + "\n", render(res)
    if a.check:
        same = (a.out.with_suffix(".json").read_text() == js and a.out.with_suffix(".md").read_text() == md)
        print("permutation_check: " + ("identical" if same else "DIFFERS from the committed files"))
        return 0 if same else 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(js)
    a.out.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
