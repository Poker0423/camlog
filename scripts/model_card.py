"""Write the result tables of docs/MODEL_CARD.md from the recorded statistics.

The model card quotes no number by hand. Its tables sit between ``<!-- BEGIN model_card.py:<block> -->`` and
``<!-- END model_card.py:<block> -->`` markers and are rendered here:

- ``test``: the held-out real test slice, from ``docs/stats/test.json`` (``camlog.analysis``) and
  ``docs/stats/selective_test.json`` (``camlog.selective``). Clip-bootstrap 95 % CIs as recorded there.
- ``other``: the other evaluation sets of each seed, from ``<runs>/model/<seed>/metrics.json`` (``camlog.train``).
  Those files store accuracies and item counts but no CIs, so the CIs here are Wilson 95 % intervals that treat
  items as independent.

Usage:
    python scripts/model_card.py --runs runs           # rewrite the tables in docs/MODEL_CARD.md
    python scripts/model_card.py --runs runs --check   # exit 1 if a table differs from what the files give
Without ``<runs>/model`` the ``other`` block is left as it is (and not checked).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "docs" / "MODEL_CARD.md"
STATS = ROOT / "docs" / "stats"
# the five seed runs of the frozen config; seeds 0-2 are the headline ensemble, 3 and 4 were added for the spread
SEEDS = ("camera_both", "camera_both_s1", "camera_both_s2", "camera_both_s3", "camera_both_s4")
SEED_OF = {run: k for k, run in enumerate(SEEDS)}  # --seed of each run (scripts/legacy/)

TEST_ROWS = [  # (system in test.json, label)
    ("specialist:camera_both", "Specialist, seed 0 (`camera_both`)"),
    ("specialist:camera_both_s1", "Specialist, seed 1 (`camera_both_s1`)"),
    ("specialist:camera_both_s2", "Specialist, seed 2 (`camera_both_s2`)"),
    ("specialist:seeds", "**Specialist, mean of the 3 seeds**"),
    ("formula:formula", "Reference: formula baseline (no learning)"),
    ("opus:full", "Reference: Claude Opus 5.5 + measurement tools"),
    ("opus:expert", "Reference: Claude Opus 5.5 + tools + this specialist as a tool"),
    ("sol:expert", "Reference: GPT-6.2 Sol + tools + this specialist as a tool (1 option order)"),
]
TEST_COLS = [("log_acc", "Log acc"), ("log_top2", "top-2"), ("log_family", "right brand"),
             ("notlog_recall", "not-Log recall"), ("log_false_notlog", "Log called not-Log")]
PAIRS = ["specialist:seeds - formula:formula", "specialist:seeds - opus:full", "opus:expert - specialist:seeds"]
OTHER_SETS = [  # (key in metrics.json, what it is; descriptions of the benchmark sets follow its README)
    ("real_dev", "the dev slice of the real footage; it chose the arm and the network, so it is optimistic"),
    ("synth_scene", "the benchmark's synthetic natural scenes, scene-linear HDR images encoded with every curve"),
    ("real_chart", "photographed colour charts"),
    ("reencode", "real frames decoded and re-encoded with every curve"),
]
DOMINANT = 0.4  # flag a set where one gold curve holds at least this share of the Log items
BLOCK = re.compile(r"(<!-- BEGIN model_card\.py:(\w+) -->\n)(.*?)(<!-- END model_card\.py:\2 -->)", re.S)


def ci(v: list[float]) -> str:
    """[point, lo, hi] -> '0.170 [0.133, 0.211]'."""
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def signed_ci(d: dict) -> str:
    """A paired difference of test.json -> '+0.083 [+0.031, +0.135]'."""
    return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion k/n (95 % by default)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def prop_ci(rate: float, n: int) -> str:
    """A rounded rate over n items -> '0.200 [0.121, 0.312]' (count recovered as round(rate * n))."""
    k = round(rate * n)
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def render_test(test: dict, selective: dict) -> str:
    """The ``test`` block: accuracy table, paired differences, and the dev-calibrated reject option."""
    head = "| system | " + " | ".join(label for _, label in TEST_COLS) + " |"
    lines = [f"Real test slice: {test['n_log']} Log clips and {test['n_notlog']} graded not-Log clips, one score per "
             f"clip (seed rows: mean over the 3 seeds), 95 % clip-bootstrap CIs ({test['B']} resamples). "
             "Source: `docs/stats/test.json`.", "", head, "|---" * (len(TEST_COLS) + 1) + "|"]
    for system, label in TEST_ROWS:
        s = test["systems"][system]
        lines.append(f"| {label} | " + " | ".join(ci(s[k]) for k, _ in TEST_COLS) + " |")
    lines += ["", f"Paired differences in Log accuracy on the same clips (p (Holm): adjusted over all "
              f"{len(test['pairs'])} paired tests of `docs/stats/test.md`):", "",
              "| a - b | difference | p | p (Holm) | clips a better / b better |", "|---|---|---|---|---|"]
    for name in PAIRS:
        d = test["pairs"][name]
        lines.append(f"| {name} | {signed_ci(d)} | {d['p']:.4f} | {d['p_holm']:.4f} | "
                     f"{d['a_only']} / {d['b_only']} |")
    r = selective["selective"]["msp"]["0.8"]
    lines += ["", "Reject option (max softmax of the seed ensemble, threshold set on real_dev for 80 % coverage, "
              "`raw` rule; source: `docs/stats/selective_test.json`):", "",
              "| answered (all test clips) | accuracy when answering (Log) | dual metric (right, and abstains on "
              "the probe twin) |", "|---|---|---|",
              f"| {ci(r['test_coverage_all'])} | {ci(r['test_sel_acc_log'])} | {ci(r['raw_dual'])} |"]
    return "\n".join(lines) + "\n"


def render_other(metrics: dict[str, dict]) -> str:
    """The ``other`` block: per-seed accuracy on the remaining evaluation sets, Wilson CIs."""
    seeds = [s for s in SEEDS if s in metrics]
    head = "| set | Log items | " + " | ".join(f"seed {SEED_OF[s]}" for s in seeds) + " |"
    lines = ["Log accuracy per seed with Wilson 95 % CIs (items treated as independent). Source: "
             "`runs/model/<run>/metrics.json`.", "", head, "|---|---|" + "---|" * len(seeds)]
    for key, _ in OTHER_SETS:
        n = metrics[seeds[0]][key]["n_log"]
        lines.append(f"| {key} | {n} | " + " | ".join(prop_ci(metrics[s][key]["acc"], n) for s in seeds) + " |")
    lines.append("")
    for key, what in OTHER_SETS:
        lines.append(f"- `{key}`: {what}.{_dominant_note(metrics, seeds, key)}")
    lines += ["", "not-Log recall per seed on the sets that have not-Log items:", "",
              "| set | not-Log items | " + " | ".join(f"seed {SEED_OF[s]}" for s in seeds) + " |",
              "|---|---|" + "---|" * len(seeds)]
    for key, _ in OTHER_SETS:
        n = metrics[seeds[0]][key].get("n_not_log", 0)
        if n:
            lines.append(f"| {key} | {n} | "
                         + " | ".join(prop_ci(metrics[s][key]["not_log_detected"], n) for s in seeds) + " |")
    accs = " / ".join(f"{metrics[s]['synth_val']['camera']['acc']:.3f}" for s in seeds)
    lines += ["", f"Synthetic validation (held-out panoramas, `camera` arm, fixed render seed): {accs} for seeds "
              f"{' / '.join(str(SEED_OF[s]) for s in seeds)}. `metrics.json` does not record the number of renders, "
              "so no CI; the spread over seeds is the uncertainty to read.", "",
              f"Mean, sd and min-max over the {len(seeds)} seeds on every set, `real_test` included: "
              "[docs/tables/seed_spread.md](tables/seed_spread.md) (`scripts/seed_spread.py`)."]
    return "\n".join(lines) + "\n"


def _dominant_note(metrics: dict[str, dict], seeds: list[str], key: str) -> str:
    """A sentence if one gold curve holds most Log items of a set (its accuracy then mostly measures that curve)."""
    per = {s: {c: tuple(map(int, v.split("/"))) for c, v in metrics[s][key]["per_class"].items()} for s in seeds}
    first = per[seeds[0]]
    total = sum(n for _, n in first.values())
    curve, (_, n) = max(first.items(), key=lambda kv: kv[1][1])
    if n < DOMINANT * total:
        return ""
    right = ", ".join(f"{per[s][curve][0]}/{n}" for s in seeds)
    rest = ", ".join(f"{sum(k for c, (k, _) in per[s].items() if c != curve)}/{total - n}" for s in seeds)
    return (f" {n} of its {total} Log items are `{curve}` (right per seed: {right}); on the other curves the seeds "
            f"are right on {rest}.")


def load_metrics(runs: Path) -> dict[str, dict] | None:
    """{run: metrics.json} of the five seeds, or None if any is missing."""
    files = {s: runs / "model" / s / "metrics.json" for s in SEEDS}
    if not all(f.is_file() for f in files.values()):
        return None
    return {s: json.loads(f.read_text()) for s, f in files.items()}


def blocks(card_text: str) -> dict[str, str]:
    """{block name: current body} of a model card."""
    return {m.group(2): m.group(3) for m in BLOCK.finditer(card_text)}


def render(stats: Path = STATS, runs: Path | None = None) -> dict[str, str]:
    """{block name: body} that the recorded files give; ``other`` only if the runs are present."""
    out = {"test": render_test(json.loads((stats / "test.json").read_text()),
                               json.loads((stats / "selective_test.json").read_text()))}
    metrics = load_metrics(runs) if runs else None
    if metrics is not None:
        out["other"] = render_other(metrics)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help="directory with model/<run>/metrics.json")
    ap.add_argument("--card", type=Path, default=CARD, help="model card to update (default docs/MODEL_CARD.md)")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if a block is out of date")
    a = ap.parse_args(argv)
    text = a.card.read_text()
    new = render(STATS, a.runs)
    if "other" not in new:
        print(f"no metrics.json of {', '.join(SEEDS)} under {a.runs}/model: block 'other' not rendered",
              file=sys.stderr)
    current = blocks(text)
    stale = [name for name, body in new.items() if current.get(name) != body]
    if a.check:
        for name in stale:
            print(f"{a.card}: block '{name}' differs from the recorded files (run scripts/model_card.py)")
        return 1 if stale else 0
    missing = [name for name in new if name not in current]
    if missing:
        print(f"{a.card} has no markers for block(s) {missing}", file=sys.stderr)
        return 1
    a.card.write_text(BLOCK.sub(lambda m: m.group(1) + new.get(m.group(2), m.group(3)) + m.group(4), text))
    print(f"{a.card}: updated {', '.join(stale) or 'nothing (already current)'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
