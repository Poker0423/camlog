"""Specialist v2, part 1: compare the v2 training-data variants with v1 on the dev slice and the synthetic sets.

    python scripts/v2_dev.py --runs runs            # -> docs/tables/v2_dev.md, docs/stats/v2_dev.json
    python scripts/v2_dev.py --runs runs --check    # exit 1 if the table or the statistics are out of date

Inputs, all recorded under ``--runs`` (nothing is recomputed here):

* ``model/<run>/metrics.json`` of the five v1 seeds (``camera_both``, ``_s1`` ... ``_s4``) and of every v2 variant
  (``model/v2_*``): Log accuracy and not-Log recall on real_dev, synth_scene, reencode and real_chart, and the
  held-out synthetic validation accuracy. Only those keys are read; the test-slice entries of the v1 metrics
  are never opened.
* ``robustness/results.json`` (v1, ``scripts/robustness.py evaluate``) and ``robustness_v2/results.json`` (the v2
  variants, same script with ``--models``): real_dev re-delivered as JPEG q70 and H.264 CRF 30.

The selection rule below was fixed before any v2 model was trained (see docs/findings_v2_dev.md):

* ``composite`` = mean of four Log accuracies: real_dev clean, synth_scene, reencode, and real_dev re-delivered
  (mean of JPEG q70 and H.264 CRF 30). real_dev alone cannot rank models (65 Log clips; every v1 seed scores
  12 or 13 right), so the composite pools the 681 Log clips of three sets plus the delivery condition.
* A variant is **eligible** if it stays inside the v1 5-seed band on the guard metrics: real_dev Log accuracy,
  real_dev not-Log recall and synth_scene not-Log recall each at least the v1 seed minimum.
* A variant **beats v1** if it is eligible and its composite is above the v1 5-seed maximum. The final config
  is the eligible variant with the highest composite above that maximum, else "none" (keep v1).
* The fourth training slot combines the single changes whose composite is at least the v1 seed minimum (not
  clearly harmful), if there are at least two; otherwise it is not used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camlog.train import summarise  # noqa: E402

TABLE = ROOT / "docs" / "tables" / "v2_dev.md"
STATS = ROOT / "docs" / "stats" / "v2_dev.json"
V1 = ("camera_both", "camera_both_s1", "camera_both_s2", "camera_both_s3", "camera_both_s4")
SETS = ("real_dev", "synth_scene", "reencode", "real_chart")
DELIVERY = ("jpeg:70", "h264:30")          # the re-delivered real_dev conditions of the composite
COMPOSITE = ("real_dev", "synth_scene", "reencode", "real_dev_delivered")
GUARDS = (("real_dev", "acc"), ("real_dev", "not_log_detected"), ("synth_scene", "not_log_detected"))
# what each variant changes (camlog.train flags); filled in when a variant is trained
VARIANTS: dict[str, str] = {
    "v2_codec": "--codec-aug 0.5",
    "v2_optics": "--optics-aug 0.5",
    "v2_graded": "--graded-negatives 0.5",
}


def guard(path: Path) -> Path:
    """Refuse a test-slice file: this comparison is dev / synthetic only."""
    if "test" in path.name.lower():
        raise SystemExit(f"{path}: refusing a test-slice input; v2 selection uses real_dev and synthetic sets")
    return path


def variants(runs: Path) -> list[str]:
    """v2 runs with a metrics.json, the declared ones first in declaration order."""
    found = sorted(p.parent.name for p in (runs / "model").glob("v2_*/metrics.json"))
    return [v for v in VARIANTS if v in found] + [v for v in found if v not in VARIANTS]


def model_metrics(runs: Path, run: str) -> dict:
    """The dev / synthetic summaries of one run (``camlog.train.summarise`` output) and its synthetic val."""
    m = json.loads(guard(runs / "model" / run / "metrics.json").read_text())
    out = {s: {k: m[s][k] for k in ("n_log", "n_not_log", "acc", "macro_acc", "said_not_log",
                                    "not_log_detected", "per_class") if k in m[s]}
           for s in SETS if s in m}
    out["synth_val"] = round(float(m["synth_val"]["camera"]["acc"]), 4)
    out["args"] = {k: m["args"].get(k, 0.0) for k in ("codec_aug", "optics_aug", "graded_negatives", "seed",
                                                      "steps")}
    return out


def delivered(res: dict, run: str) -> dict[str, dict]:
    """real_dev summaries of one run under each DELIVERY condition, from a robustness results.json."""
    items = res["items"]["real_dev"]
    out = {}
    for cond in DELIVERY:
        preds = res["preds"][cond][run]["real_dev"]
        rows = [{"gold": it["gold"], "accept": it["accept"], "pred": p[0], "top2": p} for it, p in
                zip(items, preds, strict=True)]
        out[cond] = summarise(rows)
    return out


def score(m: dict, deliv: dict[str, dict]) -> dict:
    """The selection quantities of one model."""
    acc = {s: m[s]["acc"] for s in ("real_dev", "synth_scene", "reencode")}
    acc["real_dev_delivered"] = round(float(np.mean([deliv[c]["acc"] for c in DELIVERY])), 4)
    return {**acc, "composite": round(float(np.mean([acc[k] for k in COMPOSITE])), 4),
            **{f"{s}:{k}": m[s][k] for s, k in GUARDS}}


def analyse(runs: Path) -> dict:
    res_v1 = json.loads(guard(runs / "robustness" / "results.json").read_text())
    v1 = {}
    for r in V1:
        m = model_metrics(runs, r)
        d = delivered(res_v1, r)
        v1[r] = {"metrics": m, "delivered": d, "score": score(m, d)}
    keys = list(v1[V1[0]]["score"])
    band = {k: {"min": min(v1[r]["score"][k] for r in V1), "max": max(v1[r]["score"][k] for r in V1),
                "mean": round(float(np.mean([v1[r]["score"][k] for r in V1])), 4)} for k in keys}
    v2_path = runs / "robustness_v2" / "results.json"
    res_v2 = json.loads(guard(v2_path).read_text()) if v2_path.is_file() else {"meta": {"runs": []}}
    v2 = {}
    for r in variants(runs):
        m = model_metrics(runs, r)
        if r not in res_v2["meta"]["runs"]:
            raise SystemExit(f"{r}: no delivered-real_dev predictions in {v2_path}; run scripts/robustness.py "
                             f"evaluate --models {r} --kinds jpeg h264 --out {v2_path}")
        d = delivered(res_v2, r)
        s = score(m, d)
        eligible = all(s[f"{a}:{b}"] >= band[f"{a}:{b}"]["min"] for a, b in GUARDS)
        v2[r] = {"metrics": m, "delivered": d, "score": s, "flags": VARIANTS.get(r, ""),
                 "eligible": eligible, "beats_v1": eligible and s["composite"] > band["composite"]["max"],
                 "not_harmful": s["composite"] >= band["composite"]["min"]}
    winners = sorted((r for r in v2 if v2[r]["beats_v1"]), key=lambda r: -v2[r]["score"]["composite"])
    singles = [r for r in ("v2_codec", "v2_optics", "v2_graded") if r in v2]
    combine = [r for r in singles if v2[r]["not_harmful"]]
    return {"v1_runs": list(V1), "v1": v1, "v1_band": band, "v2": v2, "delivery": list(DELIVERY),
            "composite_of": list(COMPOSITE), "guards": [f"{a}:{b}" for a, b in GUARDS],
            "fourth_variant_combines": combine if len(combine) >= 2 else [],
            "selected": winners[0] if winners else "none",
            "v1_seed0_composite": v1[V1[0]]["score"]["composite"]}


def _f(x: float | None) -> str:
    return "" if x is None else f"{x:.3f}"


def render(st: dict) -> str:
    band, v1, v2 = st["v1_band"], st["v1"], st["v2"]
    lines = ["# Specialist v2 on the dev slice and the synthetic sets", "",
             "Generated by `scripts/v2_dev.py` from `runs/model/*/metrics.json`, `runs/robustness/results.json` "
             "(v1) and `runs/robustness_v2/results.json` (v2); do not edit by hand. All runs: seed 0 unless "
             "named `_s<k>`, 20 000 steps, camera arm, both branches. The test slice was not used.", "",
             "Log accuracy per set (real_dev 65 Log clips, synth_scene 550, reencode 66, real_chart 30); "
             "`delivered` = real_dev re-delivered, mean of JPEG q70 and H.264 CRF 30; `composite` = mean of the "
             "first four columns (the selection score). not-Log recall: real_dev 19 clips, synth_scene 50.", "",
             "| model | flags | real_dev | synth_scene | reencode | delivered | **composite** | real_chart | "
             "nL recall dev | nL recall synth | Log called nL (dev) | synth val | eligible | beats v1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name: str, flags: str, e: dict, extra: tuple[str, str]) -> str:
        m, s = e["metrics"], e["score"]
        return (f"| {name} | {flags} | {_f(s['real_dev'])} | {_f(s['synth_scene'])} | {_f(s['reencode'])} | "
                f"{_f(s['real_dev_delivered'])} | **{_f(s['composite'])}** | {_f(m['real_chart']['acc'])} | "
                f"{_f(m['real_dev']['not_log_detected'])} | {_f(m['synth_scene']['not_log_detected'])} | "
                f"{_f(m['real_dev']['said_not_log'])} | {_f(m['synth_val'])} | {extra[0]} | {extra[1]} |")

    for r in st["v1_runs"]:
        lines.append(row(r + " (v1)", "", v1[r], ("", "")))
    lines.append(f"| v1 5-seed band (min-max) | | {_f(band['real_dev']['min'])}-{_f(band['real_dev']['max'])} | "
                 f"{_f(band['synth_scene']['min'])}-{_f(band['synth_scene']['max'])} | "
                 f"{_f(band['reencode']['min'])}-{_f(band['reencode']['max'])} | "
                 f"{_f(band['real_dev_delivered']['min'])}-{_f(band['real_dev_delivered']['max'])} | "
                 f"**{_f(band['composite']['min'])}-{_f(band['composite']['max'])}** | | "
                 f"{_f(band['real_dev:not_log_detected']['min'])}-{_f(band['real_dev:not_log_detected']['max'])} | "
                 f"{_f(band['synth_scene:not_log_detected']['min'])}-"
                 f"{_f(band['synth_scene:not_log_detected']['max'])} | | | | |")
    for r, e in v2.items():
        lines.append(row(r, f"`{e['flags']}`" if e["flags"] else "", e,
                         ("yes" if e["eligible"] else "no", "yes" if e["beats_v1"] else "no")))
    lines += ["", f"Selected config: **{st['selected']}**"
              + (" (no variant beats the v1 seed band; keep v1)." if st["selected"] == "none" else "."), ""]
    lines += ["## real_dev under each delivery condition (Log accuracy / share of Log clips called not Log)", "",
              "| model | " + " | ".join(st["delivery"]) + " |", "|---|" + "---|" * len(st["delivery"])]
    for name, e in [(r + " (v1)", v1[r]) for r in st["v1_runs"]] + list(v2.items()):
        lines.append(f"| {name} | " + " | ".join(f"{_f(e['delivered'][c]['acc'])} / "
                                                 f"{_f(e['delivered'][c]['said_not_log'])}"
                                                 for c in st["delivery"]) + " |")
    lines += ["", "## Per-curve real_dev Log accuracy (clips right / clips)", ""]
    names = [(r + " (v1)", v1[r]) for r in st["v1_runs"][:1]] + list(v2.items())
    curves = sorted(v1[st["v1_runs"][0]]["metrics"]["real_dev"]["per_class"])
    lines += ["| curve | " + " | ".join(n for n, _ in names) + " |", "|---|" + "---|" * len(names)]
    for c in curves:
        lines.append(f"| {c} | " + " | ".join(e["metrics"]["real_dev"]["per_class"].get(c, "") for _, e in names)
                     + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=Path(os.environ.get("CAMLOG_RUNS", "runs")))
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--stats", type=Path, default=STATS)
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if table or stats are out of date")
    a = ap.parse_args(argv)
    st = analyse(a.runs)
    outputs = {a.table: render(st), a.stats: json.dumps(st, indent=1, sort_keys=True) + "\n"}
    if a.check:
        stale = [str(p) for p, text in outputs.items() if not p.is_file() or p.read_text() != text]
        if stale:
            print("out of date: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    for p, text in outputs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(f"wrote {a.table}, {a.stats}; selected: {st['selected']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
