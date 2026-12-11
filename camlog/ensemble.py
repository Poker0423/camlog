"""Seed ensemble of the specialist: mean of the five seeds' clip probabilities, against the seed band.

    # 1. dev slice only: accuracy, top-2, not-Log recall and ECE (raw / existing dev-fitted temperatures)
    python -m camlog.ensemble dev --runs runs
    # 2. the single preregistered test evaluation (docs/preregistration_ensemble.md); refuses to run twice
    python -m camlog.ensemble test --runs runs --prereg docs/preregistration_ensemble.md

Why this needs no model run: every seed's per-clip class probabilities are recorded in
``<runs>/model/<run>/preds_real_{dev,test}.jsonl`` (field ``probs``, the softmax of the mean per-frame
log-probability, as in ``camlog.train`` and ``camlog predict``). The ensemble is their mean over seeds, answered by
its argmax, exactly what ``camlog predict --ckpt A B C D E`` computes from the checkpoints. The recorded
probabilities are rounded to 4 decimals; the dev report checks that this changes no answer against the
full-precision log-probabilities cached by ``camlog.calibration logits``, and both reports count the clips whose
top-1 / top-2 margin is within the rounding error.

Systems are scored with ``camlog.analysis`` (same clip sets, same bootstrap, same paired test as the headline
numbers): ``specialist:seeds3`` / ``seeds5`` pool the seeds' own answers (per clip, the mean correctness over the
seeds), ``specialist:ens3`` / ``ens5`` are the probability-average ensembles of seeds 0-2 and 0-4.

The ``test`` command reads the test predictions only if the preregistration is committed with no local changes,
records that commit, the input hashes and the command in a log, and refuses to run when its output exists.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from camlog import calibration as cal
from camlog.analysis import analyse, pct, sign_flip
from camlog.classes import CLASSES

SEEDS5 = cal.SEED_RUNS
SEEDS3 = SEEDS5[:3]                 # the seeds behind the headline test numbers and `camlog predict`'s threshold
NOT_LOG = "not_log"
B = 10000                           # clip-bootstrap resamples, as in docs/stats/test.json
BOOT_SEED = 20261201
N_PERM = 10000
ROUND_EPS = 1e-4                    # 4-decimal rounding: each mean prob is off by <= 5e-5, a margin by <= 1e-4
PRIMARY = ("specialist:ens5", "specialist:seeds3")
PAIRS = [PRIMARY, ("specialist:ens5", "specialist:seeds5"), ("specialist:ens5", "specialist:ens3")]
RECALL_GUARD = 0.05                 # the not-Log recall of ens5 may be at most this far below seeds3's
SYSTEM_LABEL = {"specialist:seeds3": "seed mean, seeds 0-2 (headline)", "specialist:seeds5": "seed mean, seeds 0-4",
                "specialist:ens3": "ensemble of seeds 0-2", "specialist:ens5": "ensemble of seeds 0-4"}


# ---------------------------------------------------------------- the ensemble
def read_preds(run_dir: Path, split: str) -> list[dict]:
    """The recorded ``preds_real_<split>.jsonl`` of one run."""
    path = Path(run_dir) / f"preds_real_{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prob_matrix(rows: list[dict], classes: list[str] = CLASSES) -> np.ndarray:
    """(clips, classes) probabilities of recorded rows, columns in ``classes`` order."""
    return np.array([[r["probs"][c] for c in classes] for r in rows], dtype=float)


def ensemble_rows(per_seed: list[list[dict]], classes: list[str] = CLASSES) -> list[dict]:
    """Mean of the seeds' clip probabilities; the answer is its argmax (ties: the first class in ``classes``).

    The runs must list the same clips with the same gold labels. Each returned row has the recorded fields
    (``item_id``, ``clip_id``, ``gold``, ``accept``, ``pred``, ``top2``, ``probs``) plus ``margin``, the top-1
    minus top-2 mean probability.
    """
    first = per_seed[0]
    for rows in per_seed[1:]:
        if [(r["item_id"], r["gold"], r["accept"]) for r in rows] != \
                [(r["item_id"], r["gold"], r["accept"]) for r in first]:
            raise ValueError("an ensemble needs runs with the same clips, in the same order, with the same gold")
    p = np.mean([prob_matrix(rows, classes) for rows in per_seed], axis=0)
    order = np.argsort(-p, axis=1, kind="stable")
    out = []
    for r, pi, oi in zip(first, p, order, strict=True):
        out.append({"item_id": r["item_id"], "clip_id": r["clip_id"], "gold": r["gold"], "accept": r["accept"],
                    "pred": classes[oi[0]], "top2": [classes[oi[0]], classes[oi[1]]],
                    "probs": {c: float(v) for c, v in zip(classes, pi, strict=True)},
                    "margin": float(pi[oi[0]] - pi[oi[1]])})
    return out


def as_calls(rows: list[dict], rot: int = 0) -> list[dict]:
    """Recorded / ensemble rows in the call format of ``camlog.analysis`` (as ``analysis.load_specialist``)."""
    return [dict(clip=r["clip_id"], gold=r["gold"], accept=r["accept"], pred=r["pred"], top2=r["top2"], err=False,
                 rot=rot, probs=r["probs"]) for r in rows]


def raw_ece(rows: list[dict]) -> list[float]:
    """[ECE, 2.5 %, 97.5 %] of the top-1 probability on the clips whose gold has a class (``camlog.calibration``)."""
    keep = [r for r in rows if r["gold"] in CLASSES]
    p = prob_matrix(keep)
    y = np.array([CLASSES.index(r["gold"]) for r in keep])
    return cal.ece_ci(p.max(1), (p.argmax(1) == y).astype(float))


def score(per_seed: dict[str, list[dict]], b: int = B, seed: int = BOOT_SEED) -> dict:
    """Every seed, both seed means and both ensembles through ``camlog.analysis.analyse``, plus raw ECE.

    Returns the ``analyse`` result (systems, pairs with Holm-adjusted p) with ``ece_raw`` per system, a sign-flip
    permutation p for the primary pair, and the near-tie count of each ensemble.
    """
    curve: dict[str, list[dict]] = {}
    for i, run in enumerate(SEEDS5):
        curve[f"specialist:{run}"] = as_calls(per_seed[run], i)
    curve["specialist:seeds3"] = [c for run in SEEDS3 for c in curve[f"specialist:{run}"]]
    curve["specialist:seeds5"] = [c for run in SEEDS5 for c in curve[f"specialist:{run}"]]
    ens = {"ens3": ensemble_rows([per_seed[r] for r in SEEDS3]), "ens5": ensemble_rows([per_seed[r] for r in SEEDS5])}
    for k, rows in ens.items():
        curve[f"specialist:{k}"] = as_calls(rows)
    res = analyse(curve, {}, b, seed, PAIRS)
    for run in SEEDS5:
        res["systems"][f"specialist:{run}"]["ece_raw"] = raw_ece(per_seed[run])
    for k, rows in ens.items():
        res["systems"][f"specialist:{k}"]["ece_raw"] = raw_ece(rows)
        res["systems"][f"specialist:{k}"]["near_ties"] = sum(r["margin"] < ROUND_EPS for r in rows)
    res["seed_band"] = _band(res, SEEDS5)
    a, b_ = (_correct(curve[name], res) for name in PRIMARY)
    res["primary_sign_flip"] = sign_flip(a, b_, N_PERM, np.random.default_rng(seed))
    res["runs"] = list(SEEDS5)
    return res


def _correct(calls: list[dict], res: dict) -> np.ndarray:
    """Per Log clip, mean correctness over the calls of that clip (the score ``analyse`` pairs)."""
    by: dict[str, list[bool]] = {}
    for c in calls:
        if c["gold"] != NOT_LOG:
            by.setdefault(c["clip"], []).append(c["pred"] in c["accept"])
    clips = sorted(by)
    if len(clips) != res["n_log"]:
        raise ValueError("clip sets differ between systems")
    return np.array([np.mean(by[c]) for c in clips])


def _band(res: dict, runs: tuple[str, ...]) -> dict:
    """min / max over the seeds of each headline metric (point estimates)."""
    S = res["systems"]
    out = {}
    for key in ("log_acc", "log_top2", "notlog_recall", "ece_raw"):
        v = [S[f"specialist:{r}"][key][0] for r in runs if S[f"specialist:{r}"].get(key)]
        if v:
            out[key] = {"min": float(min(v)), "max": float(max(v)), "values": [float(x) for x in v]}
    out["macro_recall"] = {"min": float(min(S[f"specialist:{r}"]["macro_recall"] for r in runs)),
                           "max": float(max(S[f"specialist:{r}"]["macro_recall"] for r in runs))}
    return out


def criterion(res: dict) -> dict:
    """The preregistered decision (docs/preregistration_ensemble.md): ens5 becomes the default iff
    (a) the paired Log-accuracy difference ens5 - seeds3 is positive with a 95 % CI that excludes 0, and
    (b) the difference ens5 - seeds5 is positive too (point estimate), and
    (c) ens5's not-Log recall is at most ``RECALL_GUARD`` below seeds3's."""
    p1 = res["pairs"][" - ".join(PRIMARY)]
    p2 = res["pairs"]["specialist:ens5 - specialist:seeds5"]
    r5 = res["systems"]["specialist:ens5"]["notlog_recall"][0]
    r3 = res["systems"]["specialist:seeds3"]["notlog_recall"][0]
    a, b_, c = p1["diff"] > 0 and p1["lo"] > 0, p2["diff"] > 0, r5 >= r3 - RECALL_GUARD - 1e-12
    return {"a_primary_ci_above_0": bool(a), "b_above_5seed_mean": bool(b_), "c_notlog_guard": bool(c),
            "met": bool(a and b_ and c)}


# ---------------------------------------------------------------- dev only: calibration from cached logits
def dev_calibration(cache: Path, temps: dict[str, float]) -> dict:
    """ECE / NLL / accuracy on real_dev, raw and with each seed's existing dev-fitted T (in-sample and LOO).

    Per seed: ``softmax(z)``, ``softmax(z / T)`` with the T of docs/stats/calibration.json, and the leave-one-out
    probabilities (each clip scored with the T fitted on the other clips). The ensembles average those per-seed
    probabilities; no new temperature is fitted. Also checks the recorded-probability ensemble's answers against
    the full-precision one.
    """
    z, y, ids = {}, None, None
    for run in SEEDS5:
        d = np.load(cache / run / f"{cal.FIT_SET}.npz")
        keep = np.array([g in CLASSES for g in d["gold"]])
        if ids is not None and list(d["item_id"][keep]) != ids:
            raise ValueError(f"{run}: cached clips differ from {SEEDS5[0]}")
        ids = list(d["item_id"][keep])
        y = np.array([CLASSES.index(g) for g in d["gold"][keep]])
        z[run] = d["z"][keep]
    probs = {run: {"raw": cal.softmax(z[run]), "T": cal.softmax(z[run], temps[run]),
                   "T_loo": cal.loo_probs(z[run], y)[0]} for run in SEEDS5}
    out: dict = {"n": len(y), "temperatures": {r: temps[r] for r in SEEDS5}, "systems": {}}
    for run in SEEDS5:
        out["systems"][run] = {k: _cal_stats(p, y) for k, p in probs[run].items()}
    for name, runs in (("ens3", SEEDS3), ("ens5", SEEDS5)):
        out["systems"][name] = {k: _cal_stats(np.mean([probs[r][k] for r in runs], 0), y)
                                for k in ("raw", "T", "T_loo")}
    out["band"] = {k: {"min": min(out["systems"][r][k]["ece"][0] for r in SEEDS5),
                       "max": max(out["systems"][r][k]["ece"][0] for r in SEEDS5)} for k in ("raw", "T", "T_loo")}
    out["item_id"] = ids
    return out


def _cal_stats(p: np.ndarray, y: np.ndarray) -> dict:
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    return {"ece": cal.ece_ci(conf, correct), "nll": float(np.mean(-np.log(np.maximum(p[np.arange(len(y)), y],
                                                                                         1e-300)))),
            "acc_all": float(correct.mean()), "mean_conf": float(conf.mean()), "argmax": p.argmax(1).tolist()}


def recorded_vs_full(cal_res: dict, ens_rows: list[dict]) -> int:
    """Clips where the recorded-probability ens5 answers differently from the full-precision raw ens5."""
    full = dict(zip(cal_res["item_id"], cal_res["systems"]["ens5"]["raw"]["argmax"], strict=True))
    return sum(CLASSES[full[r["item_id"]]] != r["pred"] for r in ens_rows if r["item_id"] in full)


# ---------------------------------------------------------------- reports
SYSTEM_ROWS = ("specialist:seeds3", "specialist:seeds5", "specialist:ens3", "specialist:ens5")


def _metric_rows(res: dict) -> list[str]:
    S = res["systems"]
    lines = ["| system | Log acc | top-2 | macro recall | not-Log recall | raw ECE (all clips) |",
             "|---|---|---|---|---|---|"]
    for run in SEEDS5:
        s = S[f"specialist:{run}"]
        lines.append(f"| seed {cal.SEED_OF[run]} (`{run}`) | {s['log_acc'][0]:.3f} | {s['log_top2'][0]:.3f} | "
                     f"{s['macro_recall']:.3f} | {s['notlog_recall'][0]:.3f} | {s['ece_raw'][0]:.3f} |")
    for name in SYSTEM_ROWS:
        s = S[name]
        ece = f"{_ci3(s['ece_raw'])}" if "ece_raw" in s else "-"
        lines.append(f"| **{SYSTEM_LABEL[name]}** | {pct(s['log_acc'])} | {pct(s['log_top2'])} | "
                     f"{s['macro_recall']:.3f} | {pct(s['notlog_recall'])} | {ece} |")
    band = res["seed_band"]
    lines.append(f"| seed band (min-max, 5 seeds) | {_mm(band['log_acc'])} | {_mm(band['log_top2'])} | "
                 f"{_mm(band['macro_recall'])} | {_mm(band['notlog_recall'])} | {_mm(band['ece_raw'])} |")
    return lines


def _pair_rows(res: dict) -> list[str]:
    lines = ["| comparison (Log accuracy) | difference [95 % CI] | p (bootstrap) | p (Holm, 3 pairs) | "
             "clips better / worse |", "|---|---|---|---|---|"]
    for k, d in res["pairs"].items():
        a, b_ = k.split(" - ")
        lines.append(f"| {SYSTEM_LABEL[a]} - {SYSTEM_LABEL[b_]} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | "
                     f"{d['p']:.3f} | {d['p_holm']:.3f} | {d['a_only']} / {d['b_only']} |")
    return lines


def render_dev(res: dict) -> str:
    """docs/tables/ensemble_dev.md."""
    c = res["calibration"]
    lines = ["# Seed ensemble of the specialist on real_dev", "",
             "Generated by `python -m camlog.ensemble dev` from the recorded `preds_real_dev.jsonl` of the five "
             "seeds (accuracy) and the full-precision dev log-probabilities cached by `camlog.calibration logits` "
             f"(calibration). {res['n_log']} Log and {res['n_notlog']} not-Log clips; 95 % clip-bootstrap CIs "
             f"({res['B']} resamples). The test slice is not read.", "",
             "## Accuracy", ""] + _metric_rows(res) + ["", "Paired differences on the same Log clips "
                                                       "(`camlog.analysis.paired`):", ""] + _pair_rows(res)
    lines += ["", "## Calibration (ECE, 10 bins, all clips with a class)", "",
              "`T`: each seed's softmax divided by its existing dev-fitted temperature (docs/stats/calibration.json; "
              "in-sample on dev). `T, LOO`: each clip scored with the temperatures fitted on the other dev clips, "
              "the honest dev number. The ensembles average the seeds' probabilities; no temperature is fitted for "
              "them.", "",
              "| system | ECE raw | ECE with T | ECE with T, LOO | NLL raw → T, LOO | accuracy raw / T (all clips) |",
              "|---|---|---|---|---|---|"]
    for name in (*SEEDS5, "ens3", "ens5"):
        s = c["systems"][name]
        label = f"seed {cal.SEED_OF[name]}" if name in SEEDS5 else f"**{SYSTEM_LABEL['specialist:' + name]}**"
        lines.append(f"| {label} | {_ci3(s['raw']['ece'])} | {_ci3(s['T']['ece'])} | {_ci3(s['T_loo']['ece'])} | "
                     f"{s['raw']['nll']:.2f} → {s['T_loo']['nll']:.2f} | {s['raw']['acc_all']:.3f} / "
                     f"{s['T']['acc_all']:.3f} |")
    bd = c["band"]
    lines.append(f"| seed band (min-max) | {_mm(bd['raw'])} | {_mm(bd['T'])} | {_mm(bd['T_loo'])} | | |")
    e = res["systems"]["specialist:ens5"]
    lines += ["", f"Rounding check: the 5-seed ensemble of the recorded (4-decimal) probabilities answers differently "
              f"from the full-precision ensemble on {res['recorded_vs_full_mismatch']} of {c['n']} dev clips; "
              f"{e['near_ties']} clips have a top-1 / top-2 margin below {ROUND_EPS:g}."]
    return "\n".join(lines) + "\n"


def render_test(res: dict) -> str:
    """docs/tables/ensemble_test.md."""
    crit = res["criterion"]
    sf = res["primary_sign_flip"]
    lines = ["# Seed ensemble of the specialist on real_test (the single preregistered evaluation)", "",
             f"Generated once by `python -m camlog.ensemble test` on {res['log']['utc']} from the recorded "
             "`preds_real_test.jsonl` of the five seeds (no model was re-run), after the preregistration "
             f"[`{res['log']['prereg']}`](../preregistration_ensemble.md) was committed in "
             f"`{res['log']['prereg_commit'][:10]}`. {res['n_log']} Log and {res['n_notlog']} not-Log clips; "
             f"95 % clip-bootstrap CIs ({res['B']} resamples).", "", "## Accuracy", ""] + _metric_rows(res)
    lines += ["", "Paired differences on the same Log clips (`camlog.analysis.paired`); the first row is the "
              "preregistered primary comparison:", ""] + _pair_rows(res)
    lines += ["", f"Sign-flip permutation p of the primary comparison: {sf['p']:.3f} ({sf['n_perm']} permutations).",
              "", "## Preregistered criterion", "",
              f"- (a) ensemble of seeds 0-4 minus the seed-0-2 mean > 0 with a 95 % CI above 0: "
              f"**{_yes(crit['a_primary_ci_above_0'])}**",
              f"- (b) ensemble minus the seed-0-4 mean > 0: **{_yes(crit['b_above_5seed_mean'])}**",
              f"- (c) not-Log recall at most {RECALL_GUARD} below the seed-0-2 mean: "
              f"**{_yes(crit['c_notlog_guard'])}**", "",
              f"Criterion met: **{_yes(crit['met'])}**. "
              + ("The 5-seed ensemble becomes the default specialist." if crit["met"] else
                 "The seed-0-2 mean stays the headline and `camlog predict` is unchanged."), "",
              f"Rounding: {res['systems']['specialist:ens5']['near_ties']} test clips have a 5-seed top-1 / top-2 "
              f"margin below {ROUND_EPS:g} (an answer that 4-decimal rounding could flip)."]
    return "\n".join(lines) + "\n"


def _yes(v: bool) -> str:
    return "yes" if v else "no"


def _ci3(v: list[float]) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def _mm(d: dict) -> str:
    return f"{d['min']:.3f}-{d['max']:.3f}"


# ---------------------------------------------------------------- commands
def load_split(runs: Path, split: str) -> dict[str, list[dict]]:
    """{run: recorded rows} of the five seeds on one split."""
    return {run: read_preds(runs / "model" / run, split) for run in SEEDS5}


def run_dev(runs: Path, calib_stats: Path, b: int = B) -> dict:
    """Accuracy and calibration of seeds, seed means and ensembles on real_dev."""
    per_seed = load_split(runs, "dev")
    res = score(per_seed, b)
    temps = {r: float(v["T"]) for r, v in json.loads(calib_stats.read_text())["runs"].items()}
    res["calibration"] = dev_calibration(cal.cache_dir(runs), temps)
    res["recorded_vs_full_mismatch"] = recorded_vs_full(res["calibration"],
                                                        ensemble_rows([per_seed[r] for r in SEEDS5]))
    return res


def committed(path: Path) -> str:
    """The commit that last changed ``path``; exits if the file is untracked or has uncommitted changes."""
    def git(*args: str, check: bool = True) -> str:
        return subprocess.run(["git", *args], cwd=path.resolve().parent, capture_output=True, text=True,
                              check=check).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", path.resolve().name)
        commit = git("log", "-1", "--format=%H", "--", path.resolve().name, check=False)  # fails without commits
    except (subprocess.CalledProcessError, FileNotFoundError) as ex:
        raise SystemExit(f"{path}: cannot ask git whether it is committed ({ex})") from ex
    if not commit or dirty:
        raise SystemExit(f"{path}: commit the preregistration (with no local changes) before the test evaluation")
    return commit


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_test(runs: Path, prereg: Path, out: Path, argv: list[str]) -> dict:
    """The single test evaluation: refuses if ``out`` exists or the preregistration is not committed."""
    if out.with_suffix(".json").exists():
        raise SystemExit(f"{out.with_suffix('.json')} exists: the preregistered test evaluation runs once")
    prereg_commit = committed(prereg)
    files = [runs / "model" / r / "preds_real_test.jsonl" for r in SEEDS5]
    log = {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "prereg": prereg.name,
           "prereg_commit": prereg_commit, "command": "python -m camlog.ensemble " + " ".join(argv),
           "inputs": {f"{f.parent.name}/{f.name}": sha256(f) for f in files}}
    res = score(load_split(runs, "test"))
    res["criterion"] = criterion(res)
    res["log"] = log
    return res


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dv = sub.add_parser("dev", help="real_dev: ensemble vs seed band, accuracy and calibration")
    dv.add_argument("--runs", type=Path, default=Path("runs"))
    dv.add_argument("--calibration", type=Path, default=Path("docs/stats/calibration.json"),
                    help="the existing dev-fitted temperatures (python -m camlog.calibration report)")
    dv.add_argument("--table", type=Path, default=Path("docs/tables/ensemble_dev.md"))
    dv.add_argument("--stats", type=Path, default=Path("docs/stats/ensemble_dev.json"))
    ts = sub.add_parser("test", help="the single preregistered test evaluation (runs once)")
    ts.add_argument("--runs", type=Path, default=Path("runs"))
    ts.add_argument("--prereg", type=Path, default=Path("docs/preregistration_ensemble.md"))
    ts.add_argument("--out", type=Path, default=None,
                    help="output stem (default <runs>/analysis/ensemble/test): .json, .md and .log")
    ts.add_argument("--table", type=Path, default=Path("docs/tables/ensemble_test.md"))
    ts.add_argument("--stats", type=Path, default=Path("docs/stats/ensemble_test.json"))
    a = ap.parse_args(argv)
    if a.cmd == "dev":
        res = run_dev(a.runs, a.calibration)
        md = render_dev(res)
        writes = {a.stats: json.dumps(res, indent=1) + "\n", a.table: md}
    else:
        out = a.out or a.runs / "analysis" / "ensemble" / "test"
        res = run_test(a.runs, a.prereg, out, argv)
        md = render_test(res)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
        out.with_suffix(".md").write_text(md)
        out.with_suffix(".log").write_text(json.dumps(res["log"], indent=1) + "\n")
        writes = {a.table: md}
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out.with_suffix(".json"), a.stats)
    for p, text in writes.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
