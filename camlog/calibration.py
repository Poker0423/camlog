"""Temperature scaling of the specialist, fitted on real_dev only; ECE and reliability before / after.

    # 1. clip log-probabilities of each checkpoint on the dev slice and the synthetic sets (GPU or CPU)
    python -m camlog.calibration logits --runs runs --data-root data/CameraLogBench \
        --sets real_dev=splits/real_dev.jsonl synth_scene=data/CameraLogBench/annotations/synth_scene.jsonl \
               reencode=data/CameraLogBench/annotations/reencode.jsonl \
               real_chart=data/CameraLogBench/annotations/real_chart.jsonl
    # 2. fit one temperature per seed on real_dev, write the table, the statistics and the reliability figure
    python -m camlog.calibration report --runs runs

Why temperature scaling: the softmax of the specialist is what `camlog predict` shows and what the reject option
thresholds, so it should mean what it says. One scalar T per checkpoint divides the clip logits; it cannot change
any answer (the argmax is invariant), only the confidence. T is fitted by minimising the negative log-likelihood
of the gold class on real_dev. The **test slice is never used**: ``logits`` refuses a set called ``real_test`` or
a ``real_test`` annotation file, and ``report`` reads only the cached sets.

The dev ECE after fitting is in-sample (T was fitted on those clips), so the report also gives a leave-one-clip-out
dev ECE: every dev clip scored with the T fitted on the other 83. The synthetic sets are out-of-domain checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from camlog.synth.render import CLASSES

SEED_RUNS = ("camera_both", "camera_both_s1", "camera_both_s2", "camera_both_s3", "camera_both_s4")
SEED_OF = dict(zip(SEED_RUNS, range(5), strict=True))  # --seed of each run (scripts/legacy/)
FIT_SET = "real_dev"
FORBIDDEN = "real_test"
N_BINS = 10
T_RANGE = (0.05, 20.0)
B = 2000
BOOT_SEED = 20261201
GOLD_LABEL = {"log": "Log", "not_log": "not-Log"}


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    """Row-wise softmax of z / t."""
    s = z / t
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    """Mean negative log-likelihood of the gold classes y under softmax(z / t)."""
    s = z / t
    m = s.max(axis=1)
    lse = m + np.log(np.exp(s - m[:, None]).sum(axis=1))
    return float(np.mean(lse - s[np.arange(len(y)), y]))


def fit_temperature(z: np.ndarray, y: np.ndarray, lo: float = T_RANGE[0], hi: float = T_RANGE[1],
                    iters: int = 100) -> float:
    """The T in [lo, hi] that minimises ``nll``, by golden-section search on log T.

    The NLL is convex in 1/T (a log-sum-exp of a linear function minus a linear term), hence unimodal in log T,
    so the search finds the minimum; a bound is returned when the minimum lies outside the range.
    """
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(z, y, np.exp(c)), nll(z, y, np.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(z, y, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(z, y, np.exp(d))
    return float(np.exp((a + b) / 2))


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    """Equal-width confidence bins on [0, 1]: clip count, mean confidence and accuracy of each non-empty bin."""
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = []
    for k in range(n_bins):
        m = idx == k
        if m.any():
            out.append({"lo": k / n_bins, "hi": (k + 1) / n_bins, "n": int(m.sum()),
                        "conf": float(conf[m].mean()), "acc": float(correct[m].mean())})
    return out


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error: bin-weighted mean of |accuracy - confidence| over equal-width bins."""
    return float(sum(b["n"] * abs(b["acc"] - b["conf"]) for b in reliability(conf, correct, n_bins)) / len(conf))


def ece_ci(conf: np.ndarray, correct: np.ndarray, b: int = B, seed: int = BOOT_SEED) -> list[float]:
    """[ECE, 2.5 %, 97.5 %] with a clip bootstrap (the bins are recomputed on every resample)."""
    rng = np.random.default_rng(seed)
    boots = [ece(conf[i], correct[i]) for i in (rng.integers(0, len(conf), len(conf)) for _ in range(b))]
    return [ece(conf, correct), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def loo_probs(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out calibrated probabilities: clip i scored with the T fitted on all other clips; and those Ts."""
    ts = np.array([fit_temperature(np.delete(z, i, 0), np.delete(y, i)) for i in range(len(y))])
    return np.stack([softmax(z[i:i + 1], ts[i])[0] for i in range(len(y))]), ts


# ------------------------------------------------------------------ logits (needs torch, checkpoints and data)
def cache_dir(runs: Path) -> Path:
    """Where ``logits`` stores the clip log-probabilities (a new directory under runs/analysis/)."""
    return runs / "analysis" / "calibration"


def check_not_test(name: str, annotations: str) -> None:
    """Refuse the held-out test slice: calibration is fitted and checked on dev and synthetic sets only."""
    if FORBIDDEN in name or FORBIDDEN in Path(annotations).name:
        raise SystemExit(f"{name}={annotations}: the test slice is never used for calibration")


def compute_logits(runs: Path, sets: list[str], data_root: str, device: str, seed_runs=SEED_RUNS) -> None:
    """Write ``<cache>/<run>/<set>.npz`` (item ids, gold, clip log-probabilities) for every run and set.

    Each file also records how many clips get a different top answer than the run's recorded
    ``preds_<set>.jsonl`` (0 when the evaluation reproduces; bf16 autocast on CUDA as in ``camlog.train``).
    """
    from camlog.model import load_checkpoint
    from camlog.train import clip_log_probs

    specs = [s.split("=", 1) for s in sets]
    for name, ann in specs:
        check_not_test(name, ann)
    for run in seed_runs:
        net, classes = load_checkpoint(runs / "model" / run / "ckpt.pt", device)
        if list(classes) != CLASSES:
            raise SystemExit(f"{run}: its classes differ from camlog.synth.render.CLASSES")
        net.eval()
        out = cache_dir(runs) / run
        out.mkdir(parents=True, exist_ok=True)
        for name, ann in specs:
            res = clip_log_probs(net, ann, data_root, device)
            ids = [it["item_id"] for it, _ in res]
            z = np.stack([v for _, v in res]).astype(np.float64)
            rec = runs / "model" / run / f"preds_{name}.jsonl"
            mismatch = -1
            if rec.is_file():
                pred = {r["item_id"]: r["pred"] for r in map(json.loads, rec.read_text().splitlines())}
                mismatch = sum(pred.get(i) != CLASSES[k] for i, k in zip(ids, z.argmax(1), strict=True))
            gold = np.array([it["gold"]["primary"] for it, _ in res])
            np.savez(out / f"{name}.npz", item_id=np.array(ids), gold=gold, z=z, mismatch_vs_recorded=mismatch)
            print(f"{run} {name}: {len(ids)} clips, {mismatch} answers differ from {rec.name}", flush=True)


# ------------------------------------------------------------------ report (numpy only, from the cache)
def load_cached(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(z, gold index, mismatches vs recorded, clips without a class) of a cached set.

    Clips whose gold has no class (D-Log M in reencode) have no likelihood under the model and are dropped.
    """
    d = np.load(path)
    keep = np.array([g in CLASSES for g in d["gold"]])
    y = np.array([CLASSES.index(g) for g in d["gold"][keep]], dtype=int)
    return d["z"][keep], y, int(d["mismatch_vs_recorded"]), int((~keep).sum())


def set_stats(p: np.ndarray, y: np.ndarray) -> dict:
    """ECE with its CI, NLL, mean confidence, accuracy and reliability bins of probabilities p."""
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    is_neg = y == CLASSES.index("not_log")
    by_gold = {g: {"n": int(m.sum()), "acc": float(correct[m].mean()), "mean_conf": float(conf[m].mean())}
               for g, m in (("log", ~is_neg), ("not_log", is_neg)) if m.any()}
    return {"ece": ece_ci(conf, correct), "nll": float(np.mean(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)))),
            "mean_conf": float(conf.mean()), "acc": float(correct.mean()), "by_gold": by_gold,
            "bins": reliability(conf, correct)}


def analyse(cache: Path, seed_runs=SEED_RUNS) -> dict:
    """Per seed: T fitted on real_dev, then every cached set before / after (and leave-one-out on dev)."""
    res: dict = {"fit_set": FIT_SET, "n_bins": N_BINS, "bootstrap": B, "t_range": list(T_RANGE), "runs": {}}
    for run in seed_runs:
        files = {p.stem: p for p in sorted((cache / run).glob("*.npz"))}
        if FIT_SET not in files:
            raise SystemExit(f"{cache / run}: no {FIT_SET}.npz (run `python -m camlog.calibration logits` first)")
        if any(FORBIDDEN in name for name in files):
            raise SystemExit(f"{cache / run}: a cached test-slice set; calibration never reads it")
        z_dev, y_dev, _, _ = load_cached(files[FIT_SET])
        t = fit_temperature(z_dev, y_dev)
        r: dict = {"seed": SEED_OF.get(run), "T": t, "sets": {}}
        for name in [FIT_SET, *sorted(n for n in files if n != FIT_SET)]:
            z, y, mismatch, dropped = load_cached(files[name])
            s = {"n": len(y), "dropped_no_class": dropped, "mismatch_vs_recorded": mismatch,
                 "before": set_stats(softmax(z), y), "after": set_stats(softmax(z, t), y)}
            if name == FIT_SET:
                p_loo, ts = loo_probs(z, y)
                s["after_loo"] = set_stats(p_loo, y)
                s["loo_T_range"] = [float(ts.min()), float(ts.max())]
            r["sets"][name] = s
        res["runs"][run] = r
    sets = list(next(iter(res["runs"].values()))["sets"])
    res["summary"] = {name: _summary(res, name) for name in sets}
    res["summary_T"] = _spread([r["T"] for r in res["runs"].values()])
    return res


def _spread(v: list[float]) -> dict:
    a = np.asarray(v, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def _summary(res: dict, name: str) -> dict:
    """Mean / sd / min / max over seeds of the ECE before and after (and leave-one-out where present)."""
    rs = [r["sets"][name] for r in res["runs"].values()]
    out = {k: _spread([s[k]["ece"][0] for s in rs]) for k in ("before", "after", "after_loo") if k in rs[0]}
    out["n"] = rs[0]["n"]
    out["by_gold"] = {g: {"n": rs[0]["before"]["by_gold"][g]["n"],
                          "acc": float(np.mean([s["before"]["by_gold"][g]["acc"] for s in rs])),
                          **{f"mean_conf_{k}": float(np.mean([s[k]["by_gold"][g]["mean_conf"] for s in rs]))
                             for k in ("before", "after")}}
                      for g in rs[0]["before"]["by_gold"]}
    return out


def render(res: dict) -> str:
    """docs/tables/calibration.md."""
    runs = res["runs"]
    sets = list(res["summary"])
    lines = ["# Temperature scaling of the specialist (fitted on real_dev only)", "",
             "Generated by `python -m camlog.calibration report` from the clip log-probabilities cached under "
             "`runs/analysis/calibration/` (recomputed from the checkpoints by `python -m camlog.calibration logits`). "
             "The test slice is never used. ECE: "
             f"{res['n_bins']} equal-width bins on the top-1 confidence, all clips whose gold is one of the 15 classes "
             f"(not-Log included), 95 % clip-bootstrap CI ({res['bootstrap']} resamples). `dev (LOO)`: every dev clip "
             "scored with the T fitted on the other dev clips, the honest dev number; `dev` after is in-sample.", "",
             "## Mean over the seeds", "",
             "| set | clips | ECE before (mean ± sd) | ECE after (mean ± sd) |", "|---|---|---|---|"]
    for name in sets:
        s = res["summary"][name]
        lines.append(f"| {name} | {s['n']} | {_ms(s['before'])} | {_ms(s['after'])} |")
        if "after_loo" in s:
            lines.append(f"| {name} (LOO) | {s['n']} | {_ms(s['before'])} | {_ms(s['after_loo'])} |")
    lines += ["", "Accuracy and mean top-1 confidence by gold type (mean over the seeds). The temperature is shared "
              "by all classes, so it cannot correct the two groups separately:", "",
              "| set | gold | clips | accuracy | mean confidence before | after |", "|---|---|---|---|---|---|"]
    for name in sets:
        for g, v in res["summary"][name]["by_gold"].items():
            lines.append(f"| {name} | {GOLD_LABEL[g]} | {v['n']} | {v['acc']:.3f} | {v['mean_conf_before']:.3f} | "
                         f"{v['mean_conf_after']:.3f} |")
    tt = res["summary_T"]
    lines += ["", f"Fitted temperature: mean {tt['mean']:.2f} (sd {tt['sd']:.2f}, "
              f"range {tt['min']:.2f}-{tt['max']:.2f}) "
              "over the seeds; T > 1 means the raw softmax was over-confident.", "",
              "## Per seed", "", "| seed | T | set | accuracy | mean confidence before → after | ECE before | "
              "ECE after | NLL before → after |", "|---|---|---|---|---|---|---|---|"]
    for r in runs.values():
        for name, s in r["sets"].items():
            b, a = s["before"], s["after"]
            lines.append(f"| {r['seed']} | {r['T']:.2f} | {name} | {b['acc']:.3f} | {b['mean_conf']:.3f} → "
                         f"{a['mean_conf']:.3f} | {_ci(b['ece'])} | {_ci(a['ece'])} | "
                         f"{b['nll']:.2f} → {a['nll']:.2f} |")
            if "after_loo" in s:
                lo = s["after_loo"]
                t_lo, t_hi = s["loo_T_range"]
                lines.append(f"| {r['seed']} | LOO {t_lo:.2f}-{t_hi:.2f} | {name} (LOO) | "
                             f"{lo['acc']:.3f} | {b['mean_conf']:.3f} → {lo['mean_conf']:.3f} | {_ci(b['ece'])} | "
                             f"{_ci(lo['ece'])} | {b['nll']:.2f} → {lo['nll']:.2f} |")
    mism = {(run, n): s["mismatch_vs_recorded"] for run, r in runs.items() for n, s in r["sets"].items()}
    bad = {k: v for k, v in mism.items() if v != 0}
    if bad:
        lines += ["", "Reproduction check: recomputed top answers differ from the recorded `preds_<set>.jsonl` on "
                  + ", ".join(f"{r} {n}: {v}" for (r, n), v in bad.items()) + " clips (-1: no recorded file)."]
    else:
        lines += ["", "Reproduction check: the recomputed top answers equal the recorded `preds_<set>.jsonl` on "
                  "every clip of every set."]
    dropped = {n: s["dropped_no_class"] for n, s in next(iter(runs.values()))["sets"].items() if s["dropped_no_class"]}
    if dropped:
        lines += ["", "Clips without a class (D-Log M has no published formula) are left out: "
                  + ", ".join(f"{n}: {v}" for n, v in dropped.items()) + "."]
    return "\n".join(lines) + "\n"


def _ms(s: dict) -> str:
    return f"{s['mean']:.3f} ± {s['sd']:.3f}"


def _ci(v: list[float]) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def figure(res: dict, out: Path, stem: str = "calibration") -> None:
    """Reliability diagrams, one panel per set: bins pooled over the seeds (each seed with its own T)."""
    import matplotlib.pyplot as plt

    from camlog.figures import BLUE, GRID, INK, INK2, SURFACE, _save, _style

    orange = "#f47230"
    sets = list(res["summary"])
    fig, axes = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 3.6), facecolor=SURFACE, squeeze=False)
    for ax, name in zip(axes[0], sets, strict=True):
        _style(ax)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        key_after = "after_loo" if name == FIT_SET else "after"
        for key, color, label in (("before", BLUE, "raw softmax"), (key_after, orange, "temperature-scaled")):
            conf, acc, n = _pooled_bins(res, name, key)
            m = n > 0
            ax.plot(conf[m], acc[m], "-", color=color, linewidth=2, zorder=2)
            ax.scatter(conf[m], acc[m], s=12 + 60 * n[m] / n.max(), color=color, edgecolor=SURFACE, linewidth=1.5,
                       zorder=3, label=label, clip_on=False)
        s = res["summary"][name]
        after = s.get("after_loo", s["after"])
        ax.set_title(f"{name}{' (leave-one-out)' if name == FIT_SET else ''}\nECE {s['before']['mean']:.3f} → "
                     f"{after['mean']:.3f}", color=INK, fontsize=9.5, loc="left")
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.02, 1.04)
        ax.set_aspect("equal")
        ax.set_xlabel("confidence (top-1 probability)", color=INK2, fontsize=8.5)
    axes[0][0].set_ylabel("accuracy", color=INK2, fontsize=8.5)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle(f"Reliability, {len(res['runs'])} seeds pooled (marker area = clips); T fitted on real_dev only",
                 color=INK, fontsize=10.5, x=0.01, ha="left", y=1.04)
    _save(fig, out, stem)


def _pooled_bins(res: dict, name: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per bin over all seeds: clip-weighted mean confidence, accuracy, and clip count."""
    n_bins = res["n_bins"]
    n, cs, hs = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for r in res["runs"].values():
        for b in r["sets"][name][key]["bins"]:
            k = min(int(round(b["lo"] * n_bins)), n_bins - 1)
            n[k] += b["n"]
            cs[k] += b["n"] * b["conf"]
            hs[k] += b["n"] * b["acc"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return cs / n, hs / n, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("logits", help="cache the clip log-probabilities of every seed (needs torch and the data)")
    lg.add_argument("--runs", type=Path, default=Path("runs"))
    lg.add_argument("--sets", nargs="+", required=True, help="name=annotations.jsonl (never the test slice)")
    lg.add_argument("--data-root", default="data/CameraLogBench")
    lg.add_argument("--device", default="cuda")
    rp = sub.add_parser("report", help="fit T on real_dev; write the table, statistics and figure")
    rp.add_argument("--runs", type=Path, default=Path("runs"))
    rp.add_argument("--table", type=Path, default=Path("docs/tables/calibration.md"))
    rp.add_argument("--stats", type=Path, default=Path("docs/stats/calibration.json"))
    rp.add_argument("--figures", type=Path, default=Path("docs/figures"))
    a = ap.parse_args(argv)
    if a.cmd == "logits":
        compute_logits(a.runs, a.sets, a.data_root, a.device)
        return 0
    res = analyse(cache_dir(a.runs))
    for p in (a.table, a.stats):
        p.parent.mkdir(parents=True, exist_ok=True)
    a.stats.write_text(json.dumps(res, indent=1) + "\n")
    a.table.write_text(render(res))
    figure(res, a.figures)
    print(f"wrote {a.table}, {a.stats}, {a.figures}/calibration.{{png,svg}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
