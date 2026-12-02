"""Selective prediction for the specialist: can it know when it does not know?

Reads the recorded class probabilities of the specialist seeds (``preds_real_{dev,test}.jsonl``, field ``probs``;
no model is re-run) and measures

1. confidence scores per clip: max softmax of the seed-mean probabilities, top1 - top2 margin, and ensemble
   disagreement across seeds (vote entropy, mutual information), all oriented so that higher = more confident;
2. risk-coverage curves and AURC on the test Log clips, with clip-bootstrap CIs;
3. a reject option on a ``curve_absent``-style probe (gold class removed from the probabilities, renormalised),
   with the threshold calibrated on the dev split only, for a target coverage on normal dev questions;
4. split conformal prediction sets (LAC and APS) calibrated on the dev Log clips.

Calibration never reads the test split: every threshold / quantile is a function of dev predictions only, and the
test split is used for evaluation. The bootstrap resamples dev and test clips jointly and re-calibrates on every
dev resample, so the CIs include calibration noise from the small dev split.

    python -m camlog.selective \\
        --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \\
        --agent runs/test/test__opus_med.jsonl \\
        --out runs/analysis/selective_test --figures docs/figures --stats-dir docs/stats

Writes <out>.json (all numbers), <out>.md (report tables), risk_coverage.{png,svg} in --figures, and copies
both stats files to --stats-dir.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from camlog.analysis import boot_ci, load_agent, load_specialist, paired, pct, sort_key

EPS = 1e-12
SCORES = ("msp", "margin", "neg_vote_entropy", "neg_mutual_info")
SCORE_LABEL = {"msp": "max softmax", "margin": "top1 - top2 margin", "neg_vote_entropy": "- vote entropy",
               "neg_mutual_info": "- mutual information"}
PROBE_VARIANTS = ("renorm", "raw")
TARGETS = (0.8, 0.9)
MIN_PLOT_COVERAGE = 0.05
ALPHAS = (0.1, 0.2)


# ---------------------------------------------------------------- data
@dataclass
class Preds:
    """Per-seed probabilities of one split, aligned by clip.

    probs: (S seeds, n clips, K classes); accept: (n, K) bool mask of accepted classes; gold: (n,) class index.
    """

    clips: list[str]
    classes: list[str]
    probs: np.ndarray
    accept: np.ndarray
    gold: np.ndarray

    @property
    def is_log(self) -> np.ndarray:
        return np.array([self.classes[g] != "not_log" for g in self.gold])

    def subset(self, mask: np.ndarray) -> Preds:
        keep = np.flatnonzero(mask)
        return Preds([self.clips[i] for i in keep], self.classes, self.probs[:, keep], self.accept[keep],
                     self.gold[keep])


def load_preds(run_dirs: list[Path], split: str) -> Preds:
    """Load ``preds_real_<split>.jsonl`` of every seed directory (via camlog.analysis) into aligned arrays."""
    runs = load_specialist(run_dirs, split)
    seeds = [runs[f"specialist:{d.name}"] for d in run_dirs]
    clips = [c["clip"] for c in seeds[0]]
    classes = list(seeds[0][0]["probs"])
    for calls in seeds[1:]:
        if [c["clip"] for c in calls] != clips:
            raise ValueError(f"seed prediction files of split {split!r} are not aligned by clip")
    probs = np.array([[[c["probs"][k] for k in classes] for c in calls] for calls in seeds], float)
    probs /= probs.sum(-1, keepdims=True)                # stored rounded to 4 decimals
    accept = np.array([[k in c["accept"] for k in classes] for c in seeds[0]])
    gold = np.array([classes.index(c["gold"]) for c in seeds[0]])
    return Preds(clips, classes, probs, accept, gold)


# ---------------------------------------------------------------- confidence scores
def _entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, None))).sum(axis)


def confidence_scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-clip confidence (higher = more confident) from per-seed probabilities (S, n, K).

    msp and margin use the seed-mean distribution; vote entropy is the entropy of the seeds' argmax votes and
    mutual information is H(mean) - mean_s H(p_s) (the ensemble-disagreement part of the predictive entropy).
    Disagreement scores are negated so that every score ranks clips the same way.
    """
    mean = probs.mean(0)
    top = np.sort(mean, -1)
    S, n, K = probs.shape
    votes = np.zeros((n, K))
    np.add.at(votes, (np.arange(n)[None, :].repeat(S, 0), probs.argmax(-1)), 1.0)
    return dict(msp=top[:, -1], margin=top[:, -1] - top[:, -2],
                neg_vote_entropy=-_entropy(votes / S),
                neg_mutual_info=-(_entropy(mean) - _entropy(probs).mean(0)))


def predict(probs: np.ndarray) -> np.ndarray:
    """Ensemble prediction: argmax of the seed-mean probabilities."""
    return probs.mean(0).argmax(-1)


def remove_class(probs: np.ndarray, idx: np.ndarray, renorm: bool = True) -> np.ndarray:
    """Zero class idx[i] for clip i in every seed (the curve_absent probe); optionally renormalise each seed.

    A seed that put all its (4-decimal rounded) mass on the removed class has nothing left to renormalise; it stays
    all-zero rather than becoming NaN, so its max softmax is 0 and every threshold rule abstains on it.
    """
    out = probs.copy()
    out[:, np.arange(probs.shape[1]), idx] = 0.0
    if not renorm:
        return out
    total = out.sum(-1, keepdims=True)
    return np.divide(out, total, out=np.zeros_like(out), where=total > 0)


def probe_scores(probs: np.ndarray, gold: np.ndarray, variant: str) -> dict[str, np.ndarray]:
    """Confidence scores on the probe.

    Both variants only need the offered option list, which on the probe lacks the gold class. ``renorm``: each seed is
    renormalised over the offered options (a forced choice over the shorter list). ``raw``: the full-model
    probabilities of the offered options are kept, so max softmax can only drop; the disagreement scores are
    scale-free and identical to ``renorm``, so only msp and margin are returned for ``raw``.
    """
    if variant == "renorm":
        return confidence_scores(remove_class(probs, gold, renorm=True))
    if variant == "raw":
        top = np.sort(remove_class(probs, gold, renorm=False).mean(0), -1)
        return dict(msp=top[:, -1], margin=top[:, -1] - top[:, -2])
    raise ValueError(variant)


# ---------------------------------------------------------------- risk-coverage
def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and selective accuracy of the k most confident clips, for k = 1..n.

    Ties in confidence are broken in expectation (a tied group contributes its mean error rate pro rata), so a
    constant scorer gives a flat curve at the overall accuracy instead of an artefact of the sort order.
    """
    conf, err = np.asarray(conf, float), 1.0 - np.asarray(correct, float)
    n = len(conf)
    order = np.argsort(-conf, kind="stable")
    c, e = conf[order], err[order]
    gid = np.cumsum(np.r_[True, c[1:] != c[:-1]]) - 1
    g_err, g_size = np.bincount(gid, weights=e), np.bincount(gid)
    start = np.r_[0, np.cumsum(g_size)[:-1]]
    err_before = np.r_[0.0, np.cumsum(g_err)[:-1]]
    k = np.arange(1, n + 1)
    exp_err = err_before[gid] + (k - start[gid]) * g_err[gid] / g_size[gid]
    return k / n, 1.0 - exp_err / k


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve: mean selective risk over k = 1..n (lower is better)."""
    return float(np.mean(1.0 - risk_coverage(conf, correct)[1]))


def oracle_aurc(correct: np.ndarray) -> float:
    """AURC of a perfect scorer that ranks every correct clip above every wrong one."""
    correct = np.asarray(correct, float)
    return aurc(correct, correct)


# ---------------------------------------------------------------- reject option
def calibrate_threshold(conf: np.ndarray, coverage: float) -> float:
    """Largest threshold t such that answering iff conf >= t covers at least `coverage` of the clips."""
    s = np.sort(np.asarray(conf, float))[::-1]
    k = max(1, math.ceil(coverage * len(s) - 1e-9))
    return float(s[k - 1])


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random pos > score of a random neg), ties counted 1/2 (Mann-Whitney U / n_pos n_neg)."""
    x = np.r_[pos, neg]
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]                     # average ranks, 1-based
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ---------------------------------------------------------------- conformal
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest calibration score (inf if that exceeds n)."""
    s = np.sort(np.asarray(scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-9)
    return float(s[k - 1]) if k <= len(s) else math.inf


def nonconformity(p: np.ndarray, method: str) -> np.ndarray:
    """Nonconformity of every class for every clip, p (n, K) -> (n, K).

    LAC (least ambiguous set-valued classifier): 1 - p_k. APS (adaptive prediction sets, non-randomised): total
    probability of the classes at least as likely as k, i.e. the mass the set must contain to reach k.
    """
    if method == "lac":
        return 1.0 - p
    if method == "aps":
        order = np.argsort(-p, -1, kind="stable")
        cum = np.cumsum(np.take_along_axis(p, order, -1), -1)
        out = np.empty_like(p)
        np.put_along_axis(out, order, cum, -1)
        return out
    raise ValueError(method)


def conformal_sets(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, alpha: float,
                   method: str) -> tuple[np.ndarray, float]:
    """Prediction sets (n_test, K) bool with marginal coverage >= 1 - alpha under exchangeability, and q-hat."""
    q = conformal_quantile(nonconformity(p_cal, method)[np.arange(len(y_cal)), y_cal], alpha)
    return nonconformity(p_test, method) <= q + 1e-12, q


def beta_coverage_interval(n: int, alpha: float, level: float = 0.95, seed: int = 0) -> list[float]:
    """Spread of the test coverage over calibration draws: Beta(k, n + 1 - k) with k = ceil((n+1)(1-alpha))."""
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    if k > n:
        return [1.0, 1.0]
    d = np.random.default_rng(seed).beta(k, n + 1 - k, 200_000)   # Monte Carlo quantiles (no scipy)
    return [float(np.percentile(d, 50 * (1 - level))), float(np.percentile(d, 50 * (1 + level)))]


# ---------------------------------------------------------------- analysis
def _ci(point: float, boots: list[float]) -> list[float]:
    b = np.asarray(boots, float)
    b = b[~np.isnan(b)]
    return [float(point), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def _nanmean(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else math.nan


def _reject_metrics(t: float, dev_conf: np.ndarray, conf: np.ndarray, correct: np.ndarray, is_log: np.ndarray,
                    probes: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Metrics of 'answer iff conf >= t' on normal test questions and on each probe variant (Log clips)."""
    ans = conf >= t
    ans_log, cor_log = ans[is_log], correct[is_log]
    m = dict(dev_coverage=float((dev_conf >= t).mean()), test_coverage_all=float(ans.mean()),
             test_coverage_log=float(ans_log.mean()), test_coverage_notlog=_nanmean(ans[~is_log]),
             test_sel_acc_log=_nanmean(cor_log[ans_log]), test_answered_correct_log=float((ans_log & cor_log).mean()))
    for v, (pconf, pnotlog) in probes.items():
        abst = pconf < t
        m[f"{v}_abstain"] = float(abst.mean())
        m[f"{v}_chose_notlog"] = float((~abst & pnotlog).mean())
        m[f"{v}_abstain_given_correct"] = _nanmean(abst[ans_log & cor_log])
        m[f"{v}_dual"] = float((abst & ans_log & cor_log).mean())
        m[f"{v}_abstain_minus_normal"] = float(abst.mean() - (~ans_log).mean())
    return m


def analyse(dev: Preds, test: Preds, B: int = 2000, seed: int = 20261201) -> dict:
    """All selective-prediction numbers. Thresholds and conformal quantiles use `dev` only."""
    rng = np.random.default_rng(seed)
    t_log = test.is_log
    lt, nt = test.subset(t_log), test.subset(~t_log)
    dev_log = dev.subset(dev.is_log)
    conf_dev, conf_test = confidence_scores(dev.probs), confidence_scores(test.probs)
    correct_test = test.accept[np.arange(len(test.clips)), predict(test.probs)]
    correct_lt = correct_test[t_log]
    seed_correct_lt = np.take_along_axis(lt.accept[None], lt.probs.argmax(-1)[..., None], -1)[..., 0].mean(0)
    gold_prob_lt = lt.probs.mean(0)[np.arange(len(lt.clips)), lt.gold]   # mass the probe removes
    probe = {v: probe_scores(lt.probs, lt.gold, v) for v in PROBE_VARIANTS}
    notlog_idx = test.classes.index("not_log") if "not_log" in test.classes else -1

    def probe_pred_notlog(v: str) -> np.ndarray:
        return remove_class(lt.probs, lt.gold, renorm=(v == "renorm")).mean(0).argmax(-1) == notlog_idx

    probe_notlog = {v: probe_pred_notlog(v) for v in PROBE_VARIANTS}

    n_dev, n_lt, n_nt, n_dl = len(dev.clips), len(lt.clips), len(nt.clips), len(dev_log.clips)
    idx_dev = rng.integers(0, n_dev, (B, n_dev))
    idx_lt = rng.integers(0, n_lt, (B, n_lt))
    idx_nt = rng.integers(0, max(n_nt, 1), (B, n_nt))
    idx_dl = rng.integers(0, n_dl, (B, n_dl))

    res: dict = dict(n_dev=n_dev, n_dev_log=n_dl, n_test_log=n_lt, n_test_notlog=n_nt, B=B, seed=seed,
                     classes=test.classes,
                     full_coverage=dict(acc_ensemble=boot_ci(correct_lt.astype(float), idx_lt),
                                        acc_seed_mean=boot_ci(seed_correct_lt, idx_lt),
                                        gold_prob_mean=boot_ci(gold_prob_lt, idx_lt),
                                        gold_prob_median=float(np.median(gold_prob_lt)),
                                        gold_prob_below_0_05=float((gold_prob_lt < 0.05).mean())),
                     risk_coverage={}, selective={}, probe_detection_auroc={}, conformal={})

    # 2. risk-coverage on test Log clips (no calibration involved)
    acc_lt = float(correct_lt.mean())
    for s in SCORES:
        c = conf_test[s][t_log]
        cov, sel = risk_coverage(c, correct_lt)
        a, rand, orc = aurc(c, correct_lt), 1.0 - acc_lt, oracle_aurc(correct_lt)
        boots = np.array([(aurc(c[i], correct_lt[i]), 1.0 - correct_lt[i].mean(), oracle_aurc(correct_lt[i]))
                          for i in idx_lt])
        at = {}
        for q in (0.2, 0.5, 0.8):
            k = max(1, math.ceil(q * n_lt)) - 1
            bs = [risk_coverage(c[i], correct_lt[i])[1][k] for i in idx_lt]
            at[str(q)] = _ci(sel[k], bs)
        res["risk_coverage"][s] = dict(
            aurc=_ci(a, boots[:, 0]), aurc_random=_ci(rand, boots[:, 1]), aurc_oracle=_ci(orc, boots[:, 2]),
            aurc_minus_random=_ci(a - rand, boots[:, 0] - boots[:, 1]), sel_acc_at_coverage=at,
            curve=dict(coverage=cov.round(5).tolist(), accuracy=sel.round(5).tolist()))
        if s == "msp":
            band = np.array([risk_coverage(c[i], correct_lt[i])[1] for i in idx_lt])
            res["risk_coverage"][s]["curve"]["lo"] = np.percentile(band, 2.5, 0).round(5).tolist()
            res["risk_coverage"][s]["curve"]["hi"] = np.percentile(band, 97.5, 0).round(5).tolist()

    # 3. dev-calibrated reject option, evaluated on normal test questions and on the probe
    for s in SCORES:
        variants = [v for v in PROBE_VARIANTS if s in probe[v]]
        res["selective"][s] = {}
        for target in TARGETS:
            def metrics(t, i_dev=None, i_lt=None, i_nt=None, s=s, variants=variants):
                dc = conf_dev[s] if i_dev is None else conf_dev[s][i_dev]
                il = np.arange(n_lt) if i_lt is None else i_lt
                inn = np.arange(n_nt) if i_nt is None else i_nt
                conf = np.r_[conf_test[s][t_log][il], conf_test[s][~t_log][inn]]
                cor = np.r_[correct_lt[il], correct_test[~t_log][inn]]
                is_log = np.r_[np.ones(len(il), bool), np.zeros(len(inn), bool)]
                pr = {v: (probe[v][s][il], probe_notlog[v][il]) for v in variants}
                return _reject_metrics(t, dc, conf, cor, is_log, pr)

            t0 = calibrate_threshold(conf_dev[s], target)
            point = metrics(t0)
            boots = []
            for b in range(B):
                tb = calibrate_threshold(conf_dev[s][idx_dev[b]], target)
                boots.append(metrics(tb, idx_dev[b], idx_lt[b], idx_nt[b]))
            out = {k: _ci(v, [m[k] for m in boots]) for k, v in point.items()}
            out["threshold"] = t0
            pair = {}
            for v in variants:                     # paired over the same Log clips, threshold fixed at t0
                normal_abst = (conf_test[s][t_log] < t0).astype(float)
                pair[v] = paired((probe[v][s] < t0).astype(float), normal_abst, B, rng)
            out["probe_vs_normal_paired"] = pair
            res["selective"][s][str(target)] = out
        res["probe_detection_auroc"][s] = {}
        for v in variants:                         # does the score rank normal questions above probe questions?
            pt = auroc(conf_test[s][t_log], probe[v][s])
            bs = [auroc(conf_test[s][t_log][i], probe[v][s][i]) for i in idx_lt]
            res["probe_detection_auroc"][s][v] = _ci(pt, bs)

    # 4. split conformal on dev Log clips -> test Log clips
    p_dl, p_lt = dev_log.probs.mean(0), lt.probs.mean(0)
    for method in ("lac", "aps"):
        res["conformal"][method] = {}
        for alpha in ALPHAS:
            sets, q = conformal_sets(p_dl, dev_log.gold, p_lt, alpha, method)

            def summ(sets, gold):
                size = sets.sum(1)
                return dict(coverage=float(sets[np.arange(len(gold)), gold].mean()), mean_size=float(size.mean()),
                            singleton=float((size == 1).mean()),
                            contains_notlog=float(sets[:, notlog_idx].mean()) if notlog_idx >= 0 else math.nan)

            point = summ(sets, lt.gold)
            boots = []
            for b in range(B):
                sb, _ = conformal_sets(p_dl[idx_dl[b]], dev_log.gold[idx_dl[b]], p_lt[idx_lt[b]], alpha, method)
                boots.append(summ(sb, lt.gold[idx_lt[b]]))
            out = {k: _ci(v, [m[k] for m in boots]) for k, v in point.items()}
            out.update(qhat=q, n_cal=n_dl, median_size=float(np.median(sets.sum(1))),
                       beta_coverage_interval=beta_coverage_interval(n_dl, alpha, seed=seed))
            res["conformal"][method][str(alpha)] = out
    return res


def llm_reference(path: Path) -> dict:
    """Abstention of each LLM arm in a recorded agent results file: on normal curve questions of Log clips and on
    the benchmark's curve_absent probe (calls, not clips; every option-order rotation counts)."""
    curve, absent = load_agent(path)
    out = {}
    for name in sorted(absent, key=sort_key):
        a = absent[name]
        normal = [c for c in curve.get(name, []) if c["gold"] != "not_log"]
        out[name] = dict(n_normal=len(normal), normal_abstain=_nanmean(np.array([c["pred"] == "undetermined"
                                                                                 for c in normal])),
                         n=len(a), abstain=float(np.mean([c["pred"] == "undetermined" for c in a])),
                         chose_notlog=float(np.mean([c["pred"] == "not_log" for c in a])))
    return out


# ---------------------------------------------------------------- report
def f3(t) -> str:
    return pct(t) if isinstance(t, (list, tuple)) else f"{t:.3f}"


def render(res: dict) -> str:
    fc = res["full_coverage"]
    L = ["# Selective prediction for the specialist (real test)", "",
         f"Specialist = seed ensemble (mean of the per-seed probabilities, 15 classes). Calibration uses real_dev "
         f"only ({res['n_dev']} clips, {res['n_dev_log']} Log); evaluation on real_test ({res['n_test_log']} Log, "
         f"{res['n_test_notlog']} not-Log clips). 95 % clip-bootstrap CIs; where a threshold or quantile is "
         "calibrated, each resample re-calibrates on resampled dev clips, so the CI includes calibration noise "
         f"({res['B']} resamples).", "",
         f"Accuracy on test Log clips at full coverage: ensemble argmax {f3(fc['acc_ensemble'])}; mean of the "
         f"seeds' own accuracy {f3(fc['acc_seed_mean'])} (the 'specialist:seeds' number of the main report). "
         f"Probability of the gold class (what the probe removes): mean {f3(fc['gold_prob_mean'])}, median "
         f"{fc['gold_prob_median']:.3f}; below 0.05 on {fc['gold_prob_below_0_05']:.0%} of Log clips.", "",
         "## Risk-coverage on test Log clips", "",
         "AURC = mean selective risk (1 - accuracy) over all coverages; lower is better. 'random' is a scorer with "
         "no information (AURC = 1 - accuracy), 'oracle' ranks every correct clip first.", "",
         "| score | AURC | AURC - random | random | oracle | acc @ 20 % | acc @ 50 % | acc @ 80 % |",
         "|---|---|---|---|---|---|---|---|"]
    for s, r in res["risk_coverage"].items():
        at = r["sel_acc_at_coverage"]
        L.append(f"| {SCORE_LABEL[s]} | {f3(r['aurc'])} | {f3(r['aurc_minus_random'])} | "
                 f"{r['aurc_random'][0]:.3f} | {r['aurc_oracle'][0]:.3f} | {f3(at['0.2'])} | {f3(at['0.5'])} | "
                 f"{f3(at['0.8'])} |")
    L += ["", "## Reject option calibrated on dev, applied to test", "",
          "Answer iff confidence >= t, t chosen on all dev clips (normal curve questions) for the target coverage. "
          "Probe = every test Log clip with its gold class removed (correct answer: undetermined). `renorm` "
          "renormalises each seed over the offered options (a forced choice over the shorter list); `raw` keeps the "
          "model's 15-class probabilities of the offered options, so it abstains when even the best offered option "
          "is unlikely. Both rules see only the offered option list, never the gold label. 'dual' = answered the "
          "normal question correctly and abstained on its probe twin (the benchmark's dual metric).", "",
          "| score | target | t | dev cov. | test cov. (all) | test cov. (Log) | sel. acc (Log) | probe | "
          "probe abstain | probe abstain - normal abstain | abstain given correct | chose not-Log | dual |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, by_t in res["selective"].items():
        for target, m in by_t.items():
            for v in PROBE_VARIANTS:
                if f"{v}_abstain" not in m:
                    continue
                pv = m["probe_vs_normal_paired"][v]
                L.append(f"| {SCORE_LABEL[s]} | {float(target):.0%} | {m['threshold']:.3f} | "
                         f"{m['dev_coverage'][0]:.3f} | {f3(m['test_coverage_all'])} | {f3(m['test_coverage_log'])} "
                         f"| {f3(m['test_sel_acc_log'])} | {v} | {f3(m[f'{v}_abstain'])} | "
                         f"{pv['diff']:+.3f} [{pv['lo']:+.3f}, {pv['hi']:+.3f}] | "
                         f"{f3(m[f'{v}_abstain_given_correct'])} | {f3(m[f'{v}_chose_notlog'])} | "
                         f"{f3(m[f'{v}_dual'])} |")
    L += ["", "The paired column fixes t at its dev value and resamples test Log clips only.", "",
          "## Can the confidence tell a probe from a normal question?", "",
          "AUROC of 'normal question more confident than probe question' over test Log clips (0.5 = no signal).", "",
          "| score | renorm | raw |", "|---|---|---|"]
    for s, d in res["probe_detection_auroc"].items():
        L.append(f"| {SCORE_LABEL[s]} | {f3(d['renorm'])} | {f3(d['raw']) if 'raw' in d else '-'} |")
    L += ["", f"## Split conformal prediction sets (calibrated on {res['n_dev_log']} dev Log clips)", "",
          "Beta interval = where the test coverage of one calibration draw falls 95 % of the time if dev and test "
          "are exchangeable (Beta(k, n+1-k), k = ceil((n+1)(1-alpha))).", "",
          "| method | alpha | q-hat | test coverage | Beta interval | mean set size | median | singleton | "
          "contains not-Log |", "|---|---|---|---|---|---|---|---|---|"]
    for method, by_a in res["conformal"].items():
        for alpha, m in by_a.items():
            bi = m["beta_coverage_interval"]
            L.append(f"| {method.upper()} | {alpha} | {m['qhat']:.3f} | {f3(m['coverage'])} | "
                     f"[{bi[0]:.3f}, {bi[1]:.3f}] | {f3(m['mean_size'])} | {m['median_size']:.0f} | "
                     f"{f3(m['singleton'])} | {f3(m['contains_notlog'])} |")
    if res.get("llm_reference"):
        L += ["", "## LLM arms on the benchmark's curve_absent probe (recorded test calls)", "",
              "| system | normal Log calls | abstain (normal) | probe calls | abstain (probe) | "
              "chose not-Log (probe) |",
              "|---|---|---|---|---|---|"]
        for name, r in res["llm_reference"].items():
            L.append(f"| {name} | {r['n_normal']} | {r['normal_abstain']:.3f} | {r['n']} | {r['abstain']:.3f} | "
                     f"{r['chose_notlog']:.3f} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figure
def figure(res: dict, out: Path) -> None:
    """risk_coverage.{png,svg}: (a) selective accuracy vs coverage, (b) probe vs normal abstention."""
    import matplotlib.pyplot as plt

    from camlog.figures import BLUE, GRID, INK, INK2, SURFACE, _save, _style

    color = dict(msp=BLUE, margin="#f47230", neg_vote_entropy="#00b894", neg_mutual_info="#f2a600")
    dash = dict(msp="-", margin=(0, (5, 2)), neg_vote_entropy=(0, (1, 1.5)), neg_mutual_info=(0, (6, 2, 1, 2)))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6), facecolor=SURFACE)
    for a in (ax, bx):
        _style(a)
        a.yaxis.grid(True, color=GRID, linewidth=0.8)
    rc = res["risk_coverage"]
    cm = rc["msp"]["curve"]
    oc = np.asarray(cm["coverage"])
    keep = oc >= MIN_PLOT_COVERAGE                       # the first handful of clips is pure noise
    ax.fill_between(oc[keep], np.asarray(cm["lo"])[keep], np.asarray(cm["hi"])[keep], color=BLUE, alpha=0.12,
                    linewidth=0, label="max softmax 95 % CI")
    acc = res["full_coverage"]["acc_ensemble"][0]
    ax.plot(oc, np.minimum(1.0, acc / oc), color=INK2, linewidth=1, linestyle=(0, (2, 2)), label="oracle")
    ax.axhline(acc, color=INK2, linewidth=1, linestyle=(0, (3, 3)), label=f"no information ({acc:.3f})")
    for s in SCORES:
        c = rc[s]["curve"]
        ax.plot(oc[keep], np.asarray(c["accuracy"])[keep], color=color[s], linestyle=dash[s], linewidth=2,
                label=f"{SCORE_LABEL[s]} (AURC {rc[s]['aurc'][0]:.3f})")
    for i, (target, m) in enumerate(res["selective"]["msp"].items()):
        x, y = m["test_coverage_log"][0], m["test_sel_acc_log"][0]
        ax.plot(x, y, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5,
                label="max softmax, dev-calibrated t" if i == 0 else None)
        ax.annotate(f"{float(target):.0%}", (x, y), xytext=(0, -16), textcoords="offset points", fontsize=8,
                    color=INK, ha="center")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Coverage (fraction of test Log clips answered)", color=INK2, fontsize=9)
    ax.set_ylabel("Accuracy of answered clips", color=INK2, fontsize=9)
    ax.set_title(f"(a) Risk-coverage, {res['n_test_log']} test Log clips", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="upper right")

    # (b) sweep the threshold: abstention on normal questions vs on the probe (renorm), same Log clips
    bx.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (3, 3)), label="no signal")
    for s in SCORES:
        bx.plot(*_sweep(res, s, "renorm"), color=color[s], linestyle=dash[s], linewidth=2,
                label=f"{SCORE_LABEL[s]} (AUROC {res['probe_detection_auroc'][s]['renorm'][0]:.2f})")
    bx.plot(*_sweep(res, "msp", "raw"), color=BLUE, linewidth=1.2, alpha=0.6,
            label=f"max softmax, raw mass (AUROC {res['probe_detection_auroc']['msp']['raw'][0]:.2f})")
    for target, m in res["selective"]["msp"].items():
        x, y = 1 - m["test_coverage_log"][0], m["renorm_abstain"][0]
        bx.plot(x, y, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        bx.annotate(f"{float(target):.0%}", (x, y), xytext=(6, -12), textcoords="offset points", fontsize=8,
                    color=INK)
        yr = m["raw_abstain"][0]
        bx.plot(x, yr, "o", color=SURFACE, markersize=8, markeredgecolor=BLUE, markeredgewidth=2, zorder=5)
        bx.annotate(f"{float(target):.0%}", (x, yr), xytext=(-6, 6), textcoords="offset points", fontsize=8,
                    color=INK, ha="right")
    ref = res.get("llm_reference", {})
    for i, r in enumerate(ref.values()):
        bx.plot(r["normal_abstain"], r["abstain"], "s", color=INK, markersize=7, zorder=6, clip_on=False,
                label=f"LLM arms, benchmark probe ({len(ref)} arms)" if i == 0 else None)
    bx.set_xlim(-0.02, 1.0)
    bx.set_ylim(-0.02, 1.0)
    bx.set_xlabel("Abstention on normal questions (test Log clips)", color=INK2, fontsize=9)
    bx.set_ylabel("Abstention on the probe (gold removed)", color=INK2, fontsize=9)
    bx.set_title("(b) Does it abstain more when the answer is missing?", color=INK, fontsize=11, loc="left")
    bx.plot([], [], "o", color=SURFACE, markeredgecolor=BLUE, markeredgewidth=2, markersize=8, linestyle="none",
            label="dev-calibrated t (filled renorm, hollow raw)")
    bx.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    _save(fig, out, "risk_coverage")


def _sweep(res: dict, score: str, variant: str) -> tuple[np.ndarray, np.ndarray]:
    sw = res["sweep"][score][variant]
    return np.asarray(sw["normal_abstain"]), np.asarray(sw["probe_abstain"])


def threshold_sweep(test: Preds) -> dict:
    """Abstention on normal vs probe questions (test Log clips) for every threshold, per score and probe variant."""
    lt = test.subset(test.is_log)
    conf = confidence_scores(lt.probs)
    out: dict = {}
    for v in PROBE_VARIANTS:
        pr = probe_scores(lt.probs, lt.gold, v)
        for s, pc in pr.items():
            ts = np.unique(np.r_[conf[s], pc, np.inf])
            out.setdefault(s, {})[v] = dict(normal_abstain=[float((conf[s] < t).mean()) for t in ts],
                                            probe_abstain=[float((pc < t).mean()) for t in ts])
    return out


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--specialist", nargs="+", type=Path, required=True, help="seed run directories")
    ap.add_argument("--cal-split", default="dev", help="split used for every calibration step")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--agent", type=Path, help="recorded agent results (runs/test/*.jsonl) to compare against")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path, help="write risk_coverage.{png,svg} here")
    ap.add_argument("--stats-dir", type=Path, help="also copy <out>.{json,md} here")
    a = ap.parse_args(argv)
    if a.cal_split == a.eval_split:
        ap.error("calibration and evaluation splits must differ")
    dev, test = load_preds(a.specialist, a.cal_split), load_preds(a.specialist, a.eval_split)
    res = analyse(dev, test, a.boot, a.seed)
    res["runs"] = [d.name for d in a.specialist]
    res["sweep"] = threshold_sweep(test)
    if a.agent:
        res["llm_reference"] = llm_reference(a.agent)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    a.out.with_suffix(".md").write_text(render(res))
    if a.figures:
        figure(res, a.figures)
    if a.stats_dir:
        a.stats_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".json", ".md"):
            shutil.copyfile(a.out.with_suffix(ext), a.stats_dir / a.out.with_suffix(ext).name)
    print(a.out.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
