# Preregistration: 5-seed probability-average ensemble of the specialist (test-slice evaluation)

Written on 2026-12-11, after the dev comparison and before any 5-seed ensemble number exists on the test slice.
This file is committed together with the code that computes the result (`camlog/ensemble.py`, its tests and the dev
tables), before `python -m camlog.ensemble test` runs. That command refuses to start unless this
file is committed with no local changes, and it records the commit in its log.

## What is already known about the test slice

This evaluation is not blind to its parts, so here is everything already recorded:

- Each of the five seeds was evaluated on `real_test` once (`runs/model/camera_both{,_s1,_s2,_s3,_s4}/preds_real_test.jsonl`).
  Their Log accuracies range from 0.143<!-- num:spread_test_acc_min --> to 0.196<!-- num:spread_test_acc_max -->
  ([tables/seed_spread.md](tables/seed_spread.md)).
- The headline is the mean over seeds 0-2: Log accuracy 0.170<!-- num:acc_specialist -->, not-Log recall
  0.97<!-- num:notlog_recall_specialist --> ([findings_test.md](findings_test.md)).
- The **3-seed** probability-average ensemble (seeds 0-2) has been published:
  0.162 [0.121, 0.208]<!-- num:sel_acc_ensemble --> at full coverage ([findings_selective.md](findings_selective.md)).
  That is below the 3-seed mean.
- No 5-seed ensemble number exists. `grep` finds none in `docs/` or `runs/analysis/`, and no earlier analysis
  combined seeds 3 and 4 with the others.

The test outcome can therefore be partly predicted from these numbers. The protocol below fixes the definition,
the one evaluation and the decision rule, so that seeing the result changes nothing.

## Dev evidence (real_dev only)

From `python -m camlog.ensemble dev` ([tables/ensemble_dev.md](tables/ensemble_dev.md),
`stats/ensemble_dev.json`). Dev has 65 Log and 19 not-Log clips:

| | 5-seed ensemble | five-seed band (min-max) |
|---|---|---|
| Log accuracy | 0.200<!-- num:ens_dev_acc_ens5 --> | 0.185<!-- num:ens_dev_acc_band_min --> to 0.200<!-- num:ens_dev_acc_band_max --> |
| top-2 | 0.262<!-- num:ens_dev_top2_ens5 --> | 0.262<!-- num:ens_dev_top2_band_min --> to 0.308<!-- num:ens_dev_top2_band_max --> |
| not-Log recall | 0.947<!-- num:ens_dev_notlog_ens5 --> | 0.947<!-- num:ens_dev_notlog_band_min --> to 1.000<!-- num:ens_dev_notlog_band_max --> |
| ECE, raw softmax | 0.280<!-- num:ens_dev_ece_raw_ens5 --> | 0.324<!-- num:ens_dev_ece_raw_band_min --> to 0.358<!-- num:ens_dev_ece_raw_band_max --> |
| ECE, existing dev temperatures (leave-one-out) | 0.131<!-- num:ens_dev_ece_loo_ens5 --> | 0.083<!-- num:ens_dev_ece_loo_band_min --> to 0.152<!-- num:ens_dev_ece_loo_band_max --> |

The paired Log-accuracy difference against the 3-seed mean is +0.005 [-0.036, +0.046]<!-- num:ens_dev_pair_primary -->.
On dev, then, the ensemble is no more accurate than a single seed. Its raw softmax is less over-confident than any
single seed's. Once each seed's temperature is applied, that advantage disappears. On dev, averaging the
recorded 4-decimal probabilities gives the same answer as the full-precision ensemble on every clip
(0<!-- num:ens_dev_rounding_mismatch --> mismatches).

## Definition of the ensemble (fixed)

- **Members:** the five frozen v1 checkpoints `camera_both`, `camera_both_s1`, `camera_both_s2`,
  `camera_both_s3` and `camera_both_s4` (seeds 0-4). No member is selected or weighted.
- **Clip probability:** for each member, the recorded `probs` of `preds_real_test.jsonl`. Each is the softmax
  of the mean per-frame log-probability, without temperature. The ensemble probability is the unweighted mean of
  the five vectors over the 15 classes. This is what `camlog predict --ckpt <5 checkpoints>` computes.
- **Answer:** the argmax of the mean probability. A tie goes to the first class in `camlog.classes.CLASSES`.
  The ensemble never abstains: the reject threshold belongs to the 3-seed ensemble and is not part of this
  evaluation.
- **No model run.** The test frames are not read again. The evaluation re-analyses the five recorded prediction
  files and records their SHA-256 hashes. Because the probabilities were rounded to 4 decimals, the report
  counts the clips whose top-1 / top-2 margin is below 1e-4, where rounding could flip the answer.

## The one evaluation

```
python -m camlog.ensemble test --runs runs --prereg docs/preregistration_ensemble.md
```

It runs once. It writes `runs/analysis/ensemble/test.{json,md,log}`, `docs/stats/ensemble_test.json` and
`docs/tables/ensemble_test.md`, and refuses to start if `runs/analysis/ensemble/test.json` exists. It may be
repeated only after a crash that wrote nothing. After the result is seen, nothing in the definition, the code
paths that compute it, or this file is changed.

## Primary comparison

- **Metric:** Log accuracy on the 265 `real_test` Log clips, scored by `camlog.analysis` exactly as in
  `docs/stats/test.json`. The seed means are per-clip mean correctness over the seeds.
- **Primary:** the paired difference *5-seed ensemble minus the 3-seed mean (seeds 0-2, the headline)*, from
  `camlog.analysis.paired` (10 000 clip-bootstrap resamples, seed 20261201). The report gives the difference,
  its 95 % CI, the two-sided p, the clips better / worse, and a sign-flip permutation p as a second opinion.
- **Also reported, with Holm adjustment over the three pairs:** the ensemble minus the 5-seed mean, and the
  5-seed ensemble minus the 3-seed ensemble.
- **Consistency check:** the 3-seed ensemble recomputed by this command must reproduce the published
  0.162<!-- num:sel_acc_ensemble -->. Any difference is reported and explained.

## Criterion for making the ensemble the default

The 5-seed ensemble becomes the default specialist only if all three conditions hold:

- **(a)** the primary difference is positive and its 95 % CI excludes 0;
- **(b)** the difference against the 5-seed mean is positive (point estimate). The ensemble must also beat the
  seeds it is made of, not only the headline subset;
- **(c)** its not-Log recall on the 58 not-Log clips is at most 0.05 below the 3-seed mean's.

"Default" means: the headline specialist numbers in the README, model card, report and site become the 5-seed
ensemble's, and `camlog predict --ensemble CKPT...` is added (with tests) as the documented way to run it.

If the criterion fails, the 3-seed mean stays the headline and `camlog predict` is not changed. A positive
difference whose CI includes 0 is reported as "no demonstrated improvement". A better raw ECE is reported as
a calibration observation, not as a reason to switch.

Given the dev result and the published 3-seed ensemble, the expected outcome is that (a) fails.

## Secondary, descriptive only (no claims)

These are reported for the five seeds, both seed means and both ensembles: top-2, macro recall, not-Log recall
with CIs, and raw-softmax ECE (10 bins, all clips with a class). The test ECE is computed without temperature:
the dev temperatures cannot be applied to probabilities rounded to 4 decimals without distorting the small ones.
Each ensemble metric is placed against the five-seed band.

## Reporting

`docs/findings_ensemble.md` reports all of the above, whatever the outcome. Every number in it is taken from
`docs/stats/ensemble_test.json` and `docs/stats/ensemble_dev.json` (checked by `tests/test_docs_numbers.py`).
