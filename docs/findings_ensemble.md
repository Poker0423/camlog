# Findings: a preregistered 5-seed ensemble of the specialist

**Result: no demonstrated improvement. The preregistered criterion is not met, so the 3-seed mean stays the
headline and `camlog predict` is unchanged.**

Plan: [preregistration_ensemble.md](preregistration_ensemble.md), committed in `dafc83c` before the test
evaluation. Tables: [tables/ensemble_dev.md](tables/ensemble_dev.md) and
[tables/ensemble_test.md](tables/ensemble_test.md). Numbers: `stats/ensemble_dev.json` and
`stats/ensemble_test.json`. Code: [`camlog/ensemble.py`](../camlog/ensemble.py).

## What was run

- **Ensemble.** The unweighted mean of the five v1 seeds' clip probabilities (`camera_both`, `_s1` ... `_s4`),
  answered by its argmax. It never abstains. This is what `camlog predict --ckpt` computes when given five
  checkpoints.
- **Dev first.** `python -m camlog.ensemble dev` compared the ensemble with the seed band on real_dev (65 Log and
  19 not-Log clips). It reported accuracy, top-2, not-Log recall, and ECE before and after the existing
  dev-fitted temperatures.
- **One test evaluation.** `python -m camlog.ensemble test` re-analysed the five recorded
  `preds_real_test.jsonl` files once. No model was re-run and no test frame was read. The command refused to start
  without the committed preregistration. It logged the commit, the command and the SHA-256 of each input
  (`runs/analysis/ensemble/test.log`; in the repository copy of the statistics, the `--runs` directory is written as
  `runs`).
- **Scoring.** `camlog.analysis` on the 265 Log and 58 not-Log test clips, exactly as for the headline numbers.
  CIs come from 10 000 clip-bootstrap resamples. Paired differences use the same Log clips.
- **Rounding check.** The recorded probabilities have 4 decimals. On dev, averaging them gave the same answer as
  the full-precision ensemble on every clip. On test, 0<!-- num:ens_test_near_ties --> clips have a top-1 / top-2
  margin small enough for rounding to flip the answer.

## Results on the test slice

| system | Log accuracy [95 % CI] | top-2 | not-Log recall | raw-softmax ECE |
|---|---|---|---|---|
| seed mean, seeds 0-2 (headline) | 0.170 [0.133, 0.211]<!-- num:ens_test_acc_seeds3 --> | | 0.971<!-- num:ens_test_notlog_seeds3 --> | |
| seed mean, seeds 0-4 | 0.170 [0.134, 0.210]<!-- num:ens_test_acc_seeds5 --> | | | |
| ensemble of seeds 0-2 | 0.162 [0.121, 0.208]<!-- num:ens_test_acc_ens3 --> | 0.298<!-- num:ens_test_top2_ens3 --> | | 0.328<!-- num:ens_test_ece_ens3 --> |
| **ensemble of seeds 0-4** | **0.185 [0.140, 0.234]<!-- num:ens_test_acc_ens5 -->** | 0.268<!-- num:ens_test_top2_ens5 --> | 0.983<!-- num:ens_test_notlog_ens5 --> | 0.301 [0.254, 0.351]<!-- num:ens_test_ece_ens5 --> |
| five single seeds (min-max) | 0.143<!-- num:ens_test_acc_band_min --> to 0.196<!-- num:ens_test_acc_band_max --> | 0.253<!-- num:ens_test_top2_band_min --> to 0.283<!-- num:ens_test_top2_band_max --> | | 0.354<!-- num:ens_test_ece_band_min --> to 0.401<!-- num:ens_test_ece_band_max --> |

The full table, with every seed and every CI, is [tables/ensemble_test.md](tables/ensemble_test.md).

### Preregistered criterion

| condition | result | met |
|---|---|---|
| (a) ensemble minus the 3-seed mean > 0, 95 % CI above 0 | +0.015 [-0.010, +0.042]<!-- num:ens_test_pair_primary -->, p = 0.216<!-- num:ens_test_pair_primary_p --> (sign-flip p = 0.290<!-- num:ens_test_signflip_p -->); 24<!-- num:ens_test_pair_primary_better --> clips better, 23<!-- num:ens_test_pair_primary_worse --> worse | **no** |
| (b) ensemble minus the 5-seed mean > 0 | +0.015 [-0.006, +0.038]<!-- num:ens_test_pair_seeds5 --> (Holm p = 0.356<!-- num:ens_test_pair_seeds5_p_holm -->) | yes |
| (c) not-Log recall at most 0.05 below the 3-seed mean | 0.983<!-- num:ens_test_notlog_ens5 --> against 0.971<!-- num:ens_test_notlog_seeds3 --> | yes |

The rule needs all three, so the ensemble does not become the default. As preregistered, a positive difference
whose CI includes 0 is reported as "no demonstrated improvement".

The consistency check passed. The 3-seed ensemble recomputed here gives 0.162<!-- num:ens_test_acc_ens3 -->, the
same as in [findings_selective.md](findings_selective.md) (0.162<!-- num:sel_acc_ensemble -->).

## Findings

1. **Averaging five seeds does not measurably beat a single seed.** The 5-seed ensemble scores
   0.185<!-- num:ens_test_acc_ens5 --> against a seed mean of 0.170<!-- num:ens_test_acc_seeds3 -->. That is
   inside the five-seed band (0.143<!-- num:ens_test_acc_band_min --> to 0.196<!-- num:ens_test_acc_band_max -->)
   and below the best single seed. The clips it gains roughly match the clips it loses
   (24<!-- num:ens_test_pair_primary_better --> against 23<!-- num:ens_test_pair_primary_worse -->). The 95 % CI
   of the difference is more than three times as wide as the difference itself. Macro recall tells the same
   story: 0.184<!-- num:ens_test_macro_ens5 -->, against a best single seed of
   0.194<!-- num:ens_test_macro_band_max -->.
2. **Three seeds or five changes the answer on only a few clips, and in the expected direction.** The 5-seed
   ensemble beats the published 3-seed ensemble by +0.023 [0.000, +0.045]<!-- num:ens_test_pair_ens3 --> (bootstrap
   p = 0.069<!-- num:ens_test_pair_ens3_p -->, Holm p = 0.208<!-- num:ens_test_pair_ens3_p_holm -->). It gains on
   8<!-- num:ens_test_pair_ens3_better --> clips and loses on 2<!-- num:ens_test_pair_ens3_worse -->. Dev
   shows the same direction (+0.031 [+0.000, +0.077]<!-- num:ens_dev_pair_ens3 -->). Neither CI excludes 0, and
   this was a secondary comparison. Top-2 moves the other way: 0.268<!-- num:ens_test_top2_ens5 --> against
   0.298<!-- num:ens_test_top2_ens3 -->.
3. **Averaging makes the raw softmax less over-confident, but temperature scaling matters more.** The ensemble's
   raw-softmax ECE (0.301<!-- num:ens_test_ece_ens5 -->) is below every single seed's on test
   (0.354<!-- num:ens_test_ece_band_min --> to 0.401<!-- num:ens_test_ece_band_max -->). The same holds on dev
   (0.280<!-- num:ens_dev_ece_raw_ens5 --> against 0.324<!-- num:ens_dev_ece_raw_band_min --> to
   0.358<!-- num:ens_dev_ece_raw_band_max -->). Once each seed's existing dev temperature is applied, the advantage
   disappears. On dev (leave-one-out), the ensemble's ECE is 0.131<!-- num:ens_dev_ece_loo_ens5 -->, inside the
   single seeds' range of 0.083<!-- num:ens_dev_ece_loo_band_min --> to 0.152<!-- num:ens_dev_ece_loo_band_max -->.
   One scalar per seed brings the mean dev ECE from 0.341<!-- num:cal_dev_ece_before --> to
   0.113<!-- num:cal_dev_ece_loo --> (leave-one-out, [tables/calibration.md](tables/calibration.md)), a much larger
   change than averaging seeds.
4. **The not-Log side is unchanged.** Not-Log recall is 0.983<!-- num:ens_test_notlog_ens5 -->. The share of Log
   clips answered "not Log" is 0.109<!-- num:ens_test_false_notlog_ens5 -->, against
   0.116<!-- num:ens_test_false_notlog_seeds3 --> for the seed mean.

Our reading: the specialist's errors are mostly shared by all seeds, not seed noise. All five were trained on the
same synthetic renders and fail the same way on real footage. Averaging removes the noise between seeds but not
the shared synthetic-to-real gap. This interpretation was not tested here.

## What changes

- Nothing in the headline numbers, the README, the model card, the report or the site: the criterion failed.
- `camlog predict` gets no `--ensemble` flag. Several `--ckpt` paths still form a seed ensemble, as before.
- [TODO.md](TODO.md): the open "seed ensemble" item is resolved by this result.

## Limitations

- **Not a blind test.** All five seeds' individual test accuracies and the 3-seed ensemble's were known before
  the preregistration. The preregistration lists them. What it fixes is the definition and the decision rule, not
  ignorance of the parts.
- **Small slice, small effects.** 265 Log clips cannot resolve a difference of this size: the primary CI runs
  from -0.010 to +0.042.
- **Test ECE without temperature.** The dev temperatures cannot be applied to the recorded 4-decimal
  probabilities without distorting the small ones, so calibrated ECE is a dev-only number.
- **One ensemble form.** Only the plain probability average was tested. Logit averaging, weighting and seed
  selection were not tried, by design: each would need its own dev round and preregistration.
