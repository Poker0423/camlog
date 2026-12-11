# Seed ensemble of the specialist on real_test (the single preregistered evaluation)

Generated once by `python -m camlog.ensemble test` on 2026-12-11 03:00 UTC from the recorded `preds_real_test.jsonl` of the five seeds (no model was re-run), after the preregistration [`preregistration_ensemble.md`](../preregistration_ensemble.md) was committed in `dafc83c3f5`. 265 Log and 58 not-Log clips; 95 % clip-bootstrap CIs (10000 resamples).

## Accuracy

| system | Log acc | top-2 | macro recall | not-Log recall | raw ECE (all clips) |
|---|---|---|---|---|---|
| seed 0 (`camera_both`) | 0.158 | 0.253 | 0.161 | 0.948 | 0.394 |
| seed 1 (`camera_both_s1`) | 0.166 | 0.275 | 0.164 | 0.983 | 0.372 |
| seed 2 (`camera_both_s2`) | 0.185 | 0.283 | 0.183 | 0.983 | 0.372 |
| seed 3 (`camera_both_s3`) | 0.143 | 0.257 | 0.170 | 0.966 | 0.401 |
| seed 4 (`camera_both_s4`) | 0.196 | 0.283 | 0.194 | 0.983 | 0.354 |
| **seed mean, seeds 0-2 (headline)** | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.169 | 0.971 [0.925, 1.000] | - |
| **seed mean, seeds 0-4** | 0.170 [0.134, 0.210] | 0.270 [0.226, 0.317] | 0.174 | 0.972 [0.928, 0.997] | - |
| **ensemble of seeds 0-2** | 0.162 [0.121, 0.208] | 0.298 [0.245, 0.355] | 0.159 | 0.983 [0.948, 1.000] | 0.328 [0.281, 0.377] |
| **ensemble of seeds 0-4** | 0.185 [0.140, 0.234] | 0.268 [0.219, 0.325] | 0.184 | 0.983 [0.948, 1.000] | 0.301 [0.254, 0.351] |
| seed band (min-max, 5 seeds) | 0.143-0.196 | 0.253-0.283 | 0.161-0.194 | 0.948-0.983 | 0.354-0.401 |

Paired differences on the same Log clips (`camlog.analysis.paired`); the first row is the preregistered primary comparison:

| comparison (Log accuracy) | difference [95 % CI] | p (bootstrap) | p (Holm, 3 pairs) | clips better / worse |
|---|---|---|---|---|
| ensemble of seeds 0-4 - seed mean, seeds 0-2 (headline) | +0.015 [-0.010, +0.042] | 0.216 | 0.356 | 24 / 23 |
| ensemble of seeds 0-4 - seed mean, seeds 0-4 | +0.015 [-0.006, +0.038] | 0.178 | 0.356 | 32 / 30 |
| ensemble of seeds 0-4 - ensemble of seeds 0-2 | +0.023 [+0.000, +0.045] | 0.069 | 0.208 | 8 / 2 |

Sign-flip permutation p of the primary comparison: 0.290 (10000 permutations).

## Preregistered criterion

- (a) ensemble of seeds 0-4 minus the seed-0-2 mean > 0 with a 95 % CI above 0: **no**
- (b) ensemble minus the seed-0-4 mean > 0: **yes**
- (c) not-Log recall at most 0.05 below the seed-0-2 mean: **yes**

Criterion met: **no**. The seed-0-2 mean stays the headline and `camlog predict` is unchanged.

Rounding: 0 test clips have a 5-seed top-1 / top-2 margin below 0.0001 (an answer that 4-decimal rounding could flip).
