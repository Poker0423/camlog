# Selective prediction for the specialist (real test)

Specialist = seed ensemble (mean of the per-seed probabilities, 15 classes). Calibration uses real_dev only (84 clips, 65 Log); evaluation on real_test (265 Log, 58 not-Log clips). 95 % clip-bootstrap CIs; where a threshold or quantile is calibrated, each resample re-calibrates on resampled dev clips, so the CI includes calibration noise (2000 resamples).

Accuracy on test Log clips at full coverage: ensemble argmax 0.162 [0.121, 0.208]; mean of the seeds' own accuracy 0.170 [0.135, 0.210] (the 'specialist:seeds' number of the main report). Probability of the gold class (what the probe removes): mean 0.155 [0.126, 0.187], median 0.030; below 0.05 on 58% of Log clips.

## Risk-coverage on test Log clips

AURC = mean selective risk (1 - accuracy) over all coverages; lower is better. 'random' is a scorer with no information (AURC = 1 - accuracy), 'oracle' ranks every correct clip first.

| score | AURC | AURC - random | random | oracle | acc @ 20 % | acc @ 50 % | acc @ 80 % |
|---|---|---|---|---|---|---|---|
| max softmax | 0.773 [0.693, 0.844] | -0.065 [-0.120, -0.015] | 0.838 | 0.544 | 0.302 [0.170, 0.434] | 0.211 [0.150, 0.286] | 0.175 [0.127, 0.226] |
| top1 - top2 margin | 0.780 [0.701, 0.850] | -0.058 [-0.113, -0.007] | 0.838 | 0.544 | 0.302 [0.170, 0.415] | 0.195 [0.135, 0.271] | 0.160 [0.118, 0.212] |
| - vote entropy | 0.803 [0.742, 0.860] | -0.034 [-0.069, -0.002] | 0.838 | 0.544 | 0.217 [0.148, 0.295] | 0.204 [0.143, 0.271] | 0.171 [0.126, 0.220] |
| - mutual information | 0.803 [0.729, 0.868] | -0.035 [-0.086, 0.014] | 0.838 | 0.544 | 0.226 [0.132, 0.340] | 0.188 [0.120, 0.248] | 0.179 [0.127, 0.227] |

## Reject option calibrated on dev, applied to test

Answer iff confidence >= t, t chosen on all dev clips (normal curve questions) for the target coverage. Probe = every test Log clip with its gold class removed (correct answer: undetermined). `renorm` renormalises each seed over the offered options (a forced choice over the shorter list); `raw` keeps the model's 15-class probabilities of the offered options, so it abstains when even the best offered option is unlikely. Both rules see only the offered option list, never the gold label. 'dual' = answered the normal question correctly and abstained on its probe twin (the benchmark's dual metric).

| score | target | t | dev cov. | test cov. (all) | test cov. (Log) | sel. acc (Log) | probe | probe abstain | probe abstain - normal abstain | abstain given correct | chose not-Log | dual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max softmax | 80% | 0.438 | 0.810 | 0.721 [0.625, 0.814] | 0.664 [0.547, 0.774] | 0.182 [0.131, 0.246] | renorm | 0.325 [0.223, 0.449] | -0.011 [-0.053, +0.030] | 0.469 [0.222, 0.658] | 0.102 [0.057, 0.143] | 0.057 [0.026, 0.087] |
| max softmax | 80% | 0.438 | 0.810 | 0.721 [0.625, 0.814] | 0.664 [0.547, 0.774] | 0.182 [0.131, 0.246] | raw | 0.453 [0.351, 0.570] | +0.117 [+0.079, +0.158] | 0.969 [0.872, 1.000] | 0.083 [0.045, 0.125] | 0.117 [0.083, 0.159] |
| max softmax | 90% | 0.373 | 0.905 | 0.830 [0.731, 0.895] | 0.792 [0.672, 0.872] | 0.176 [0.127, 0.231] | renorm | 0.208 [0.132, 0.325] | +0.000 [-0.030, +0.034] | 0.243 [0.119, 0.487] | 0.128 [0.083, 0.170] | 0.034 [0.015, 0.068] |
| max softmax | 90% | 0.373 | 0.905 | 0.830 [0.731, 0.895] | 0.792 [0.672, 0.872] | 0.176 [0.127, 0.231] | raw | 0.332 [0.245, 0.453] | +0.125 [+0.087, +0.162] | 0.892 [0.784, 1.000] | 0.117 [0.068, 0.158] | 0.125 [0.087, 0.166] |
| top1 - top2 margin | 80% | 0.162 | 0.810 | 0.718 [0.644, 0.814] | 0.657 [0.566, 0.774] | 0.178 [0.124, 0.242] | renorm | 0.321 [0.215, 0.419] | -0.023 [-0.060, +0.015] | 0.323 [0.143, 0.539] | 0.102 [0.060, 0.143] | 0.038 [0.015, 0.064] |
| top1 - top2 margin | 80% | 0.162 | 0.810 | 0.718 [0.644, 0.814] | 0.657 [0.566, 0.774] | 0.178 [0.124, 0.242] | raw | 0.374 [0.268, 0.479] | +0.030 [-0.019, +0.079] | 0.839 [0.640, 1.000] | 0.094 [0.057, 0.136] | 0.098 [0.064, 0.136] |
| top1 - top2 margin | 90% | 0.096 | 0.905 | 0.817 [0.728, 0.904] | 0.777 [0.668, 0.883] | 0.165 [0.118, 0.217] | renorm | 0.215 [0.091, 0.306] | -0.008 [-0.045, +0.026] | 0.235 [0.061, 0.407] | 0.117 [0.079, 0.166] | 0.030 [0.008, 0.053] |
| top1 - top2 margin | 90% | 0.096 | 0.905 | 0.817 [0.728, 0.904] | 0.777 [0.668, 0.883] | 0.165 [0.118, 0.217] | raw | 0.260 [0.143, 0.366] | +0.038 [-0.004, +0.079] | 0.618 [0.375, 0.862] | 0.113 [0.072, 0.151] | 0.079 [0.045, 0.117] |
| - vote entropy | 80% | -0.637 | 0.917 | 0.910 [0.876, 0.941] | 0.891 [0.849, 0.928] | 0.165 [0.122, 0.211] | renorm | 0.106 [0.068, 0.143] | -0.004 [-0.019, +0.011] | 0.051 [0.000, 0.135] | 0.151 [0.109, 0.196] | 0.008 [0.000, 0.019] |
| - vote entropy | 90% | -0.637 | 0.917 | 0.910 [0.879, 1.000] | 0.891 [0.853, 1.000] | 0.165 [0.121, 0.210] | renorm | 0.106 [0.000, 0.143] | -0.004 [-0.023, +0.011] | 0.051 [0.000, 0.121] | 0.151 [0.109, 0.200] | 0.008 [0.000, 0.019] |
| - mutual information | 80% | -0.238 | 0.810 | 0.774 [0.700, 0.889] | 0.728 [0.641, 0.872] | 0.176 [0.127, 0.231] | renorm | 0.287 [0.158, 0.377] | +0.015 [-0.019, +0.049] | 0.324 [0.156, 0.514] | 0.117 [0.079, 0.162] | 0.042 [0.019, 0.068] |
| - mutual information | 90% | -0.313 | 0.905 | 0.885 [0.796, 0.954] | 0.864 [0.755, 0.943] | 0.166 [0.124, 0.217] | renorm | 0.162 [0.060, 0.268] | +0.026 [-0.004, +0.057] | 0.237 [0.026, 0.390] | 0.128 [0.091, 0.174] | 0.034 [0.004, 0.057] |

The paired column fixes t at its dev value and resamples test Log clips only.

## Can the confidence tell a probe from a normal question?

AUROC of 'normal question more confident than probe question' over test Log clips (0.5 = no signal).

| score | renorm | raw |
|---|---|---|
| max softmax | 0.503 [0.479, 0.524] | 0.590 [0.564, 0.619] |
| top1 - top2 margin | 0.497 [0.473, 0.519] | 0.542 [0.514, 0.570] |
| - vote entropy | 0.502 [0.481, 0.523] | - |
| - mutual information | 0.509 [0.491, 0.527] | - |

## Split conformal prediction sets (calibrated on 65 dev Log clips)

Beta interval = where the test coverage of one calibration draw falls 95 % of the time if dev and test are exchangeable (Beta(k, n+1-k), k = ceil((n+1)(1-alpha))).

| method | alpha | q-hat | test coverage | Beta interval | mean set size | median | singleton | contains not-Log |
|---|---|---|---|---|---|---|---|---|
| LAC | 0.1 | 0.999 | 0.909 [0.849, 0.962] | [0.829, 0.965] | 12.717 [11.377, 14.019] | 13 | 0.000 [0.000, 0.000] | 0.996 [0.985, 1.000] |
| LAC | 0.2 | 0.998 | 0.845 [0.755, 0.913] | [0.699, 0.889] | 11.026 [9.064, 12.577] | 11 | 0.004 [0.000, 0.015] | 0.974 [0.913, 1.000] |
| APS | 0.1 | 1.000 | 0.902 [0.815, 0.955] | [0.829, 0.965] | 12.815 [10.853, 13.747] | 13 | 0.000 [0.000, 0.008] | 0.996 [0.977, 1.000] |
| APS | 0.2 | 0.997 | 0.823 [0.740, 0.891] | [0.699, 0.889] | 10.615 [8.731, 12.408] | 11 | 0.004 [0.000, 0.011] | 0.981 [0.883, 0.996] |

## LLM arms on the benchmark's curve_absent probe (recorded test calls)

| system | normal Log calls | abstain (normal) | probe calls | abstain (probe) | chose not-Log (probe) |
|---|---|---|---|---|---|
| opus:view | 530 | 0.000 | 530 | 0.000 | 0.002 |
| opus:full | 530 | 0.000 | 530 | 0.000 | 0.004 |
| opus:expert | 530 | 0.000 | 530 | 0.000 | 0.015 |
