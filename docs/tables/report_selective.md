Specialist seed ensemble with a reject option; thresholds and conformal quantiles calibrated on real_dev (84 clips), evaluated on the test slice; 95 % clip-bootstrap CIs (2000 resamples, each re-calibrating on resampled dev clips). Source: `docs/stats/selective_test.json`.

| quantity | value |
|---|---|
| accuracy at full coverage (ensemble argmax) | 0.162 [0.121, 0.208] |
| AURC, max softmax (no-information scorer / oracle) | 0.773 [0.693, 0.844] (0.838 / 0.544) |
| selective accuracy at 20 % / 50 % coverage | 0.302 [0.170, 0.434] / 0.211 [0.150, 0.286] |
| 80% target: test coverage (dev coverage) | 0.721 [0.625, 0.814] (0.810) |
| 80% target: probe abstention, `raw` rule (minus normal questions) | 0.453 [0.351, 0.570] (+0.117 [+0.079, +0.158]) |
| 80% target: dual metric (right, and abstains on the probe twin) | 0.117 [0.083, 0.159] |
| 90% target: test coverage (dev coverage) | 0.830 [0.731, 0.895] (0.905) |
| 90% target: probe abstention, `raw` rule (minus normal questions) | 0.332 [0.245, 0.453] (+0.125 [+0.087, +0.162]) |
| 90% target: dual metric (right, and abstains on the probe twin) | 0.125 [0.087, 0.166] |
| conformal LAC, alpha = 0.1: coverage / mean set size (of 15) | 0.909 [0.849, 0.962] / 12.7 [11.4, 14.0] |
| conformal LAC, alpha = 0.2: coverage / mean set size (of 15) | 0.845 [0.755, 0.913] / 11.0 [9.1, 12.6] |
| conformal APS, alpha = 0.1: coverage / mean set size (of 15) | 0.902 [0.815, 0.955] / 12.8 [10.9, 13.7] |
| conformal APS, alpha = 0.2: coverage / mean set size (of 15) | 0.823 [0.740, 0.891] / 10.6 [8.7, 12.4] |
