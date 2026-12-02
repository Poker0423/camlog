Frozen specialist under one delivery degradation at a time, on real_dev (mildest and strongest level of each knob; all levels in `docs/tables/robustness.md`). Mean ± sd over the five seed checkpoints. Source: `docs/stats/robustness.json`.

| degradation | level | Log acc | answers changed | Log called not-Log | not-Log recall |
|---|---|---|---|---|---|
| clean | - | 0.194 ± 0.008 | - | 0.185 | 0.958 |
| jpeg | q90 | 0.157 ± 0.030 | 0.236 | 0.237 | 0.968 |
| jpeg | q30 | 0.102 ± 0.044 | 0.433 | 0.354 | 0.968 |
| h264 | CRF 23 | 0.160 ± 0.030 | 0.295 | 0.295 | 0.968 |
| h264 | CRF 44 | 0.022 ± 0.008 | 0.540 | 0.532 | 0.979 |
| downscale | 1/2 | 0.185 ± 0.011 | 0.021 | 0.182 | 0.958 |
| downscale | 1/8 | 0.172 ± 0.020 | 0.126 | 0.157 | 0.958 |
| noise | sd 1 | 0.185 ± 0.015 | 0.050 | 0.169 | 0.958 |
| noise | sd 8 | 0.117 ± 0.056 | 0.386 | 0.105 | 0.937 |
| exposure | -1 EV | 0.175 ± 0.023 | 0.198 | 0.185 | 1.000 |
| exposure | +1 EV | 0.206 ± 0.018 | 0.200 | 0.160 | 0.937 |
| contrast | 0.25 | 0.105 ± 0.030 | 0.350 | 0.348 | 0.968 |
| contrast | 1 | 0.037 ± 0.014 | 0.593 | 0.815 | 1.000 |
