Specialist design ablations, seed 0 each, chosen and evaluated on real_dev (65 Log clips; Wilson 95 % CI) and the benchmark's synthetic scenes (`synth_scene`, 550 Log clips), never on the test slice. Synthetic validation is on held-out panoramas rendered with each arm. The last row is the range over the five seeds of the frozen config. Source: `docs/stats/report_ablations.json` (from `runs/model/*/metrics.json`) and `docs/stats/seed_spread.json`.

| run | render arm | branches | steps | synth val (formula / exposure / camera) | real_dev Log acc | real_dev macro | real_dev not-Log recall | synth_scene Log acc |
|---|---|---|---|---|---|---|---|---|
| `camera_both` | camera | both | 20000 | 0.37 / 0.37 / 0.44 | 0.200 [0.121, 0.313] | 0.223 | 0.947 | 0.255 |
| `exposure_both` | exposure | both | 20000 | 0.38 / 0.39 / 0.35 | 0.185 [0.109, 0.296] | 0.193 | 0.947 | 0.238 |
| `formula_both` | formula | both | 20000 | 0.82 / 0.18 / 0.17 | 0.077 [0.033, 0.168] | 0.053 | 1.000 | 0.604 |
| `camera_image` | camera | image | 20000 | 0.34 / 0.35 / 0.51 | 0.154 [0.086, 0.261] | 0.143 | 1.000 | 0.180 |
| `camera_hist` | camera | hist | 20000 | 0.37 / 0.31 / 0.34 | 0.123 [0.064, 0.225] | 0.107 | 0.947 | 0.335 |
| `camera_both_long` | camera | both | 40000 | 0.33 / 0.33 / 0.45 | 0.169 [0.097, 0.278] | 0.165 | 1.000 | 0.165 |
| 5 seeds of `camera_both` | camera | both | 20000 | 0.36 / 0.36 / 0.46 | 0.185 - 0.200 | - | - | 0.238 - 0.276 |
