# Reasoning effort on the test slice: Claude Opus 5.5

265 Log and 58 not-Log clips; efforts medium, high, 2 option orders each; one score per clip, 95 % CIs from 10000 clip-bootstrap resamples.

## Accuracy

| effort | arm | Log acc | top-2 | macro recall | not-Log recall | answers sony_slog3 | probe: abstains | same answer across orders |
|---|---|---|---|---|---|---|---|---|
| medium | frames only | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.071 | 0.698 [0.586, 0.810] | 0.451 [0.398, 0.502] | 0.000 | 0.71 |
| high | frames only | 0.092 [0.062, 0.126] | 0.283 [0.232, 0.334] | 0.065 | 0.655 [0.534, 0.767] | 0.460 [0.411, 0.511] | 0.000 | 0.66 |
| medium | + measurement tools | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.152 | 0.534 [0.414, 0.647] | 0.513 [0.460, 0.566] | 0.000 | 0.65 |
| high | + measurement tools | 0.183 [0.142, 0.226] | 0.338 [0.287, 0.391] | 0.165 | 0.586 [0.474, 0.698] | 0.547 [0.494, 0.598] | 0.000 | 0.71 |
| medium | + tools + specialist | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.197 | 0.922 [0.845, 0.983] | 0.058 [0.036, 0.083] | 0.000 | 0.84 |
| high | + tools + specialist | 0.234 [0.187, 0.283] | 0.402 [0.347, 0.458] | 0.212 | 0.897 [0.819, 0.957] | 0.075 [0.049, 0.104] | 0.000 | 0.81 |

## Paired against medium effort (same clips and option orders)

p = paired bootstrap p; Holm over the 3 tests of this table. Questions = Log (clip, option order) pairs both runs answered; 'same answer' compares those questions one to one.

| a - b | diff [95 % CI] | p | p (Holm) | clips a better / b better | Log questions | same answer | only a right / only b right |
|---|---|---|---|---|---|---|---|
| high:view - medium:view | -0.011 [-0.038, +0.013] | 0.4216 | 0.8432 | 13 / 17 | 530 | 0.666 | 17 / 23 |
| high:full - medium:full | +0.017 [-0.009, +0.045] | 0.2534 | 0.7602 | 25 / 20 | 530 | 0.642 | 32 / 23 |
| high:expert - medium:expert | +0.004 [-0.021, +0.028] | 0.8154 | 0.8432 | 16 / 15 | 530 | 0.781 | 24 / 22 |

## Cost and latency per call (curve + curve_absent)

Median [quartiles]; latency over single-attempt calls of at most 1500 s (wall-clock: CLI start-up, model and tool time). Cost is the Claude Code CLI's list-price equivalent (subscription runs).

| effort | arm | calls | latency s | tool calls | output tokens | mean cost USD | total cost USD |
|---|---|---|---|---|---|---|---|
| medium | frames only | 1176 | 15.4 [14.5, 16.4] | 3 [3, 3] | 974 [910, 1034] | 0.069 | 81 |
| high | frames only | 1176 | 16.9 [15.7, 18.3] | 3 [3, 3] | 1124 [1029, 1222] | 0.072 | 84 |
| medium | + measurement tools | 1176 | 23.8 [20.3, 28.7] | 6 [5, 8] | 1550 [1295, 1892] | 0.121 | 142 |
| high | + measurement tools | 1176 | 32.4 [27.3, 42.3] | 9 [8, 11] | 2400 [1933, 3331] | 0.182 | 214 |
| medium | + tools + specialist | 1176 | 23.7 [20.7, 28.3] | 6 [5, 7] | 1336 [1118, 1663] | 0.100 | 118 |
| high | + tools + specialist | 1176 | 33.0 [26.7, 42.2] | 10 [9, 12] | 2404 [1810, 3307] | 0.177 | 209 |

Paired ratios of totals, each effort over medium (over the calls both runs made; 95 % CI resamples clips):

| a / b | cost | output tokens | tool calls | latency (clean calls) |
|---|---|---|---|---|
| high:view / medium:view | 1.04 [1.04, 1.05] | 1.17 [1.16, 1.18] | 1.00 [1.00, 1.00] | 1.09 [1.06, 1.10] |
| high:full / medium:full | 1.50 [1.48, 1.52] | 1.65 [1.61, 1.69] | 1.48 [1.46, 1.51] | 1.42 [1.38, 1.45] |
| high:expert / medium:expert | 1.77 [1.74, 1.81] | 1.92 [1.87, 1.97] | 1.72 [1.69, 1.76] | 1.44 [1.40, 1.48] |
