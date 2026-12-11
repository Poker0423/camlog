# Frame input on the test slice: Claude Opus 5.5

265 Log and 58 not-Log clips; frame input single, k3 (held fixed: effort medium), 2 option orders each; one score per clip, 95 % CIs from 10000 clip-bootstrap resamples. A question without a valid answer counts as wrong.

## Accuracy

| frames | arm | Log acc | top-2 | macro recall | not-Log recall | answers sony_slog3 | probe: abstains | same answer across orders |
|---|---|---|---|---|---|---|---|---|
| single | + tools + specialist | 0.219 [0.172, 0.266] | 0.372 [0.319, 0.426] | 0.204 | 0.914 [0.836, 0.974] | 0.087 [0.058, 0.117] | 0.000 | 0.83 |
| k3 | + tools + specialist | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.197 | 0.922 [0.845, 0.983] | 0.058 [0.036, 0.083] | 0.000 | 0.84 |

## Coverage

Questions with a valid answer (curve / curve_absent), CLI sessions used (retries and resumed passes included), and the share of questions whose first session already gave a valid answer.

| frames | arm | answered curve | answered curve_absent | answered share | curve answered: Log / not-Log clips | sessions | first session valid | failure reasons |
|---|---|---|---|---|---|---|---|---|
| single | + tools + specialist | 646 / 646 | 530 / 530 | 1.000 | 1.000 / 1.000 | 1176 | 1.000 | - |
| k3 | + tools + specialist | 646 / 646 | 530 / 530 | 1.000 | 1.000 / 1.000 | 1176 | 1.000 | - |

## Paired against k3 frame input (same clips and option orders)

p = paired bootstrap p; Holm over the 1 test of this table. Questions = Log (clip, option order) pairs both runs have; 'same answer' compares the questions both answered one to one.

| a - b | diff [95 % CI] | p | p (Holm) | clips a better / b better | Log questions | same answer | only a right / only b right |
|---|---|---|---|---|---|---|---|
| single:expert - k3:expert | -0.011 [-0.042, +0.019] | 0.5416 | 0.5416 | 18 / 22 | 530 | 0.751 | 23 / 29 |

## Cost and latency per answered call (curve + curve_absent)

Median [quartiles]; latency over single-attempt calls of at most 1500 s (wall-clock: CLI start-up, model and tool time). Cost is the Claude Code CLI's list-price equivalent (subscription runs); the total covers the answered calls only.

| frames | arm | calls | latency s | tool calls | output tokens | mean cost USD | total cost USD |
|---|---|---|---|---|---|---|---|
| single | + tools + specialist | 1176 | 19.9 [17.9, 22.9] | 4 [4, 5] | 1136 [982, 1390] | 0.080 | 94 |
| k3 | + tools + specialist | 1176 | 23.7 [20.7, 28.3] | 6 [5, 7] | 1336 [1118, 1663] | 0.100 | 118 |

Paired ratios of totals, each level over k3 (over the answered calls both runs made; 95 % CI resamples clips):

| a / b | cost | output tokens | tool calls | latency (clean calls) |
|---|---|---|---|---|
| single:expert / k3:expert | 0.80 [0.78, 0.82] | 0.86 [0.84, 0.88] | 0.77 [0.75, 0.78] | 0.83 [0.81, 0.85] |
