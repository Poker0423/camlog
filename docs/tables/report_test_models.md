Claude Opus 5.5 vs GPT-6.2 Sol on the held-out test slice (265 Log clips), both at medium effort. Sol ran one option order (order 0), so the comparison is paired on that order, the identical prompt for both models; the Opus column with 2 orders is the headline number of Table 1. p (Holm) is adjusted over the 15 tests of `docs/stats/test_r0.md`; *same answer* is the share of Log questions where both models chose the same option. Source: `docs/stats/test_r0.json` and `docs/stats/test.json`.

| arm | Opus Log acc (2 orders) | Opus Log acc (order 0) | Sol Log acc (order 0) | Sol − Opus (order 0) | p (Holm) | same answer |
|---|---|---|---|---|---|---|
| frames only | 0.104 [0.072, 0.138] | 0.098 [0.064, 0.136] | 0.238 [0.189, 0.291] | +0.140 [+0.087, +0.196] | 0.0015 | 0.208 |
| + measurement tools | 0.166 [0.128, 0.206] | 0.162 [0.121, 0.208] | 0.151 [0.109, 0.196] | -0.011 [-0.064, +0.042] | 1.0000 | 0.211 |
| + tools + specialist | 0.230 [0.185, 0.279] | 0.211 [0.166, 0.264] | 0.223 [0.174, 0.275] | +0.011 [-0.026, +0.049] | 1.0000 | 0.743 |

Answers on Log clips when the true curve is offered (order 0): share answered `sony_slog3` (its gold share is 0.091) and share answered `undetermined`, with 95 % clip-bootstrap CIs.

| system | answers `sony_slog3` | answers `undetermined` |
|---|---|---|
| Claude Opus 5.5, frames only | 0.389 [0.328, 0.449] | 0.000 [0.000, 0.000] |
| Claude Opus 5.5, + measurement tools | 0.543 [0.483, 0.604] | 0.000 [0.000, 0.000] |
| Claude Opus 5.5, + tools + specialist | 0.075 [0.045, 0.109] | 0.000 [0.000, 0.000] |
| GPT-6.2 Sol, frames only | 0.272 [0.219, 0.325] | 0.260 [0.208, 0.313] |
| GPT-6.2 Sol, + measurement tools | 0.136 [0.098, 0.177] | 0.449 [0.389, 0.509] |
| GPT-6.2 Sol, + tools + specialist | 0.038 [0.015, 0.060] | 0.000 [0.000, 0.000] |
