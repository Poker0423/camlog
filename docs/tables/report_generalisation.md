Log accuracy on the benchmark's two other real subsets, with the test slice (Table 1) for reference. `real_chart`: 30 Log clips of colour charts shot in camera; `reencode`: 72 Log and 12 not-Log frames re-encoded from 6 source scenes. Opus ran at medium effort with 2 option orders on a single frame per item (these subsets ship one); the specialist and the formula baseline saw the same frame. 95 % clip-bootstrap CIs. The high-effort row (expert arm only) ran after the medium-effort arms; its two tests per subset (vs medium effort, vs the specialist) are Holm-adjusted as a family of their own, so the planned tests keep their p-values. Its test-slice value is from `docs/stats/effort_test.json`. Source: `docs/stats/generalisation.json`.

| system | test slice (265) | `real_chart` (30) | `reencode` (72) |
|---|---|---|---|
| Formula baseline (training-free) | 0.087 [0.053, 0.121] | 0.067 [0.000, 0.167] | 0.139 [0.069, 0.222] |
| Specialist, mean of 3 seeds | 0.170 [0.133, 0.211] | 0.567 [0.389, 0.733] | 0.218 [0.139, 0.301] |
| Claude Opus 5.5, frames only | 0.104 [0.072, 0.138] | 0.167 [0.083, 0.250] | 0.083 [0.028, 0.153] |
| Claude Opus 5.5, + measurement tools | 0.166 [0.128, 0.206] | 0.700 [0.550, 0.850] | 0.104 [0.042, 0.181] |
| Claude Opus 5.5, + tools + specialist | 0.230 [0.185, 0.279] | 0.700 [0.550, 0.850] | 0.201 [0.125, 0.292] |
| Claude Opus 5.5, + tools + specialist, high effort | 0.234 [0.187, 0.283] | 0.700 [0.550, 0.850] | 0.188 [0.104, 0.278] |
| Always the most frequent gold curve | 0.162 (`dji_dlog`) | 0.500 (`arri_logc4`) | 0.083 (12 curves tied) |

| subset | a - b (paired) | difference [95 % CI] | p (Holm, per subset) | clips a better / b better |
|---|---|---|---|---|
| real_chart | `opus:expert - specialist:seeds` | +0.133 [+0.050, +0.233] | 0.0024 | 7 / 0 |
| real_chart | `opus:expert - opus:full` | +0.000 [-0.083, +0.083] | 1.0000 | 3 / 3 |
| real_chart | `opus:full - opus:view` | +0.533 [+0.350, +0.700] | 0.0006 | 21 / 2 |
| reencode | `opus:expert - specialist:seeds` | -0.016 [-0.090, +0.058] | 1.0000 | 9 / 12 |
| reencode | `opus:expert - opus:full` | +0.097 [+0.007, +0.194] | 0.2280 | 12 / 5 |
| reencode | `opus:full - opus:view` | +0.021 [-0.028, +0.069] | 1.0000 | 3 / 1 |
| real_chart | `opus@high:expert - opus:expert` | +0.000 [-0.050, +0.050] | 1.0000 (own family) | 1 / 1 |
| real_chart | `opus@high:expert - specialist:seeds` | +0.133 [+0.039, +0.244] | 0.0044 (own family) | 6 / 0 |
| reencode | `opus@high:expert - opus:expert` | -0.014 [-0.049, +0.021] | 0.8024 (own family) | 2 / 4 |
| reencode | `opus@high:expert - specialist:seeds` | -0.030 [-0.100, +0.039] | 0.8024 (own family) | 7 / 11 |
