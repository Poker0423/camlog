Paired differences in Log accuracy on the same clips; p is the two-sided paired bootstrap p (floored at 1/B), p (Holm) is Holm-Bonferroni adjusted over all 9 tests of the table. Source: `docs/stats/test.json`.

| a - b | difference [95 % CI] | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| `opus:full - opus:view` | +0.062 [+0.025, +0.102] | 0.0016 | 0.0096 | 40 / 19 |
| `opus:expert - opus:full` | +0.064 [+0.008, +0.121] | 0.0270 | 0.0810 | 50 / 33 |
| `opus:expert - opus:view` | +0.126 [+0.070, +0.181] | 0.0001 | 0.0009 | 58 / 24 |
| `opus:expert - specialist:seeds` | +0.060 [+0.025, +0.097] | 0.0004 | 0.0028 | 44 / 29 |
| `opus:expert - specialist:camera_both` | +0.072 [+0.038, +0.108] | 0.0002 | 0.0016 | 33 / 5 |
| `specialist:seeds - formula:formula` | +0.083 [+0.031, +0.135] | 0.0016 | 0.0096 | 60 / 21 |
| `opus:view - formula:formula` | +0.017 [-0.030, +0.066] | 0.5248 | 1.0000 | 35 / 23 |
| `specialist:seeds - opus:view` | +0.066 [+0.013, +0.119] | 0.0198 | 0.0792 | 68 / 34 |
| `specialist:seeds - opus:full` | +0.004 [-0.056, +0.062] | 0.9054 | 1.0000 | 63 / 56 |
