Paired differences in Log accuracy on the same clips; p is the two-sided paired bootstrap p (floored at 1/B), p (Holm) is Holm-Bonferroni adjusted over all 15 tests of the table. Source: `docs/stats/dev.json`.

| a - b | difference [95 % CI] | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| `opus:full - opus:view` | +0.077 [+0.008, +0.154] | 0.0332 | 0.3888 | 9 / 3 |
| `opus:expert - opus:full` | +0.046 [-0.062, +0.154] | 0.4314 | 1.0000 | 12 / 8 |
| `opus:expert - opus:view` | +0.123 [+0.015, +0.238] | 0.0324 | 0.3888 | 15 / 6 |
| `opus:expert - specialist:seeds` | +0.028 [-0.041, +0.100] | 0.4020 | 1.0000 | 9 / 6 |
| `opus:expert - specialist:camera_both` | +0.023 [-0.038, +0.085] | 0.5478 | 1.0000 | 5 / 3 |
| `specialist:seeds - formula:formula` | +0.133 [+0.041, +0.231] | 0.0058 | 0.0812 | 15 / 2 |
| `opus:view - formula:formula` | +0.038 [-0.054, +0.131] | 0.4690 | 1.0000 | 9 / 4 |
| `specialist:seeds - opus:view` | +0.095 [-0.018, +0.205] | 0.0996 | 0.7856 | 15 / 8 |
| `specialist:seeds - opus:full` | +0.018 [-0.100, +0.133] | 0.7822 | 1.0000 | 13 / 12 |
| `sol:full - sol:view` | -0.077 [-0.154, -0.015] | 0.0100 | 0.1300 | 0 / 5 |
| `sol:expert - sol:full` | +0.185 [+0.092, +0.277] | 0.0001 | 0.0015 | 12 / 0 |
| `sol:expert - sol:view` | +0.108 [+0.000, +0.215] | 0.0832 | 0.7488 | 11 / 4 |
| `sol:view - opus:view` | +0.085 [-0.008, +0.185] | 0.0982 | 0.7856 | 10 / 5 |
| `sol:full - opus:full` | -0.069 [-0.177, +0.031] | 0.1942 | 1.0000 | 6 / 11 |
| `sol:expert - opus:expert` | +0.069 [+0.000, +0.146] | 0.0694 | 0.6940 | 8 / 2 |
