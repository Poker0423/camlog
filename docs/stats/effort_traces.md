# Reasoning effort on the test slice: what the per-call traces add

From the Claude Code CLI's result message of each call: model (API) time excludes CLI start-up and tool execution; thinking tokens are part of the output tokens. A trace holds the last session of its question; rows marked 'no valid answer' are the last failed session of questions that never got one. CLI versions: low: 2.1.332 (1176 calls); medium: 2.1.332 (3528 calls); high: 2.1.332 (3528 calls).

| effort | arm | calls | model time s | wall time s | thinking tokens | output tokens | turns |
|---|---|---|---|---|---|---|---|
| medium | frames only | 1176 | 13.1 [12.3, 14.2] | 13.5 [12.6, 14.5] | 249 [199, 299] | 974 [911, 1034] | 4 [4, 4] |
| high | frames only | 1176 | 14.6 [13.4, 15.9] | 15.0 [13.8, 16.4] | 351 [277, 438] | 1124 [1029, 1222] | 4 [4, 4] |
| medium | + measurement tools | 1176 | 20.8 [17.3, 25.5] | 22.0 [18.5, 26.9] | 506 [341, 771] | 1550 [1295, 1892] | 7 [6, 9] |
| high | + measurement tools | 1176 | 29.2 [24.0, 38.9] | 30.5 [25.4, 40.3] | 1010 [670, 1708] | 2400 [1933, 3331] | 10 [9, 12] |
| low | + tools + specialist | 464 | 12.2 [10.9, 13.5] | 16.0 [14.6, 17.4] | 94 [43, 176] | 782 [690, 866] | 5 [4, 5] |
| low (no valid answer) | + tools + specialist | 712 | 8.5 [7.6, 9.6] | 12.2 [11.3, 13.3] | 71 [43, 100] | 612 [535, 685] | 3 [3, 3] |
| medium | + tools + specialist | 1176 | 17.9 [15.1, 22.4] | 22.0 [18.9, 26.4] | 368 [219, 593] | 1336 [1118, 1663] | 7 [6, 8] |
| high | + tools + specialist | 1176 | 27.2 [20.7, 36.1] | 31.2 [24.9, 40.4] | 1020 [569, 1688] | 2404 [1810, 3307] | 11 [10, 13] |

Paired ratios of totals, each level over medium (over the answered calls both runs made; 95 % CI resamples clips):

| a / b | model time | thinking tokens | output tokens |
|---|---|---|---|
| high:view / medium:view | 1.09 [1.06, 1.12] | 1.46 [1.43, 1.49] | 1.17 [1.16, 1.18] |
| high:full / medium:full | 1.47 [1.43, 1.51] | 2.15 [2.06, 2.24] | 1.65 [1.61, 1.69] |
| low:expert / medium:expert | 0.66 [0.62, 0.69] | 0.29 [0.26, 0.31] | 0.57 [0.55, 0.60] |
| high:expert / medium:expert | 1.56 [1.51, 1.60] | 2.87 [2.73, 3.00] | 1.92 [1.87, 1.97] |
