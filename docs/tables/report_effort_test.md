Claude Opus 5.5 on the held-out test slice at low, medium and high reasoning effort (medium is Table 1), same prompt, tools and harness; 265 Log and 58 not-Log clips, 2 option orders each, 95 % clip-bootstrap CIs. Per call (`curve` and `curve_absent`): median tool calls, thinking tokens and wall-clock latency; mean cost is the Claude Code CLI's list-price equivalent. *answered*: share of questions with a valid answer (the protocol rejects an answer given without viewing a frame; only low:expert has such questions). A question without a valid answer counts as wrong; *on answered questions* pairs only the questions both runs answered, a subset the failing run selected. Usage columns cover answered calls. Source: `docs/stats/effort_test.json`, thinking tokens from `docs/stats/effort_traces.json` (per-call traces).

| effort | arm | Log acc | not-Log recall | probe: abstains | answered | tool calls | thinking tokens | latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|---|---|
| medium | frames only | 0.104 [0.072, 0.138] | 0.698 | 0.000 | 1.000 | 3 | 249 | 15.4 | 0.069 |
| high | frames only | 0.092 [0.062, 0.126] | 0.655 | 0.000 | 1.000 | 3 | 351 | 16.9 | 0.072 |
| medium | + measurement tools | 0.166 [0.128, 0.206] | 0.534 | 0.000 | 1.000 | 6 | 506 | 23.8 | 0.121 |
| high | + measurement tools | 0.183 [0.142, 0.226] | 0.586 | 0.000 | 1.000 | 9 | 1010 | 32.4 | 0.182 |
| low | + tools + specialist | 0.075 [0.049, 0.104] | 0.810 | 0.000 | 0.395 | 4 | 94 | 17.8 | 0.056 |
| medium | + tools + specialist | 0.230 [0.185, 0.279] | 0.922 | 0.000 | 1.000 | 6 | 368 | 23.7 | 0.100 |
| high | + tools + specialist | 0.234 [0.187, 0.283] | 0.897 | 0.000 | 1.000 | 10 | 1020 | 33.0 | 0.177 |

| effort | arm | − medium (paired) | p (Holm, 4 tests) | clips better / medium better | on answered questions | cost ratio | thinking ratio | latency ratio |
|---|---|---|---|---|---|---|---|---|
| high | frames only | -0.011 [-0.038, +0.013] | 0.8432 | 13 / 17 | - | 1.04× | 1.46× | 1.09× |
| high | + measurement tools | +0.017 [-0.009, +0.045] | 0.7602 | 25 / 20 | - | 1.50× | 2.15× | 1.42× |
| low | + tools + specialist | -0.155 [-0.196, -0.115] | 0.0004 | 3 / 56 | -0.008 [-0.041, +0.023] | 0.59× | 0.29× | 0.73× |
| high | + tools + specialist | +0.004 [-0.021, +0.028] | 0.8432 | 16 / 15 | - | 1.77× | 2.87× | 1.44× |
