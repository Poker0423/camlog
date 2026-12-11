Claude Opus 5.5 on the held-out test slice at medium (Table 1) and high reasoning effort, same prompt, tools and harness; 265 Log and 58 not-Log clips, 2 option orders each, 95 % clip-bootstrap CIs. Per call (`curve` and `curve_absent`): median tool calls, thinking tokens and wall-clock latency; mean cost is the Claude Code CLI's list-price equivalent. Source: `docs/stats/effort_test.json`, thinking tokens from `docs/stats/effort_traces.json` (per-call traces).

| effort | arm | Log acc | not-Log recall | probe: abstains | tool calls | thinking tokens | latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|---|
| medium | frames only | 0.104 [0.072, 0.138] | 0.698 | 0.000 | 3 | 249 | 15.4 | 0.069 |
| high | frames only | 0.092 [0.062, 0.126] | 0.655 | 0.000 | 3 | 351 | 16.9 | 0.072 |
| medium | + measurement tools | 0.166 [0.128, 0.206] | 0.534 | 0.000 | 6 | 506 | 23.8 | 0.121 |
| high | + measurement tools | 0.183 [0.142, 0.226] | 0.586 | 0.000 | 9 | 1010 | 32.4 | 0.182 |
| medium | + tools + specialist | 0.230 [0.185, 0.279] | 0.922 | 0.000 | 6 | 368 | 23.7 | 0.100 |
| high | + tools + specialist | 0.234 [0.187, 0.283] | 0.897 | 0.000 | 10 | 1020 | 33.0 | 0.177 |

| arm | high − medium (paired) | p (Holm, 3 tests) | clips high better / medium better | cost ratio | thinking ratio | latency ratio |
|---|---|---|---|---|---|---|
| frames only | -0.011 [-0.038, +0.013] | 0.8432 | 13 / 17 | 1.04× | 1.46× | 1.09× |
| + measurement tools | +0.017 [-0.009, +0.045] | 0.7602 | 25 / 20 | 1.50× | 2.15× | 1.42× |
| + tools + specialist | +0.004 [-0.021, +0.028] | 0.8432 | 16 / 15 | 1.77× | 2.87× | 1.44× |
