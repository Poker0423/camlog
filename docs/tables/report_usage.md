Per call on the dev slice (`curve` and `curve_absent`), medians unless noted. Latency is wall-clock and includes CLI start-up; calls that waited on a usage cap or were retried are excluded from it. Token counts are session totals as each CLI reports them (cached prompt tokens are counted differently), so compare orders of magnitude. Cost is the Claude Code CLI's list-price equivalent; both runs used subscriptions. Source: `docs/stats/dev.json` (`usage`).

| system | records | latency (s) | tool calls | input tokens | output tokens | mean cost (USD) |
|---|---|---|---|---|---|---|
| Claude Opus 5.5, frames only | 298 | 15.7 | 3 | 9909 | 976 | 0.069 |
| Claude Opus 5.5, + measurement tools | 298 | 23.4 | 6 | 25320 | 1497 | 0.118 |
| Claude Opus 5.5, + tools + specialist | 298 | 22.7 | 5 | 20836 | 1256 | 0.096 |
| GPT-6.2 Sol, frames only | 149 | 68.6 | 3 | 93240 | 2547 | not reported |
| GPT-6.2 Sol, + measurement tools | 149 | 42.0 | 31 | 120168 | 1178 | not reported |
| GPT-6.2 Sol, + tools + specialist | 149 | 45.5 | 29 | 113749 | 1121 | not reported |
