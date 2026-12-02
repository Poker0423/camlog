Claude Opus 5.5 on the dev slice at two reasoning efforts (same prompt version, same harness; the high-effort queue ran `view` / `measure` / `full`, the medium one `view` / `full` / `expert`). 65 Log and 19 not-Log clips, 2 option orders, 95 % clip-bootstrap CIs. Source: `docs/stats/report_effort.json` (from `runs/agent/dev__opus.jsonl`, `dev__opus_med.jsonl`).

| effort | arm | Log acc | not-Log recall | probe: abstains | median tool calls | median latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|
| high | frames only | 0.115 [0.054, 0.185] | 0.711 | 0.000 | 3 | 17.0 | 0.072 |
| high | + image statistics | 0.123 [0.054, 0.192] | 0.947 | 0.000 | 7 | 36.6 | 0.149 |
| high | + measurement tools | 0.200 [0.115, 0.292] | 0.684 | 0.000 | 9 | 33.2 | 0.176 |
| medium | frames only | 0.100 [0.038, 0.169] | 0.684 | 0.000 | 3 | 15.7 | 0.069 |
| medium | + measurement tools | 0.177 [0.100, 0.262] | 0.684 | 0.000 | 6 | 23.4 | 0.118 |
| medium | + tools + specialist | 0.223 [0.131, 0.323] | 0.816 | 0.000 | 5 | 22.7 | 0.096 |

| a - b (paired, dev) | difference [95 % CI] | p | clips a better / b better |
|---|---|---|---|
| `high:view - medium:view` | +0.015 [-0.023, +0.062] | 0.5846 | 5 / 3 |
| `high:full - medium:full` | +0.023 [-0.031, +0.077] | 0.4768 | 6 / 4 |
