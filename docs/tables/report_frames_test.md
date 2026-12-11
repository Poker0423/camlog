Claude Opus 5.5 on the held-out test slice with one frame (the clip's middle frame, `single`) instead of the default three (`k3`), medium effort; 265 Log and 58 not-Log clips, 2 option orders each, 95 % clip-bootstrap CIs. *same answer*: share of Log questions answered identically. Source: `docs/stats/frames_test.json`.

| frames | arm | Log acc | not-Log recall | answers S-Log3 (Log clips) | tool calls | latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|
| single | + tools + specialist | 0.219 [0.172, 0.266] | 0.914 | 0.087 | 4 | 19.9 | 0.080 |
| k3 | + tools + specialist | 0.230 [0.185, 0.279] | 0.922 | 0.058 | 6 | 23.7 | 0.100 |

| a - b (paired) | difference [95 % CI] | p (Holm, 1 test) | clips a better / b better | same answer | cost ratio | tool-call ratio | latency ratio |
|---|---|---|---|---|---|---|---|
| single:expert - k3:expert | -0.011 [-0.042, +0.019] | 0.5416 | 18 / 22 | 0.751 | 0.80× | 0.77× | 0.83× |
