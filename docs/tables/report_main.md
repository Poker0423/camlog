Held-out real test slice: 265 Log and 58 graded not-Log clips, one score per clip, 95 % clip-bootstrap CIs (10000 resamples). Opus rows average 2 option orders, GPT-6.2 Sol rows have 1 (order 0). Probe: share of `curve_absent` calls answered `undetermined` (the correct answer). Source: `docs/stats/test.json`; the two reference rows are computed from its gold counts.

| system | Log acc | top-2 | macro recall | not-Log recall | probe: abstains | most common answer on Log clips |
|---|---|---|---|---|---|---|
| Uniform guess over the 17 options | 0.059 | - | 0.059 | - | - | - |
| Always `dji_dlog` (most frequent gold curve) | 0.162 | - | 0.077 | 0.000 | - | - |
| Formula baseline (training-free) | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.090 | 0.000 [0.000, 0.000] | n/a | `dji_dlogm` 18% |
| Specialist, mean of 3 seeds | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.169 | 0.971 [0.925, 1.000] | n/a | `red_log3g10` 16% |
| Claude Opus 5.5, frames only | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.071 | 0.698 [0.586, 0.810] | 0.000 | `sony_slog3` 45% |
| Claude Opus 5.5, + measurement tools | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.152 | 0.534 [0.414, 0.647] | 0.000 | `sony_slog3` 51% |
| Claude Opus 5.5, + tools + specialist | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.197 | 0.922 [0.845, 0.983] | 0.000 | `nikon_nlog` 14% |
| GPT-6.2 Sol, frames only | 0.238 [0.189, 0.291] | 0.351 [0.294, 0.408] | 0.171 | 0.983 [0.948, 1.000] | 0.264 | `sony_slog3` 27% |
| GPT-6.2 Sol, + measurement tools | 0.151 [0.109, 0.196] | 0.340 [0.283, 0.396] | 0.100 | 0.948 [0.879, 1.000] | 0.434 | `undetermined` 45% |
| GPT-6.2 Sol, + tools + specialist | 0.223 [0.174, 0.275] | 0.358 [0.302, 0.419] | 0.188 | 0.983 [0.948, 1.000] | 0.121 | `nikon_nlog` 15% |
