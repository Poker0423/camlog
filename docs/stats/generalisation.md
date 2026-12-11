# Generalisation to the benchmark's other real subsets

Recorded Opus 5.5 runs at medium effort (single frame input), 2 option orders, vs the specialist (3 seeds) and the formula baseline on the same clips. Scores are per clip; 95 % CIs from 10000 clip-bootstrap resamples.

## Log accuracy per subset

| system | test slice (265 Log) | real_chart (30 Log) | reencode (72 Log) |
|---|---|---|---|
| Formula baseline | 0.087 [0.053, 0.121] | 0.067 [0.000, 0.167] | 0.139 [0.069, 0.222] |
| Specialist, mean of 3 seeds | 0.170 [0.133, 0.211] | 0.567 [0.389, 0.733] | 0.218 [0.139, 0.301] |
| Opus, frames only | 0.104 [0.072, 0.138] | 0.167 [0.083, 0.250] | 0.083 [0.028, 0.153] |
| Opus, + measurement tools | 0.166 [0.128, 0.206] | 0.700 [0.550, 0.850] | 0.104 [0.042, 0.181] |
| Opus, + tools + specialist | 0.230 [0.185, 0.279] | 0.700 [0.550, 0.850] | 0.201 [0.125, 0.292] |
| Always the most frequent curve | 0.162 (`dji_dlog`) | 0.500 (`arri_logc4`) | 0.083 (any of 12 tied curves) |

## real_chart: 30 Log, 0 not-Log clips

| system | Log acc | top-2 | right brand | macro recall | acc off `arri_logc4` (15 Log) | not-Log recall | Log called not-Log |
|---|---|---|---|---|---|---|---|
| Formula baseline | 0.067 [0.000, 0.167] | 0.567 [0.400, 0.733] | 0.133 [0.033, 0.267] | 0.089 | 0.067 | - | 0.000 [0.000, 0.000] |
| Specialist, mean of 3 seeds | 0.567 [0.389, 0.733] | 0.633 [0.467, 0.800] | 0.578 [0.400, 0.744] | 0.193 | 0.156 | - | 0.000 [0.000, 0.000] |
| Opus, frames only | 0.167 [0.083, 0.250] | 0.300 [0.183, 0.433] | 0.333 [0.200, 0.467] | 0.124 | 0.100 | - | 0.017 [0.000, 0.050] |
| Opus, + measurement tools | 0.700 [0.550, 0.850] | 0.817 [0.683, 0.917] | 0.750 [0.600, 0.883] | 0.494 | 0.467 | - | 0.000 [0.000, 0.000] |
| Opus, + tools + specialist | 0.700 [0.550, 0.850] | 0.733 [0.583, 0.867] | 0.767 [0.617, 0.900] | 0.438 | 0.400 | - | 0.000 [0.000, 0.000] |

Paired differences in Log accuracy (same clips; p Holm-adjusted over the 6 tests of this subset):

| a - b | diff [95 % CI] | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| opus:expert - specialist:seeds | +0.133 [+0.050, +0.233] | 0.0006 | 0.0024 | 7 / 0 |
| opus:expert - opus:full | +0.000 [-0.083, +0.083] | 1.0000 | 1.0000 | 3 / 3 |
| opus:full - opus:view | +0.533 [+0.350, +0.700] | 0.0001 | 0.0006 | 21 / 2 |
| opus:full - specialist:seeds | +0.133 [+0.011, +0.267] | 0.0326 | 0.0978 | 7 / 2 |
| specialist:seeds - formula:formula | +0.500 [+0.311, +0.689] | 0.0001 | 0.0006 | 16 / 1 |
| opus:view - formula:formula | +0.100 [-0.017, +0.217] | 0.1308 | 0.2616 | 9 / 2 |

Opus, + tools + specialist agrees with specialist seed 0 on 78% of 60 Log calls; of 13 disagreements the LLM was right 6, the specialist 0, neither 7.

Tool use per call (mean count; share of calls using the tool in brackets):

- **Opus, frames only** (1.0 tool calls): view_frame 1.00 (100%)
- **Opus, + measurement tools** (11.6 tool calls): sample_region 4.77 (95%), decode_region 2.00 (40%), candidate_check 1.00 (100%), frame_stats 1.00 (100%), view_frame 1.00 (100%), curve_table 0.97 (97%), find_patches 0.90 (90%)
- **Opus, + tools + specialist** (10.0 tool calls): sample_region 4.07 (88%), candidate_check 1.00 (100%), frame_stats 1.00 (100%), specialist_model 1.00 (100%), view_frame 1.00 (100%), curve_table 0.73 (73%), decode_region 0.62 (8%), find_patches 0.57 (57%)

Most common answers on Log clips:

- **Formula baseline**: canon_clog3 14, dji_dlogm 5, apple_log 4
- **Specialist, mean of 3 seeds**: arri_logc4 66, fuji_flog2 14, nikon_nlog 9
- **Opus, frames only**: arri_logc3 31, arri_logc4 7, dji_dlogm 7
- **Opus, + measurement tools**: arri_logc4 28, arri_logc3 8, apple_log 5
- **Opus, + tools + specialist**: arri_logc4 32, fuji_flog2 9, nikon_nlog 5

## reencode: 72 Log, 12 not-Log clips

| system | Log acc | Log acc, scene-cluster CI (6 scenes) | top-2 | right brand | macro recall | not-Log recall | Log called not-Log |
|---|---|---|---|---|---|---|---|
| Formula baseline | 0.139 [0.069, 0.222] | 0.139 [0.069, 0.208] | 0.278 [0.181, 0.375] | 0.194 [0.111, 0.292] | 0.139 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Specialist, mean of 3 seeds | 0.218 [0.139, 0.301] | 0.218 [0.111, 0.338] | 0.356 [0.264, 0.454] | 0.241 [0.157, 0.329] | 0.218 | 0.944 [0.833, 1.000] | 0.227 [0.144, 0.315] |
| Opus, frames only | 0.083 [0.028, 0.153] | 0.083 [0.042, 0.125] | 0.160 [0.083, 0.250] | 0.125 [0.056, 0.208] | 0.083 | 0.542 [0.250, 0.792] | 0.167 [0.083, 0.264] |
| Opus, + measurement tools | 0.104 [0.042, 0.181] | 0.104 [0.049, 0.167] | 0.167 [0.083, 0.257] | 0.153 [0.069, 0.236] | 0.104 | 0.417 [0.167, 0.667] | 0.076 [0.028, 0.139] |
| Opus, + tools + specialist | 0.201 [0.125, 0.292] | 0.201 [0.083, 0.396] | 0.299 [0.201, 0.403] | 0.222 [0.139, 0.319] | 0.201 | 0.875 [0.667, 1.000] | 0.146 [0.076, 0.229] |

Paired differences in Log accuracy (same clips; p Holm-adjusted over the 6 tests of this subset):

| a - b | diff [95 % CI] | scene-cluster CI | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|---|
| opus:expert - specialist:seeds | -0.016 [-0.090, +0.058] | [-0.100, +0.081] | 0.6890 | 1.0000 | 9 / 12 |
| opus:expert - opus:full | +0.097 [+0.007, +0.194] | [+0.014, +0.229] | 0.0380 | 0.2280 | 12 / 5 |
| opus:full - opus:view | +0.021 [-0.028, +0.069] | [-0.035, +0.083] | 0.4938 | 1.0000 | 3 / 1 |
| opus:full - specialist:seeds | -0.113 [-0.231, +0.007] | [-0.181, -0.046] | 0.0634 | 0.3170 | 8 / 22 |
| specialist:seeds - formula:formula | +0.079 [-0.032, +0.190] | [-0.028, +0.162] | 0.1850 | 0.7400 | 20 / 8 |
| opus:view - formula:formula | -0.056 [-0.153, +0.042] | [-0.111, +0.000] | 0.3442 | 1.0000 | 5 / 9 |

By re-encoding variant (Log accuracy for Log variants, not-Log recall for the others):

| system | fake_log (6, notlog_recall) | from_bmd_film_gen5 (12, log_acc) | from_dji_dlog (36, log_acc) | from_red_log3g10 (24, log_acc) | rec709 (6, notlog_recall) |
|---|---|---|---|---|---|
| Formula baseline | 0.000 | 0.167 | 0.111 | 0.167 | 0.000 |
| Specialist, mean of 3 seeds | 0.889 | 0.306 | 0.102 | 0.347 | 1.000 |
| Opus, frames only | 0.250 | 0.167 | 0.056 | 0.083 | 0.833 |
| Opus, + measurement tools | 0.333 | 0.083 | 0.069 | 0.167 | 0.500 |
| Opus, + tools + specialist | 0.833 | 0.125 | 0.083 | 0.417 | 0.917 |

Opus, + tools + specialist agrees with specialist seed 0 on 56% of 144 Log calls; of 64 disagreements the LLM was right 9, the specialist 10, neither 45.

Tool use per call (mean count; share of calls using the tool in brackets):

- **Opus, frames only** (1.0 tool calls): view_frame 1.00 (100%)
- **Opus, + measurement tools** (3.5 tool calls): candidate_check 1.00 (100%), frame_stats 1.00 (100%), view_frame 1.00 (100%), find_patches 0.19 (19%), curve_table 0.14 (14%), sample_region 0.12 (8%), decode_region 0.02 (1%)
- **Opus, + tools + specialist** (4.4 tool calls): frame_stats 1.00 (100%), specialist_model 1.00 (100%), view_frame 1.00 (100%), candidate_check 0.96 (96%), curve_table 0.18 (18%), sample_region 0.14 (10%), find_patches 0.12 (12%), decode_region 0.04 (1%)

Most common answers on Log clips:

- **Formula baseline**: arri_logc4 13, apple_log2 13, canon_clog3 10
- **Specialist, mean of 3 seeds**: not_log 49, arri_logc4 42, nikon_nlog 35
- **Opus, frames only**: dji_dlogm 50, sony_slog3 41, arri_logc3 28
- **Opus, + measurement tools**: dji_dlogm 39, sony_slog3 38, arri_logc3 17
- **Opus, + tools + specialist**: dji_dlogm 35, not_log 21, nikon_nlog 17
