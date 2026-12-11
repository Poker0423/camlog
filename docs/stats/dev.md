# CameraLogBench real dev: statistics

65 Log clips, 19 not-Log (graded) clips. Scores are per clip (mean over option-order rotations or seeds); 95 % CIs from 10000 clip-bootstrap resamples.

## Accuracy on Log clips

| system | acc | top-2 | right brand | macro recall | not-Log recall | Log called not-Log | errors |
|---|---|---|---|---|---|---|---|
| formula:formula | 0.062 [0.015, 0.123] | 0.185 [0.092, 0.292] | 0.200 [0.108, 0.308] | 0.040 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0 |
| specialist:camera_both | 0.200 [0.108, 0.308] | 0.277 [0.169, 0.385] | 0.231 [0.138, 0.338] | 0.223 | 0.947 [0.842, 1.000] | 0.185 [0.092, 0.277] | 0 |
| specialist:camera_both_s1 | 0.185 [0.092, 0.277] | 0.262 [0.154, 0.369] | 0.215 [0.123, 0.323] | 0.181 | 0.947 [0.842, 1.000] | 0.215 [0.123, 0.323] | 0 |
| specialist:camera_both_s2 | 0.200 [0.108, 0.292] | 0.308 [0.200, 0.415] | 0.215 [0.123, 0.323] | 0.215 | 0.947 [0.842, 1.000] | 0.154 [0.077, 0.246] | 0 |
| specialist:seeds | 0.195 [0.113, 0.287] | 0.282 [0.190, 0.385] | 0.221 [0.138, 0.313] | 0.206 | 0.947 [0.842, 1.000] | 0.185 [0.108, 0.267] | 0 |
| opus:view | 0.100 [0.038, 0.169] | 0.238 [0.146, 0.338] | 0.162 [0.085, 0.246] | 0.080 | 0.684 [0.474, 0.868] | 0.038 [0.000, 0.085] | 0 |
| opus:full | 0.177 [0.100, 0.262] | 0.300 [0.200, 0.408] | 0.238 [0.146, 0.338] | 0.186 | 0.684 [0.474, 0.868] | 0.023 [0.000, 0.062] | 0 |
| opus:expert | 0.223 [0.131, 0.323] | 0.323 [0.215, 0.438] | 0.292 [0.192, 0.400] | 0.230 | 0.816 [0.632, 0.974] | 0.038 [0.000, 0.092] | 0 |
| sol:view | 0.185 [0.092, 0.277] | 0.323 [0.215, 0.431] | 0.215 [0.123, 0.323] | 0.126 | 0.947 [0.842, 1.000] | 0.015 [0.000, 0.046] | 0 |
| sol:full | 0.108 [0.046, 0.185] | 0.308 [0.200, 0.415] | 0.154 [0.077, 0.246] | 0.061 | 0.789 [0.579, 0.947] | 0.015 [0.000, 0.046] | 0 |
| sol:expert | 0.292 [0.185, 0.400] | 0.354 [0.246, 0.477] | 0.323 [0.215, 0.431] | 0.273 | 0.947 [0.842, 1.000] | 0.046 [0.000, 0.108] | 0 |

## Paired differences in Log accuracy (same clips)

p = two-sided paired bootstrap p (floored at 1/10000); p (Holm) = Holm-Bonferroni adjusted over all 15 tests in this table.

| a - b | diff | 95 % CI | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|---|
| opus:full - opus:view | +0.077 | [+0.008, +0.154] | 0.0332 | 0.3888 | 9 / 3 |
| opus:expert - opus:full | +0.046 | [-0.062, +0.154] | 0.4314 | 1.0000 | 12 / 8 |
| opus:expert - opus:view | +0.123 | [+0.015, +0.238] | 0.0324 | 0.3888 | 15 / 6 |
| opus:expert - specialist:seeds | +0.028 | [-0.041, +0.100] | 0.4020 | 1.0000 | 9 / 6 |
| opus:expert - specialist:camera_both | +0.023 | [-0.038, +0.085] | 0.5478 | 1.0000 | 5 / 3 |
| specialist:seeds - formula:formula | +0.133 | [+0.041, +0.231] | 0.0058 | 0.0812 | 15 / 2 |
| opus:view - formula:formula | +0.038 | [-0.054, +0.131] | 0.4690 | 1.0000 | 9 / 4 |
| specialist:seeds - opus:view | +0.095 | [-0.018, +0.205] | 0.0996 | 0.7856 | 15 / 8 |
| specialist:seeds - opus:full | +0.018 | [-0.100, +0.133] | 0.7822 | 1.0000 | 13 / 12 |
| sol:full - sol:view | -0.077 | [-0.154, -0.015] | 0.0100 | 0.1300 | 0 / 5 |
| sol:expert - sol:full | +0.185 | [+0.092, +0.277] | 0.0001 | 0.0015 | 12 / 0 |
| sol:expert - sol:view | +0.108 | [+0.000, +0.215] | 0.0832 | 0.7488 | 11 / 4 |
| sol:view - opus:view | +0.085 | [-0.008, +0.185] | 0.0982 | 0.7856 | 10 / 5 |
| sol:full - opus:full | -0.069 | [-0.177, +0.031] | 0.1942 | 1.0000 | 6 / 11 |
| sol:expert - opus:expert | +0.069 | [+0.000, +0.146] | 0.0694 | 0.6940 | 8 / 2 |

## Abstention probe (true curve removed; correct answer = undetermined)

| system | abstain | chose not-Log | most common answers |
|---|---|---|---|
| opus:view | 0.000 | 0.038 | sony_slog3 49, dji_dlogm 46, arri_logc3 26 |
| opus:full | 0.000 | 0.023 | sony_slog3 64, arri_logc3 16, dji_dlogm 15 |
| opus:expert | 0.000 | 0.015 | nikon_nlog 24, arri_logc4 20, canon_clog3 14 |
| sol:view | 0.200 | 0.015 | sony_slog3 20, undetermined 13, arri_logc3 8 |
| sol:full | 0.508 | 0.015 | undetermined 33, sony_slog3 9, nikon_nlog 5 |
| sol:expert | 0.154 | 0.031 | nikon_nlog 13, undetermined 10, arri_logc4 9 |

## Prediction bias and stability on Log clips

| system | most common answers | top share | entropy (bits) | distinct | same answer across orders |
|---|---|---|---|---|---|
| formula:formula | canon_clog3 11, dji_dlogm 9, arri_logc4 9 | 0.17 | 3.29 | 13 | - |
| specialist:camera_both | not_log 12, arri_logc4 10, canon_clog3 9 | 0.18 | 3.27 | 12 | - |
| specialist:camera_both_s1 | not_log 14, arri_logc4 12, canon_clog3 8 | 0.22 | 3.16 | 12 | - |
| specialist:camera_both_s2 | not_log 10, canon_clog3 8, red_log3g10 8 | 0.15 | 3.57 | 14 | - |
| specialist:seeds | not_log 36, arri_logc4 26, canon_clog3 25 | 0.18 | 3.42 | 14 | 0.55 |
| opus:view | sony_slog3 61, dji_dlogm 28, arri_logc3 27 | 0.47 | 2.08 | 10 | 0.64 |
| opus:full | sony_slog3 75, dji_dlogm 11, arri_logc3 10 | 0.58 | 2.27 | 12 | 0.71 |
| opus:expert | canon_clog3 19, nikon_nlog 18, arri_logc4 17 | 0.15 | 3.60 | 15 | 0.86 |
| sol:view | sony_slog3 22, undetermined 13, dji_dlog 8 | 0.34 | 2.89 | 12 | - |
| sol:full | undetermined 29, sony_slog3 9, dji_dlog 6 | 0.45 | 2.71 | 12 | - |
| sol:expert | arri_logc4 10, nikon_nlog 9, canon_clog3 8 | 0.15 | 3.56 | 15 | - |

## Prior and abstention on Log clips (the true curve is offered)

Share of Log clips answered `sony_slog3` (gold share 0.092) and `undetermined`, with 95 % clip-bootstrap CIs.

| system | answers sony_slog3 | answers undetermined |
|---|---|---|
| formula:formula | 0.015 [0.000, 0.046] | 0.000 [0.000, 0.000] |
| specialist:camera_both | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| specialist:camera_both_s1 | 0.015 [0.000, 0.046] | 0.000 [0.000, 0.000] |
| specialist:camera_both_s2 | 0.046 [0.000, 0.108] | 0.000 [0.000, 0.000] |
| specialist:seeds | 0.021 [0.005, 0.041] | 0.000 [0.000, 0.000] |
| opus:view | 0.469 [0.369, 0.569] | 0.000 [0.000, 0.000] |
| opus:full | 0.577 [0.469, 0.677] | 0.000 [0.000, 0.000] |
| opus:expert | 0.085 [0.031, 0.146] | 0.000 [0.000, 0.000] |
| sol:view | 0.338 [0.231, 0.462] | 0.200 [0.108, 0.308] |
| sol:full | 0.138 [0.062, 0.231] | 0.446 [0.323, 0.569] |
| sol:expert | 0.000 [0.000, 0.000] | 0.015 [0.000, 0.046] |

## Agreement between models (same arm, same Log question and option order)

| a ~ b | Log questions | same answer | acc when same | both right | only a right | only b right | both wrong |
|---|---|---|---|---|---|---|---|
| sol:view ~ opus:view | 65 | 0.262 | 0.235 | 4 | 8 | 4 | 49 |
| sol:full ~ opus:full | 65 | 0.200 | 0.308 | 4 | 3 | 8 | 50 |
| sol:expert ~ opus:expert | 65 | 0.738 | 0.271 | 13 | 6 | 1 | 45 |

## opus:expert vs the specialist it was offered

Agrees on 75% of 130 Log calls (accuracy when agreeing 0.224). Of 32 disagreements: the LLM was right 7, the specialist was right 4, both wrong 21.

## sol:expert vs the specialist it was offered

Agrees on 78% of 65 Log calls (accuracy when agreeing 0.255). Of 14 disagreements: the LLM was right 6, the specialist was right 0, both wrong 8.

## Recall per gold curve

| gold | formula:formula | specialist:camera_both | specialist:camera_both_s1 | specialist:camera_both_s2 | specialist:seeds | opus:view | opus:full | opus:expert | sol:view | sol:full | sol:expert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| apple_log | 0.00 | 0.50 | 0.00 | 0.50 | 0.33 | 0.00 | 0.75 | 0.50 | 0.00 | 0.00 | 0.50 |
| apple_log2 | 0.00 | 0.17 | 0.17 | 0.17 | 0.17 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 | 0.17 |
| arri_logc3 | 0.00 | 0.20 | 0.40 | 0.60 | 0.40 | 0.20 | 0.20 | 0.20 | 0.00 | 0.00 | 0.40 |
| arri_logc4 | 0.00 | 0.25 | 0.25 | 0.25 | 0.25 | 0.00 | 0.00 | 0.12 | 0.00 | 0.00 | 0.25 |
| bmd_film_gen5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| canon_clog2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| canon_clog3 | 0.25 | 0.75 | 0.50 | 0.25 | 0.50 | 0.00 | 0.38 | 0.62 | 0.50 | 0.25 | 0.75 |
| dji_dlog | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.14 | 0.18 | 0.45 | 0.45 | 0.45 |
| fuji_flog2c | 0.00 | 0.17 | 0.00 | 0.17 | 0.11 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 | 0.17 |
| kine_log3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nikon_nlog | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.00 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| not_log | 0.00 | 0.95 | 0.95 | 0.95 | 0.95 | 0.68 | 0.68 | 0.82 | 0.95 | 0.79 | 0.95 |
| red_log3g10 | 0.27 | 0.36 | 0.36 | 0.36 | 0.36 | 0.05 | 0.05 | 0.27 | 0.18 | 0.09 | 0.36 |
| sony_slog3 | 0.00 | 0.00 | 0.17 | 0.00 | 0.06 | 0.75 | 0.92 | 0.25 | 0.50 | 0.00 | 0.00 |

## Most frequent confusions (Log clips; share of that gold curve's calls)

- **formula:formula**: red_log3g10 -> arri_logc4 36%; arri_logc3 -> nikon_nlog 60%; dji_dlog -> apple_log 27%; apple_log2 -> dji_dlogm 50%; canon_clog2 -> canon_clog3 75%; fuji_flog2c -> dji_dlogm 50%
- **specialist:camera_both**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; sony_slog3 -> not_log 50%; dji_dlog -> not_log 27%; dji_dlog -> arri_logc3 27%; red_log3g10 -> not_log 27%
- **specialist:camera_both_s1**: red_log3g10 -> arri_logc4 36%; dji_dlog -> not_log 36%; fuji_flog2c -> arri_logc4 50%; sony_slog3 -> not_log 50%; arri_logc3 -> fuji_flog2 40%; dji_dlog -> canon_clog3 18%
- **specialist:camera_both_s2**: dji_dlog -> not_log 36%; sony_slog3 -> canon_clog3 50%; dji_dlog -> sony_slog3 18%; apple_log2 -> nikon_nlog 33%; red_log3g10 -> fuji_flog2 18%; bmd_film_gen5 -> red_log3g10 67%
- **specialist:seeds**: dji_dlog -> not_log 33%; red_log3g10 -> arri_logc4 27%; sony_slog3 -> not_log 44%; sony_slog3 -> canon_clog3 39%; apple_log2 -> nikon_nlog 39%; arri_logc4 -> canon_clog3 50%
- **opus:view**: red_log3g10 -> arri_logc3 50%; red_log3g10 -> sony_slog3 45%; dji_dlog -> dji_dlogm 36%; apple_log2 -> sony_slog3 58%; fuji_flog2c -> sony_slog3 58%; dji_dlog -> sony_slog3 27%
- **opus:full**: red_log3g10 -> sony_slog3 59%; fuji_flog2c -> sony_slog3 92%; dji_dlog -> sony_slog3 45%; arri_logc3 -> sony_slog3 80%; apple_log2 -> sony_slog3 58%; arri_logc4 -> sony_slog3 75%
- **opus:expert**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; dji_dlog -> arri_logc3 27%; sony_slog3 -> canon_clog3 33%; fuji_flog2c -> apple_log 33%; canon_clog2 -> arri_logc4 50%
- **sol:view**: red_log3g10 -> sony_slog3 36%; fuji_flog2c -> sony_slog3 67%; apple_log2 -> sony_slog3 50%; red_log3g10 -> undetermined 27%; bmd_film_gen5 -> undetermined 67%; arri_logc4 -> sony_slog3 50%
- **sol:full**: red_log3g10 -> undetermined 64%; sony_slog3 -> undetermined 67%; dji_dlog -> undetermined 36%; arri_logc3 -> undetermined 60%; apple_log2 -> apple_log 50%; bmd_film_gen5 -> undetermined 100%
- **sol:expert**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; dji_dlog -> arri_logc3 27%; arri_logc3 -> fuji_flog2 40%; sony_slog3 -> canon_clog3 33%; canon_clog2 -> arri_logc4 50%

## Coverage of the agent runs

Expected = one `curve` call per clip and one `curve_absent` call per Log clip, per option order. Retried = needed a second attempt after an error; errors = still failed after the retries.

| system | transport | option orders (kept / run) | curve calls | curve_absent calls | duplicates | errors | unparsed | no answer | retried |
|---|---|---|---|---|---|---|---|---|---|
| opus:view | claude-code-cli | 2 / 2 | 168 / 168 | 130 / 130 | 0 | 0 | 0 | 0 | 0 |
| opus:full | claude-code-cli | 2 / 2 | 168 / 168 | 130 / 130 | 0 | 0 | 0 | 0 | 0 |
| opus:expert | claude-code-cli | 2 / 2 | 168 / 168 | 130 / 130 | 0 | 0 | 0 | 0 | 0 |
| sol:view | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| sol:full | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| sol:expert | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 5 |

## Latency, tool use, tokens and cost per call (curve + curve_absent)

Median [quartiles] over calls. Latency is wall-clock per call (CLI start-up, model and tool time) over calls that needed one attempt and took at most 1500 s; *waits* counts single-attempt calls above that, whose clock includes a usage-cap pause. Tokens are session totals as each CLI reports them (input includes cached prompt tokens; output includes reasoning). Cost is the CLI's list-price estimate; the Codex CLI reports none.

| system | latency s | waits | tool calls | mean tool calls | max tool calls | input tokens (k) | cached share | output tokens | mean cost USD |
|---|---|---|---|---|---|---|---|---|---|
| opus:view | 15.7 [14.6, 16.6] | 0 | 3 [3, 3] | 3.0 | 4 | 9.9 [9.9, 9.9] | 0.38 | 976 [896, 1047] | 0.069 (n=298) |
| opus:full | 23.4 [19.8, 28.1] | 0 | 6 [5, 7] | 6.3 | 11 | 25.3 [23.3, 38.4] | 0.68 | 1497 [1238, 1871] | 0.118 (n=298) |
| opus:expert | 22.7 [20.7, 27.3] | 0 | 5 [5, 7] | 5.6 | 10 | 20.8 [19.9, 33.0] | 0.69 | 1256 [1100, 1600] | 0.096 (n=298) |
| sol:view | 68.6 [60.2, 76.2] | 2 | 3 [3, 3] | 3.0 | 3 | 93.2 [75.7, 94.9] | 0.78 | 2547 [2280, 2831] | not recorded |
| sol:full | 42.0 [37.4, 52.2] | 4 | 31 [26, 37] | 40.7 | 1100 | 120.2 [109.1, 130.7] | 0.75 | 1178 [1035, 1380] | not recorded |
| sol:expert | 45.5 [40.7, 57.8] | 0 | 29 [26, 34] | 30.5 | 59 | 113.7 [109.1, 129.8] | 0.72 | 1121 [980, 1317] | not recorded |

## Tool mix (mean calls per record)

- **opus:view**: view_frame 3.0
- **opus:full**: frame_stats 2.6, view_frame 1.6, candidate_check 1.0, find_patches 0.6, curve_table 0.3, sample_region 0.2, decode_region 0.0
- **opus:expert**: frame_stats 1.8, view_frame 1.2, specialist_model 1.0, candidate_check 0.9, curve_table 0.3, find_patches 0.3, sample_region 0.1
- **sol:view**: view_frame 3.0
- **sol:full**: decode_region 15.4, sample_region 12.1, view_frame 3.2, frame_stats 3.0, candidate_check 3.0, find_patches 3.0, curve_table 1.0
- **sol:expert**: decode_region 10.8, sample_region 5.6, view_frame 3.1, frame_stats 3.0, candidate_check 3.0, find_patches 3.0, specialist_model 1.0, curve_table 1.0
