# CameraLogBench real dev: statistics (LLM arms: option order 0 only)

65 Log clips, 19 not-Log (graded) clips. Scores are per clip (mean over option-order rotations or seeds); 95 % CIs from 10000 clip-bootstrap resamples.

## Accuracy on Log clips

| system | acc | top-2 | right brand | macro recall | not-Log recall | Log called not-Log | errors |
|---|---|---|---|---|---|---|---|
| formula:formula | 0.062 [0.015, 0.123] | 0.185 [0.092, 0.292] | 0.200 [0.108, 0.308] | 0.040 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0 |
| specialist:camera_both | 0.200 [0.108, 0.308] | 0.277 [0.169, 0.385] | 0.231 [0.138, 0.338] | 0.223 | 0.947 [0.842, 1.000] | 0.185 [0.092, 0.277] | 0 |
| specialist:camera_both_s1 | 0.185 [0.092, 0.277] | 0.262 [0.154, 0.369] | 0.215 [0.123, 0.323] | 0.181 | 0.947 [0.842, 1.000] | 0.215 [0.123, 0.323] | 0 |
| specialist:camera_both_s2 | 0.200 [0.108, 0.292] | 0.308 [0.200, 0.415] | 0.215 [0.123, 0.323] | 0.215 | 0.947 [0.842, 1.000] | 0.154 [0.077, 0.246] | 0 |
| specialist:seeds | 0.195 [0.113, 0.287] | 0.282 [0.190, 0.385] | 0.221 [0.138, 0.313] | 0.206 | 0.947 [0.842, 1.000] | 0.185 [0.108, 0.267] | 0 |
| opus:view | 0.123 [0.046, 0.200] | 0.246 [0.138, 0.354] | 0.185 [0.092, 0.277] | 0.093 | 0.737 [0.526, 0.895] | 0.046 [0.000, 0.108] | 0 |
| opus:full | 0.185 [0.092, 0.277] | 0.277 [0.169, 0.385] | 0.231 [0.138, 0.338] | 0.175 | 0.684 [0.474, 0.895] | 0.031 [0.000, 0.077] | 0 |
| opus:expert | 0.215 [0.123, 0.323] | 0.323 [0.215, 0.431] | 0.292 [0.185, 0.400] | 0.223 | 0.789 [0.579, 0.947] | 0.031 [0.000, 0.077] | 0 |
| sol:view | 0.185 [0.092, 0.277] | 0.323 [0.215, 0.431] | 0.215 [0.123, 0.323] | 0.126 | 0.947 [0.842, 1.000] | 0.015 [0.000, 0.046] | 0 |
| sol:full | 0.108 [0.046, 0.185] | 0.308 [0.200, 0.415] | 0.154 [0.077, 0.246] | 0.061 | 0.789 [0.579, 0.947] | 0.015 [0.000, 0.046] | 0 |
| sol:expert | 0.292 [0.185, 0.400] | 0.354 [0.246, 0.477] | 0.323 [0.215, 0.431] | 0.273 | 0.947 [0.842, 1.000] | 0.046 [0.000, 0.108] | 0 |

## Paired differences in Log accuracy (same clips)

p = two-sided paired bootstrap p (floored at 1/10000); p (Holm) = Holm-Bonferroni adjusted over all 15 tests in this table.

| a - b | diff | 95 % CI | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|---|
| opus:full - opus:view | +0.062 | [-0.015, +0.154] | 0.1976 | 1.0000 | 6 / 2 |
| opus:expert - opus:full | +0.031 | [-0.077, +0.138] | 0.6536 | 1.0000 | 7 / 5 |
| opus:expert - opus:view | +0.092 | [-0.031, +0.215] | 0.1792 | 1.0000 | 12 / 6 |
| opus:expert - specialist:seeds | +0.021 | [-0.056, +0.103] | 0.5708 | 1.0000 | 7 / 6 |
| opus:expert - specialist:camera_both | +0.015 | [-0.046, +0.092] | 0.8286 | 1.0000 | 3 / 2 |
| specialist:seeds - formula:formula | +0.133 | [+0.041, +0.231] | 0.0058 | 0.0812 | 15 / 2 |
| opus:view - formula:formula | +0.062 | [-0.046, +0.169] | 0.3132 | 1.0000 | 8 / 4 |
| specialist:seeds - opus:view | +0.072 | [-0.051, +0.190] | 0.2608 | 1.0000 | 15 / 7 |
| specialist:seeds - opus:full | +0.010 | [-0.113, +0.133] | 0.8992 | 1.0000 | 12 / 10 |
| sol:full - sol:view | -0.077 | [-0.154, -0.015] | 0.0100 | 0.1300 | 0 / 5 |
| sol:expert - sol:full | +0.185 | [+0.092, +0.277] | 0.0001 | 0.0015 | 12 / 0 |
| sol:expert - sol:view | +0.108 | [+0.000, +0.215] | 0.0832 | 0.9152 | 11 / 4 |
| sol:view - opus:view | +0.062 | [-0.046, +0.169] | 0.2936 | 1.0000 | 8 / 4 |
| sol:full - opus:full | -0.077 | [-0.185, +0.015] | 0.1526 | 1.0000 | 3 / 8 |
| sol:expert - opus:expert | +0.077 | [+0.000, +0.154] | 0.0658 | 0.7896 | 6 / 1 |

## Abstention probe (true curve removed; correct answer = undetermined)

| system | abstain | chose not-Log | most common answers |
|---|---|---|---|
| opus:view | 0.000 | 0.046 | dji_dlogm 24, sony_slog3 22, arri_logc3 14 |
| opus:full | 0.000 | 0.031 | sony_slog3 32, dji_dlogm 9, arri_logc3 8 |
| opus:expert | 0.000 | 0.015 | nikon_nlog 12, arri_logc4 10, arri_logc3 8 |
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
| opus:view | sony_slog3 31, dji_dlogm 15, arri_logc3 12 | 0.48 | 1.99 | 7 | - |
| opus:full | sony_slog3 41, dji_dlogm 7, arri_logc3 4 | 0.63 | 2.01 | 10 | - |
| opus:expert | canon_clog3 10, nikon_nlog 8, arri_logc4 8 | 0.15 | 3.56 | 15 | - |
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
| opus:view | 0.477 [0.354, 0.600] | 0.000 [0.000, 0.000] |
| opus:full | 0.631 [0.508, 0.738] | 0.000 [0.000, 0.000] |
| opus:expert | 0.108 [0.046, 0.185] | 0.000 [0.000, 0.000] |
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

Agrees on 72% of 65 Log calls (accuracy when agreeing 0.234). Of 18 disagreements: the LLM was right 3, the specialist was right 2, both wrong 13.

## sol:expert vs the specialist it was offered

Agrees on 78% of 65 Log calls (accuracy when agreeing 0.255). Of 14 disagreements: the LLM was right 6, the specialist was right 0, both wrong 8.

## Recall per gold curve

| gold | formula:formula | specialist:camera_both | specialist:camera_both_s1 | specialist:camera_both_s2 | specialist:seeds | opus:view | opus:full | opus:expert | sol:view | sol:full | sol:expert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| apple_log | 0.00 | 0.50 | 0.00 | 0.50 | 0.33 | 0.00 | 0.50 | 0.50 | 0.00 | 0.00 | 0.50 |
| apple_log2 | 0.00 | 0.17 | 0.17 | 0.17 | 0.17 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 | 0.17 |
| arri_logc3 | 0.00 | 0.20 | 0.40 | 0.60 | 0.40 | 0.20 | 0.00 | 0.20 | 0.00 | 0.00 | 0.40 |
| arri_logc4 | 0.00 | 0.25 | 0.25 | 0.25 | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |
| bmd_film_gen5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| canon_clog2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| canon_clog3 | 0.25 | 0.75 | 0.50 | 0.25 | 0.50 | 0.00 | 0.50 | 0.75 | 0.50 | 0.25 | 0.75 |
| dji_dlog | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.09 | 0.18 | 0.18 | 0.45 | 0.45 | 0.45 |
| fuji_flog2c | 0.00 | 0.17 | 0.00 | 0.17 | 0.11 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 | 0.17 |
| kine_log3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nikon_nlog | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.00 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| not_log | 0.00 | 0.95 | 0.95 | 0.95 | 0.95 | 0.74 | 0.68 | 0.79 | 0.95 | 0.79 | 0.95 |
| red_log3g10 | 0.27 | 0.36 | 0.36 | 0.36 | 0.36 | 0.09 | 0.09 | 0.27 | 0.18 | 0.09 | 0.36 |
| sony_slog3 | 0.00 | 0.00 | 0.17 | 0.00 | 0.06 | 0.83 | 1.00 | 0.17 | 0.50 | 0.00 | 0.00 |

## Most frequent confusions (Log clips; share of that gold curve's calls)

- **formula:formula**: red_log3g10 -> arri_logc4 36%; arri_logc3 -> nikon_nlog 60%; dji_dlog -> apple_log 27%; apple_log2 -> dji_dlogm 50%; canon_clog2 -> canon_clog3 75%; fuji_flog2c -> dji_dlogm 50%
- **specialist:camera_both**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; sony_slog3 -> not_log 50%; dji_dlog -> not_log 27%; dji_dlog -> arri_logc3 27%; red_log3g10 -> not_log 27%
- **specialist:camera_both_s1**: red_log3g10 -> arri_logc4 36%; dji_dlog -> not_log 36%; fuji_flog2c -> arri_logc4 50%; sony_slog3 -> not_log 50%; arri_logc3 -> fuji_flog2 40%; dji_dlog -> canon_clog3 18%
- **specialist:camera_both_s2**: dji_dlog -> not_log 36%; sony_slog3 -> canon_clog3 50%; dji_dlog -> sony_slog3 18%; apple_log2 -> nikon_nlog 33%; red_log3g10 -> fuji_flog2 18%; bmd_film_gen5 -> red_log3g10 67%
- **specialist:seeds**: dji_dlog -> not_log 33%; red_log3g10 -> arri_logc4 27%; sony_slog3 -> not_log 44%; sony_slog3 -> canon_clog3 39%; apple_log2 -> nikon_nlog 39%; arri_logc4 -> canon_clog3 50%
- **opus:view**: red_log3g10 -> sony_slog3 55%; red_log3g10 -> arri_logc3 36%; dji_dlog -> dji_dlogm 36%; apple_log2 -> sony_slog3 50%; dji_dlog -> sony_slog3 27%; fuji_flog2c -> sony_slog3 50%
- **opus:full**: red_log3g10 -> sony_slog3 64%; fuji_flog2c -> sony_slog3 100%; arri_logc3 -> sony_slog3 100%; dji_dlog -> sony_slog3 45%; apple_log2 -> sony_slog3 83%; arri_logc4 -> sony_slog3 75%
- **opus:expert**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; arri_logc3 -> sony_slog3 60%; dji_dlog -> arri_logc3 27%; sony_slog3 -> canon_clog3 33%; fuji_flog2c -> apple_log 33%
- **sol:view**: red_log3g10 -> sony_slog3 36%; fuji_flog2c -> sony_slog3 67%; apple_log2 -> sony_slog3 50%; red_log3g10 -> undetermined 27%; bmd_film_gen5 -> undetermined 67%; arri_logc4 -> sony_slog3 50%
- **sol:full**: red_log3g10 -> undetermined 64%; sony_slog3 -> undetermined 67%; dji_dlog -> undetermined 36%; arri_logc3 -> undetermined 60%; apple_log2 -> apple_log 50%; bmd_film_gen5 -> undetermined 100%
- **sol:expert**: apple_log2 -> nikon_nlog 50%; red_log3g10 -> arri_logc4 27%; dji_dlog -> arri_logc3 27%; arri_logc3 -> fuji_flog2 40%; sony_slog3 -> canon_clog3 33%; canon_clog2 -> arri_logc4 50%

## Coverage of the agent runs

Expected = one `curve` call per clip and one `curve_absent` call per Log clip, per option order. Retried = needed a second attempt after an error; errors = still failed after the retries.

| system | transport | option orders (kept / run) | curve calls | curve_absent calls | duplicates | errors | unparsed | no answer | retried |
|---|---|---|---|---|---|---|---|---|---|
| opus:view | claude-code-cli | 1 / 2 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| opus:full | claude-code-cli | 1 / 2 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| opus:expert | claude-code-cli | 1 / 2 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| sol:view | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| sol:full | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 0 |
| sol:expert | codex-cli | 1 / 1 | 84 / 84 | 65 / 65 | 0 | 0 | 0 | 0 | 5 |

## Latency, tool use, tokens and cost per call (curve + curve_absent)

Median [quartiles] over calls. Latency is wall-clock per call (CLI start-up, model and tool time) over calls that needed one attempt and took at most 1500 s; *waits* counts single-attempt calls above that, whose clock includes a usage-cap pause. Tokens are session totals as each CLI reports them (input includes cached prompt tokens; output includes reasoning). Cost is the CLI's list-price estimate; the Codex CLI reports none.

| system | latency s | waits | tool calls | mean tool calls | max tool calls | input tokens (k) | cached share | output tokens | mean cost USD |
|---|---|---|---|---|---|---|---|---|---|
| opus:view | 15.7 [14.7, 16.7] | 0 | 3 [3, 3] | 3.0 | 3 | 9.9 [9.9, 9.9] | 0.38 | 979 [906, 1050] | 0.069 (n=149) |
| opus:full | 23.1 [19.6, 27.6] | 0 | 6 [5, 7] | 6.3 | 10 | 25.2 [23.3, 38.2] | 0.68 | 1492 [1236, 1852] | 0.118 (n=149) |
| opus:expert | 22.9 [20.8, 27.8] | 0 | 5 [5, 7] | 5.7 | 10 | 21.8 [20.0, 33.1] | 0.69 | 1278 [1112, 1633] | 0.098 (n=149) |
| sol:view | 68.6 [60.2, 76.2] | 2 | 3 [3, 3] | 3.0 | 3 | 93.2 [75.7, 94.9] | 0.78 | 2547 [2280, 2831] | not recorded |
| sol:full | 42.0 [37.4, 52.2] | 4 | 31 [26, 37] | 40.7 | 1100 | 120.2 [109.1, 130.7] | 0.75 | 1178 [1035, 1380] | not recorded |
| sol:expert | 45.5 [40.7, 57.8] | 0 | 29 [26, 34] | 30.5 | 59 | 113.7 [109.1, 129.8] | 0.72 | 1121 [980, 1317] | not recorded |

## Tool mix (mean calls per record)

- **opus:view**: view_frame 3.0
- **opus:full**: frame_stats 2.7, view_frame 1.6, candidate_check 1.0, find_patches 0.6, curve_table 0.3, sample_region 0.1, decode_region 0.0
- **opus:expert**: frame_stats 1.8, view_frame 1.2, specialist_model 1.0, candidate_check 1.0, find_patches 0.3, curve_table 0.3, sample_region 0.1
- **sol:view**: view_frame 3.0
- **sol:full**: decode_region 15.4, sample_region 12.1, view_frame 3.2, frame_stats 3.0, candidate_check 3.0, find_patches 3.0, curve_table 1.0
- **sol:expert**: decode_region 10.8, sample_region 5.6, view_frame 3.1, frame_stats 3.0, candidate_check 3.0, find_patches 3.0, specialist_model 1.0, curve_table 1.0
