# CameraLogBench real test: statistics (LLM arms: option order 0 only)

265 Log clips, 58 not-Log (graded) clips. Scores are per clip (mean over option-order rotations or seeds); 95 % CIs from 10000 clip-bootstrap resamples.

## Accuracy on Log clips

| system | acc | top-2 | right brand | macro recall | not-Log recall | Log called not-Log | errors |
|---|---|---|---|---|---|---|---|
| formula:formula | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.177 [0.132, 0.226] | 0.090 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0 |
| specialist:camera_both | 0.158 [0.117, 0.204] | 0.253 [0.200, 0.309] | 0.219 [0.170, 0.272] | 0.161 | 0.948 [0.879, 1.000] | 0.102 [0.068, 0.140] | 0 |
| specialist:camera_both_s1 | 0.166 [0.125, 0.211] | 0.275 [0.223, 0.332] | 0.215 [0.166, 0.264] | 0.164 | 0.983 [0.948, 1.000] | 0.158 [0.113, 0.204] | 0 |
| specialist:camera_both_s2 | 0.185 [0.140, 0.234] | 0.283 [0.230, 0.340] | 0.242 [0.192, 0.294] | 0.183 | 0.983 [0.948, 1.000] | 0.087 [0.053, 0.121] | 0 |
| specialist:seeds | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.225 [0.184, 0.269] | 0.169 | 0.971 [0.925, 1.000] | 0.116 [0.084, 0.148] | 0 |
| opus:view | 0.098 [0.064, 0.136] | 0.264 [0.211, 0.317] | 0.196 [0.151, 0.245] | 0.067 | 0.724 [0.603, 0.828] | 0.004 [0.000, 0.011] | 0 |
| opus:full | 0.162 [0.121, 0.208] | 0.336 [0.279, 0.392] | 0.272 [0.219, 0.325] | 0.150 | 0.603 [0.483, 0.724] | 0.004 [0.000, 0.011] | 0 |
| opus:expert | 0.211 [0.166, 0.264] | 0.396 [0.340, 0.457] | 0.328 [0.272, 0.385] | 0.181 | 0.914 [0.828, 0.983] | 0.015 [0.004, 0.030] | 0 |
| sol:view | 0.238 [0.189, 0.291] | 0.351 [0.294, 0.408] | 0.245 [0.192, 0.298] | 0.171 | 0.983 [0.948, 1.000] | 0.000 [0.000, 0.000] | 0 |
| sol:full | 0.151 [0.109, 0.196] | 0.340 [0.283, 0.396] | 0.185 [0.140, 0.234] | 0.100 | 0.948 [0.879, 1.000] | 0.004 [0.000, 0.011] | 0 |
| sol:expert | 0.223 [0.174, 0.275] | 0.358 [0.302, 0.419] | 0.279 [0.226, 0.336] | 0.188 | 0.983 [0.948, 1.000] | 0.042 [0.019, 0.068] | 0 |

## Paired differences in Log accuracy (same clips)

p = two-sided paired bootstrap p (floored at 1/10000); p (Holm) = Holm-Bonferroni adjusted over all 15 tests in this table.

| a - b | diff | 95 % CI | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|---|
| opus:full - opus:view | +0.064 | [+0.019, +0.113] | 0.0114 | 0.1100 | 30 / 13 |
| opus:expert - opus:full | +0.049 | [-0.015, +0.113] | 0.1440 | 0.8640 | 43 / 30 |
| opus:expert - opus:view | +0.113 | [+0.053, +0.174] | 0.0006 | 0.0078 | 48 / 18 |
| opus:expert - specialist:seeds | +0.042 | [+0.006, +0.079] | 0.0160 | 0.1120 | 32 / 28 |
| opus:expert - specialist:camera_both | +0.053 | [+0.019, +0.091] | 0.0036 | 0.0396 | 19 / 5 |
| specialist:seeds - formula:formula | +0.083 | [+0.031, +0.135] | 0.0016 | 0.0192 | 60 / 21 |
| opus:view - formula:formula | +0.011 | [-0.038, +0.064] | 0.7324 | 1.0000 | 26 / 23 |
| specialist:seeds - opus:view | +0.072 | [+0.016, +0.125] | 0.0110 | 0.1100 | 65 / 24 |
| specialist:seeds - opus:full | +0.008 | [-0.055, +0.069] | 0.8310 | 1.0000 | 62 / 41 |
| sol:full - sol:view | -0.087 | [-0.125, -0.053] | 0.0001 | 0.0015 | 2 / 25 |
| sol:expert - sol:full | +0.072 | [+0.015, +0.128] | 0.0134 | 0.1100 | 37 / 18 |
| sol:expert - sol:view | -0.015 | [-0.075, +0.045] | 0.6860 | 1.0000 | 34 / 38 |
| sol:view - opus:view | +0.140 | [+0.087, +0.196] | 0.0001 | 0.0015 | 49 / 12 |
| sol:full - opus:full | -0.011 | [-0.064, +0.042] | 0.7206 | 1.0000 | 24 / 27 |
| sol:expert - opus:expert | +0.011 | [-0.026, +0.049] | 0.6266 | 1.0000 | 15 / 12 |

## Abstention probe (true curve removed; correct answer = undetermined)

| system | abstain | chose not-Log | most common answers |
|---|---|---|---|
| opus:view | 0.000 | 0.000 | sony_slog3 119, dji_dlogm 82, arri_logc3 51 |
| opus:full | 0.000 | 0.004 | sony_slog3 132, dji_dlogm 36, arri_logc3 31 |
| opus:expert | 0.000 | 0.015 | nikon_nlog 39, dji_dlogm 28, fuji_flog2 25 |
| sol:view | 0.264 | 0.000 | undetermined 70, sony_slog3 64, dji_dlogm 35 |
| sol:full | 0.434 | 0.004 | undetermined 115, sony_slog3 34, dji_dlogm 27 |
| sol:expert | 0.121 | 0.034 | nikon_nlog 35, undetermined 32, fuji_flog2 27 |

## Prediction bias and stability on Log clips

| system | most common answers | top share | entropy (bits) | distinct | same answer across orders |
|---|---|---|---|---|---|
| formula:formula | dji_dlogm 49, canon_clog3 44, arri_logc4 44 | 0.18 | 3.30 | 14 | - |
| specialist:camera_both | nikon_nlog 37, red_log3g10 37, not_log 27 | 0.14 | 3.62 | 15 | - |
| specialist:camera_both_s1 | red_log3g10 45, not_log 42, arri_logc4 39 | 0.17 | 3.40 | 15 | - |
| specialist:camera_both_s2 | red_log3g10 43, nikon_nlog 36, canon_clog3 26 | 0.16 | 3.62 | 15 | - |
| specialist:seeds | red_log3g10 125, nikon_nlog 103, not_log 92 | 0.16 | 3.58 | 15 | 0.53 |
| opus:view | sony_slog3 103, dji_dlogm 88, arri_logc3 54 | 0.39 | 1.92 | 7 | - |
| opus:full | sony_slog3 144, apple_log 29, arri_logc3 24 | 0.54 | 2.27 | 11 | - |
| opus:expert | nikon_nlog 35, red_log3g10 33, arri_logc3 28 | 0.13 | 3.76 | 16 | - |
| sol:view | sony_slog3 72, undetermined 69, dji_dlog 45 | 0.27 | 2.76 | 12 | - |
| sol:full | undetermined 119, sony_slog3 36, dji_dlog 35 | 0.45 | 2.57 | 12 | - |
| sol:expert | nikon_nlog 40, red_log3g10 35, canon_clog3 25 | 0.15 | 3.68 | 16 | - |

## Prior and abstention on Log clips (the true curve is offered)

Share of Log clips answered `sony_slog3` (gold share 0.091) and `undetermined`, with 95 % clip-bootstrap CIs.

| system | answers sony_slog3 | answers undetermined |
|---|---|---|
| formula:formula | 0.049 [0.026, 0.079] | 0.000 [0.000, 0.000] |
| specialist:camera_both | 0.023 [0.008, 0.042] | 0.000 [0.000, 0.000] |
| specialist:camera_both_s1 | 0.015 [0.004, 0.030] | 0.000 [0.000, 0.000] |
| specialist:camera_both_s2 | 0.023 [0.008, 0.042] | 0.000 [0.000, 0.000] |
| specialist:seeds | 0.020 [0.009, 0.034] | 0.000 [0.000, 0.000] |
| opus:view | 0.389 [0.328, 0.449] | 0.000 [0.000, 0.000] |
| opus:full | 0.543 [0.483, 0.604] | 0.000 [0.000, 0.000] |
| opus:expert | 0.075 [0.045, 0.109] | 0.000 [0.000, 0.000] |
| sol:view | 0.272 [0.219, 0.325] | 0.260 [0.208, 0.313] |
| sol:full | 0.136 [0.098, 0.177] | 0.449 [0.389, 0.509] |
| sol:expert | 0.038 [0.015, 0.060] | 0.000 [0.000, 0.000] |

## Agreement between models (same arm, same Log question and option order)

| a ~ b | Log questions | same answer | acc when same | both right | only a right | only b right | both wrong |
|---|---|---|---|---|---|---|---|
| sol:view ~ opus:view | 265 | 0.208 | 0.255 | 14 | 49 | 12 | 190 |
| sol:full ~ opus:full | 265 | 0.211 | 0.286 | 16 | 24 | 27 | 198 |
| sol:expert ~ opus:expert | 265 | 0.743 | 0.223 | 44 | 15 | 12 | 194 |

## opus:expert vs the specialist it was offered

Agrees on 69% of 265 Log calls (accuracy when agreeing 0.202). Of 82 disagreements: the LLM was right 19, the specialist was right 5, both wrong 58.

## sol:expert vs the specialist it was offered

Agrees on 82% of 265 Log calls (accuracy when agreeing 0.175). Of 48 disagreements: the LLM was right 21, the specialist was right 4, both wrong 23.

## Recall per gold curve

| gold | formula:formula | specialist:camera_both | specialist:camera_both_s1 | specialist:camera_both_s2 | specialist:seeds | opus:view | opus:full | opus:expert | sol:view | sol:full | sol:expert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| apple_log | 0.33 | 0.11 | 0.00 | 0.11 | 0.07 | 0.00 | 0.56 | 0.11 | 0.11 | 0.11 | 0.11 |
| apple_log2 | 0.17 | 0.08 | 0.12 | 0.08 | 0.10 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 | 0.04 |
| arri_logc3 | 0.05 | 0.20 | 0.30 | 0.35 | 0.28 | 0.15 | 0.00 | 0.30 | 0.20 | 0.05 | 0.20 |
| arri_logc4 | 0.06 | 0.06 | 0.33 | 0.06 | 0.15 | 0.00 | 0.06 | 0.00 | 0.17 | 0.00 | 0.00 |
| bmd_film_gen5 | 0.00 | 0.23 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 | 0.15 |
| canon_clog2 | 0.00 | 0.06 | 0.00 | 0.12 | 0.06 | 0.00 | 0.00 | 0.06 | 0.00 | 0.00 | 0.06 |
| canon_clog3 | 0.24 | 0.41 | 0.35 | 0.65 | 0.47 | 0.00 | 0.24 | 0.47 | 0.12 | 0.00 | 0.41 |
| dji_dlog | 0.09 | 0.02 | 0.00 | 0.05 | 0.02 | 0.21 | 0.30 | 0.30 | 0.81 | 0.63 | 0.44 |
| fuji_flog2c | 0.00 | 0.04 | 0.04 | 0.04 | 0.04 | 0.00 | 0.00 | 0.04 | 0.00 | 0.00 | 0.04 |
| kine_log3 | 0.00 | 0.00 | 0.25 | 0.00 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| nikon_nlog | 0.10 | 0.50 | 0.30 | 0.50 | 0.43 | 0.00 | 0.00 | 0.40 | 0.10 | 0.10 | 0.50 |
| not_log | 0.00 | 0.95 | 0.98 | 0.98 | 0.97 | 0.72 | 0.60 | 0.91 | 0.98 | 0.95 | 0.98 |
| red_log3g10 | 0.10 | 0.38 | 0.43 | 0.38 | 0.40 | 0.10 | 0.05 | 0.38 | 0.00 | 0.00 | 0.36 |
| sony_slog3 | 0.04 | 0.00 | 0.00 | 0.04 | 0.01 | 0.42 | 0.75 | 0.12 | 0.71 | 0.42 | 0.12 |

## Most frequent confusions (Log clips; share of that gold curve's calls)

- **formula:formula**: red_log3g10 -> arri_logc4 45%; dji_dlog -> dji_dlogm 21%; fuji_flog2c -> dji_dlogm 32%; apple_log2 -> apple_log 29%; arri_logc4 -> canon_clog3 33%; dji_dlog -> apple_log2 14%
- **specialist:camera_both**: fuji_flog2c -> nikon_nlog 32%; dji_dlog -> bmd_film_gen5 19%; dji_dlog -> not_log 16%; canon_clog3 -> nikon_nlog 35%; dji_dlog -> arri_logc4 14%; fuji_flog2c -> fuji_flog2 24%
- **specialist:camera_both_s1**: dji_dlog -> arri_logc4 19%; dji_dlog -> not_log 19%; red_log3g10 -> not_log 19%; fuji_flog2c -> nikon_nlog 28%; fuji_flog2c -> fuji_flog2 28%; sony_slog3 -> arri_logc3 29%
- **specialist:camera_both_s2**: fuji_flog2c -> nikon_nlog 32%; dji_dlog -> bmd_film_gen5 19%; canon_clog3 -> nikon_nlog 35%; dji_dlog -> arri_logc3 14%; dji_dlog -> not_log 14%; apple_log2 -> nikon_nlog 25%
- **specialist:seeds**: fuji_flog2c -> nikon_nlog 31%; dji_dlog -> bmd_film_gen5 17%; dji_dlog -> not_log 16%; dji_dlog -> arri_logc4 14%; fuji_flog2c -> fuji_flog2 24%; canon_clog3 -> nikon_nlog 33%
- **opus:view**: dji_dlog -> dji_dlogm 60%; red_log3g10 -> arri_logc3 48%; red_log3g10 -> sony_slog3 40%; apple_log2 -> dji_dlogm 62%; fuji_flog2c -> dji_dlogm 56%; arri_logc4 -> sony_slog3 72%
- **opus:full**: arri_logc3 -> sony_slog3 95%; fuji_flog2c -> sony_slog3 76%; red_log3g10 -> sony_slog3 45%; dji_dlog -> dji_dlogm 42%; apple_log2 -> sony_slog3 58%; red_log3g10 -> arri_logc3 29%
- **opus:expert**: dji_dlog -> dji_dlogm 33%; fuji_flog2c -> nikon_nlog 32%; red_log3g10 -> arri_logc3 17%; bmd_film_gen5 -> arri_logc4 46%; canon_clog3 -> nikon_nlog 35%; apple_log2 -> apple_log 25%
- **sol:view**: red_log3g10 -> undetermined 43%; fuji_flog2c -> sony_slog3 56%; red_log3g10 -> arri_logc4 31%; bmd_film_gen5 -> undetermined 69%; canon_clog3 -> nikon_nlog 47%; arri_logc4 -> sony_slog3 44%
- **sol:full**: red_log3g10 -> undetermined 48%; apple_log2 -> undetermined 58%; arri_logc3 -> undetermined 65%; red_log3g10 -> arri_logc4 29%; arri_logc4 -> undetermined 56%; sony_slog3 -> undetermined 42%
- **sol:expert**: fuji_flog2c -> nikon_nlog 36%; canon_clog3 -> nikon_nlog 35%; fuji_flog2c -> fuji_flog2 24%; red_log3g10 -> bmd_film_gen5 14%; bmd_film_gen5 -> arri_logc4 38%; dji_dlog -> bmd_film_gen5 12%
