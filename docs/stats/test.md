# CameraLogBench real test: statistics

265 Log clips, 58 not-Log (graded) clips. Scores are per clip (mean over option-order rotations or seeds); 95 % CIs from 10000 clip-bootstrap resamples.

## Accuracy on Log clips

| system | acc | top-2 | right brand | macro recall | not-Log recall | Log called not-Log | errors |
|---|---|---|---|---|---|---|---|
| formula:formula | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.177 [0.132, 0.226] | 0.090 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0 |
| specialist:camera_both | 0.158 [0.117, 0.204] | 0.253 [0.200, 0.309] | 0.219 [0.170, 0.272] | 0.161 | 0.948 [0.879, 1.000] | 0.102 [0.068, 0.140] | 0 |
| specialist:camera_both_s1 | 0.166 [0.125, 0.211] | 0.275 [0.223, 0.332] | 0.215 [0.166, 0.264] | 0.164 | 0.983 [0.948, 1.000] | 0.158 [0.113, 0.204] | 0 |
| specialist:camera_both_s2 | 0.185 [0.140, 0.234] | 0.283 [0.230, 0.340] | 0.242 [0.192, 0.294] | 0.183 | 0.983 [0.948, 1.000] | 0.087 [0.053, 0.121] | 0 |
| specialist:seeds | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.225 [0.184, 0.269] | 0.169 | 0.971 [0.925, 1.000] | 0.116 [0.084, 0.148] | 0 |
| opus:view | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.187 [0.142, 0.232] | 0.071 | 0.698 [0.586, 0.810] | 0.004 [0.000, 0.011] | 0 |
| opus:full | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.264 [0.217, 0.315] | 0.152 | 0.534 [0.414, 0.647] | 0.004 [0.000, 0.009] | 0 |
| opus:expert | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.338 [0.283, 0.392] | 0.197 | 0.922 [0.845, 0.983] | 0.009 [0.002, 0.021] | 0 |

## Paired differences in Log accuracy (same clips)

p = two-sided paired bootstrap p (floored at 1/10000); p (Holm) = Holm-Bonferroni adjusted over all 9 tests in this table.

| a - b | diff | 95 % CI | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|---|
| opus:full - opus:view | +0.062 | [+0.025, +0.102] | 0.0016 | 0.0096 | 40 / 19 |
| opus:expert - opus:full | +0.064 | [+0.008, +0.121] | 0.0270 | 0.0810 | 50 / 33 |
| opus:expert - opus:view | +0.126 | [+0.070, +0.181] | 0.0001 | 0.0009 | 58 / 24 |
| opus:expert - specialist:seeds | +0.060 | [+0.025, +0.097] | 0.0004 | 0.0028 | 44 / 29 |
| opus:expert - specialist:camera_both | +0.072 | [+0.038, +0.108] | 0.0002 | 0.0016 | 33 / 5 |
| specialist:seeds - formula:formula | +0.083 | [+0.031, +0.135] | 0.0016 | 0.0096 | 60 / 21 |
| opus:view - formula:formula | +0.017 | [-0.030, +0.066] | 0.5248 | 1.0000 | 35 / 23 |
| specialist:seeds - opus:view | +0.066 | [+0.013, +0.119] | 0.0198 | 0.0792 | 68 / 34 |
| specialist:seeds - opus:full | +0.004 | [-0.056, +0.062] | 0.9054 | 1.0000 | 63 / 56 |

## Abstention probe (true curve removed; correct answer = undetermined)

| system | abstain | chose not-Log | most common answers |
|---|---|---|---|
| opus:view | 0.000 | 0.002 | sony_slog3 251, dji_dlogm 159, arri_logc3 89 |
| opus:full | 0.000 | 0.004 | sony_slog3 258, dji_dlogm 72, arri_logc3 61 |
| opus:expert | 0.000 | 0.015 | nikon_nlog 81, fuji_flog2 51, dji_dlogm 49 |

## Prediction bias and stability on Log clips

| system | most common answers | top share | entropy (bits) | distinct | same answer across orders |
|---|---|---|---|---|---|
| formula:formula | dji_dlogm 49, canon_clog3 44, arri_logc4 44 | 0.18 | 3.30 | 14 | - |
| specialist:camera_both | nikon_nlog 37, red_log3g10 37, not_log 27 | 0.14 | 3.62 | 15 | - |
| specialist:camera_both_s1 | red_log3g10 45, not_log 42, arri_logc4 39 | 0.17 | 3.40 | 15 | - |
| specialist:camera_both_s2 | red_log3g10 43, nikon_nlog 36, canon_clog3 26 | 0.16 | 3.62 | 15 | - |
| specialist:seeds | red_log3g10 125, nikon_nlog 103, not_log 92 | 0.16 | 3.58 | 15 | 0.53 |
| opus:view | sony_slog3 239, dji_dlogm 135, arri_logc3 101 | 0.45 | 2.01 | 10 | 0.71 |
| opus:full | sony_slog3 272, apple_log 68, arri_logc3 47 | 0.51 | 2.41 | 12 | 0.65 |
| opus:expert | nikon_nlog 73, red_log3g10 68, arri_logc3 53 | 0.14 | 3.75 | 16 | 0.84 |

## opus:expert vs the specialist it was offered

Agrees on 69% of 530 Log calls (accuracy when agreeing 0.204). Of 162 disagreements: the LLM was right 47, the specialist was right 9, both wrong 106.

## Recall per gold curve

| gold | formula:formula | specialist:camera_both | specialist:camera_both_s1 | specialist:camera_both_s2 | specialist:seeds | opus:view | opus:full | opus:expert |
|---|---|---|---|---|---|---|---|---|
| apple_log | 0.33 | 0.11 | 0.00 | 0.11 | 0.07 | 0.06 | 0.56 | 0.17 |
| apple_log2 | 0.17 | 0.08 | 0.12 | 0.08 | 0.10 | 0.00 | 0.00 | 0.10 |
| arri_logc3 | 0.05 | 0.20 | 0.30 | 0.35 | 0.28 | 0.07 | 0.05 | 0.33 |
| arri_logc4 | 0.06 | 0.06 | 0.33 | 0.06 | 0.15 | 0.00 | 0.03 | 0.03 |
| bmd_film_gen5 | 0.00 | 0.23 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 | 0.08 |
| canon_clog2 | 0.00 | 0.06 | 0.00 | 0.12 | 0.06 | 0.00 | 0.00 | 0.06 |
| canon_clog3 | 0.24 | 0.41 | 0.35 | 0.65 | 0.47 | 0.00 | 0.26 | 0.47 |
| dji_dlog | 0.09 | 0.02 | 0.00 | 0.05 | 0.02 | 0.29 | 0.35 | 0.37 |
| fuji_flog2c | 0.00 | 0.04 | 0.04 | 0.04 | 0.04 | 0.00 | 0.00 | 0.04 |
| kine_log3 | 0.00 | 0.00 | 0.25 | 0.00 | 0.08 | 0.00 | 0.00 | 0.00 |
| nikon_nlog | 0.10 | 0.50 | 0.30 | 0.50 | 0.43 | 0.00 | 0.00 | 0.40 |
| not_log | 0.00 | 0.95 | 0.98 | 0.98 | 0.97 | 0.70 | 0.53 | 0.92 |
| red_log3g10 | 0.10 | 0.38 | 0.43 | 0.38 | 0.40 | 0.06 | 0.02 | 0.37 |
| sony_slog3 | 0.04 | 0.00 | 0.00 | 0.04 | 0.01 | 0.44 | 0.71 | 0.15 |

## Most frequent confusions (Log clips; share of that gold curve's calls)

- **formula:formula**: red_log3g10 -> arri_logc4 45%; dji_dlog -> dji_dlogm 21%; fuji_flog2c -> dji_dlogm 32%; apple_log2 -> apple_log 29%; arri_logc4 -> canon_clog3 33%; dji_dlog -> apple_log2 14%
- **specialist:camera_both**: fuji_flog2c -> nikon_nlog 32%; dji_dlog -> bmd_film_gen5 19%; dji_dlog -> not_log 16%; canon_clog3 -> nikon_nlog 35%; dji_dlog -> arri_logc4 14%; fuji_flog2c -> fuji_flog2 24%
- **specialist:camera_both_s1**: dji_dlog -> arri_logc4 19%; dji_dlog -> not_log 19%; red_log3g10 -> not_log 19%; fuji_flog2c -> nikon_nlog 28%; fuji_flog2c -> fuji_flog2 28%; sony_slog3 -> arri_logc3 29%
- **specialist:camera_both_s2**: fuji_flog2c -> nikon_nlog 32%; dji_dlog -> bmd_film_gen5 19%; canon_clog3 -> nikon_nlog 35%; dji_dlog -> arri_logc3 14%; dji_dlog -> not_log 14%; apple_log2 -> nikon_nlog 25%
- **specialist:seeds**: fuji_flog2c -> nikon_nlog 31%; dji_dlog -> bmd_film_gen5 17%; dji_dlog -> not_log 16%; dji_dlog -> arri_logc4 14%; fuji_flog2c -> fuji_flog2 24%; canon_clog3 -> nikon_nlog 33%
- **opus:view**: dji_dlog -> dji_dlogm 51%; red_log3g10 -> sony_slog3 48%; red_log3g10 -> arri_logc3 45%; arri_logc4 -> sony_slog3 75%; canon_clog2 -> sony_slog3 81%; fuji_flog2c -> sony_slog3 50%
- **opus:full**: red_log3g10 -> sony_slog3 49%; arri_logc3 -> sony_slog3 85%; fuji_flog2c -> sony_slog3 68%; dji_dlog -> dji_dlogm 36%; arri_logc4 -> sony_slog3 69%; apple_log2 -> sony_slog3 52%
- **opus:expert**: dji_dlog -> dji_dlogm 26%; fuji_flog2c -> nikon_nlog 34%; red_log3g10 -> arri_logc3 17%; bmd_film_gen5 -> arri_logc4 46%; canon_clog3 -> nikon_nlog 35%; apple_log2 -> apple_log 25%
