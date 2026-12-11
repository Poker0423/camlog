Recall per gold curve on the test slice (descriptive: several curves have few clips). Rows sorted by number of clips. Last column: the most frequent wrong answer of Opus with tools on that curve, among its eight most frequent confusions. Source: `docs/stats/test.json`.

| gold curve | clips | specialist (3 seeds) | Opus frames | Opus tools | Opus tools + spec. | Sol tools + spec. | Opus tools: top confusion |
|---|---|---|---|---|---|---|---|
| `dji_dlog` | 43 | 0.02 | 0.29 | 0.35 | 0.37 | 0.44 | `dji_dlogm` 36% |
| `red_log3g10` | 42 | 0.40 | 0.06 | 0.02 | 0.37 | 0.36 | `sony_slog3` 49% |
| `fuji_flog2c` | 25 | 0.04 | 0.00 | 0.00 | 0.04 | 0.04 | `sony_slog3` 68% |
| `apple_log2` | 24 | 0.10 | 0.00 | 0.00 | 0.10 | 0.04 | `sony_slog3` 52% |
| `sony_slog3` | 24 | 0.01 | 0.44 | 0.71 | 0.15 | 0.12 | - |
| `arri_logc3` | 20 | 0.28 | 0.07 | 0.05 | 0.33 | 0.20 | `sony_slog3` 85% |
| `arri_logc4` | 18 | 0.15 | 0.00 | 0.03 | 0.03 | 0.00 | `sony_slog3` 69% |
| `canon_clog3` | 17 | 0.47 | 0.00 | 0.26 | 0.47 | 0.41 | - |
| `canon_clog2` | 16 | 0.06 | 0.00 | 0.00 | 0.06 | 0.06 | `sony_slog3` 75% |
| `bmd_film_gen5` | 13 | 0.08 | 0.00 | 0.00 | 0.08 | 0.15 | - |
| `nikon_nlog` | 10 | 0.43 | 0.00 | 0.00 | 0.40 | 0.50 | - |
| `apple_log` | 9 | 0.07 | 0.06 | 0.56 | 0.17 | 0.11 | - |
| `kine_log3` | 4 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| `not_log` | 58 | 0.97 | 0.70 | 0.53 | 0.92 | 0.98 | - |
