# Paired tests on the test slice: bootstrap vs sign-flip permutation

265 Log clips, the same per-clip scores as `docs/stats/test.md`. Bootstrap p as reported there (CI inversion, 10 000 resamples); sign-flip p from 100000 random sign flips of the per-clip differences (two-sided, +1 corrected). Holm over the same 12 tests. Written by `scripts/permutation_check.py` from the recorded predictions; nothing was re-evaluated.

| a - b | diff | p (bootstrap) | p (sign-flip) | Holm (bootstrap) | Holm (sign-flip) |
|---|---|---|---|---|---|
| `opus:full - opus:view` | +0.062 | 0.0016 | 0.0025 | 0.0144 | 0.0202 |
| `opus:expert - opus:full` | +0.064 | 0.0270 | 0.0317 | 0.1350 | 0.1587 |
| `opus:expert - opus:view` | +0.126 | 0.0001 | < 0.0001 | 0.0012 | 0.0001 |
| `opus:expert - specialist:seeds` | +0.060 | 0.0004 | 0.0011 | 0.0040 | 0.0107 |
| `opus:expert - specialist:camera_both` | +0.072 | 0.0002 | < 0.0001 | 0.0022 | 0.0007 |
| `specialist:seeds - formula:formula` | +0.083 | 0.0016 | 0.0017 | 0.0144 | 0.0157 |
| `opus:view - formula:formula` | +0.017 | 0.5248 | 0.5498 | 1.0000 | 1.0000 |
| `specialist:seeds - opus:view` | +0.066 | 0.0198 | 0.0200 | 0.1188 | 0.1198 |
| `specialist:seeds - opus:full` | +0.004 | 0.9054 | 0.9172 | 1.0000 | 1.0000 |
| `sol:expert - sol:full` | +0.072 | 0.0138 | 0.0139 | 0.0966 | 0.0971 |
| `sol:full - opus:full` | -0.015 | 0.5498 | 0.5715 | 1.0000 | 1.0000 |
| `sol:expert - opus:expert` | -0.008 | 0.7206 | 0.7621 | 1.0000 | 1.0000 |
