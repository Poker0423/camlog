# Findings: specialist v2, part 2 (test slice)

**Outcome: no v2 test-slice evaluation was run, because part 1 selected no config.** The specialist stays v1
(`camera_both`, `_s1`, `_s2`) and v1 remains the default checkpoint.

## Why nothing was run

Part 2 was conditional on [the preregistration](preregistration_v2.md), which was committed at the end of part 1
before any v2 test number existed. Its decision is **final config = none**: under the selection rule fixed before
training (`scripts/v2_dev.py`, commit `ae7aeb4`), every variant scored below the minimum of the v1 five-seed band
on the composite dev score (0.191<!-- num:v2_band_comp_min --> to 0.220<!-- num:v2_band_comp_max -->):

| variant | composite (dev + synthetic) |
|---|---|
| `v2_codec` | 0.175<!-- num:v2_codec_comp --> |
| `v2_optics` | 0.165<!-- num:v2_optics_comp --> |
| `v2_graded` | 0.170<!-- num:v2_graded_comp --> |

The machine-readable decision is `"selected": "none"` in `docs/stats/v2_dev.json`; the evidence is in
[findings_v2_dev.md](findings_v2_dev.md) and [tables/v2_dev.md](tables/v2_dev.md).

The preregistration's protocol (seeds 0-2 of the selected config, one eval-only pass on `real_test` per seed,
paired clip-bootstrap comparison against the v1 seeds) therefore has no config to apply to. Following it:

- **No seeds 1 and 2 were trained** for any v2 variant. Training them would only spend GPU time on configs the
  rule already rejected.
- **Test-slice evaluations run in part 2: zero, for every v2 run.** No `preds_real_test.jsonl` exists under
  `runs/model/v2_codec`, `v2_optics` or `v2_graded` (checked on 2026-12-02); `camlog.train` was not invoked on
  `real_test` with any v2 checkpoint.
- **No paired v2-vs-v1 comparison exists**, so `docs/stats/test.json` and the generated test tables are unchanged.
  The v1 headline stays as recorded in [findings_test.md](findings_test.md): 3-seed Log accuracy
  0.170<!-- num:acc_specialist -->, not-Log recall 0.97<!-- num:notlog_recall_specialist -->.

In particular, the codec variant's better scores on re-encoded dev frames were not part of the selection rule and
do not justify a test run after the fact. They are a hypothesis for a future dev round
([TODO](TODO.md)), which would need its own preregistered selection rule before training.

## What this means for the project

A v2 round of synthetic-data changes (codec, optics, graded negatives) was tried and did not beat v1 on dev. The
test slice was kept untouched by it, so the v1 test numbers remain a single, unrepeated evaluation.
