# Preregistration: specialist v2, part 2 (test-slice evaluation)

Written on 2026-12-02, at the end of part 1 and before any v2 test-slice number exists. No v2 checkpoint has
been evaluated on `real_test`: `runs/model/v2_*` hold no `preds_real_test.jsonl`, and none of the part 1 commands
received a test-slice file (see [findings_v2_dev.md](findings_v2_dev.md), "The test slice was not used").
The v1 test numbers quoted below were recorded earlier, by the single evaluation of the frozen v1 checkpoints.

## Decision: final config = none (keep v1)

Selection used the rule that was committed before training (`scripts/v2_dev.py`, commit `ae7aeb4`). A variant
had to stay inside the v1 five-seed band on the guard metrics and score above the band's maximum on the composite
dev score (Log accuracy averaged over real_dev, synth_scene, reencode and re-delivered real_dev).

| variant | flags | composite | v1 five-seed band | eligible |
|---|---|---|---|---|
| `v2_codec` | `--codec-aug 0.5` | 0.175<!-- num:v2_codec_comp --> | 0.191<!-- num:v2_band_comp_min --> to 0.220<!-- num:v2_band_comp_max --> | no (real_dev accuracy 0.092<!-- num:v2_codec_dev -->, below the v1 minimum) |
| `v2_optics` | `--optics-aug 0.5` | 0.165<!-- num:v2_optics_comp --> | same | no (real_dev accuracy, not-Log recall) |
| `v2_graded` | `--graded-negatives 0.5` | 0.170<!-- num:v2_graded_comp --> | same | no (real_dev accuracy) |

All three are below the band's minimum, so the rule gives **none**. The full evidence is in
[tables/v2_dev.md](tables/v2_dev.md) and `stats/v2_dev.json`.

## What part 2 runs

**No test-slice evaluation.** No v2 config was selected, so there is nothing to evaluate:

- No v2 checkpoint (`v2_codec`, `v2_optics`, `v2_graded`, or any new seed of them) is run on `real_test`. That
  includes the codec model's better scores on re-encoded dev frames (finding 3), which were not part of the
  selection rule.
- The specialist stays v1 (`camera_both`, `_s1`, `_s2`). Its test results ([findings_test.md](findings_test.md):
  3-seed Log accuracy 0.170<!-- num:acc_specialist -->, not-Log recall 0.97<!-- num:notlog_recall_specialist -->) remain the headline and are not re-run.
- Part 2 reduces to recording this outcome (README, report, model card: "a v2 data round was tried and did not
  beat v1 on dev").

## Protocol for a future v2 candidate (not triggered by this round)

If a later dev round selects a config, its test-slice evaluation follows this protocol. The new round must
commit its own selection rule before training and must not consult any test number.

1. **Config.** Exactly the selected flags, otherwise the frozen v1 recipe: camera arm, both branches, 20 000
   steps, batch 192, the same training crops. Seeds 0, 1 and 2. Seed 0 is the dev-round checkpoint, unchanged.
   Seeds 1 and 2 are trained with the same command and only `--seed` changed. No checkpoint selection between
   seeds.
2. **One evaluation.** `python -m camlog.train --eval-only --out runs/model/<run> --eval
   real_test=<splits>/real_test.jsonl` for each of the three checkpoints, on the GPU with bf16 autocast (as for
   v1), in one sitting. A run may only be repeated after a crash, and the repeat must give the same answers.
3. **Primary metric.** Log accuracy on the 265 real_test Log clips: per clip, the mean correctness over the three
   seeds, then the mean over clips. The 95 % CI comes from 10 000 clip-bootstrap resamples (`camlog.analysis`).
4. **Primary comparison.** The paired difference v2 minus v1 on the same clips. v1 is the per-clip mean over
   `camera_both`, `_s1` and `_s2` (recorded `preds_real_test.jsonl`, 3-seed mean 0.170<!-- num:acc_specialist -->). It uses
   `camlog.analysis.paired` (10 000 resamples) and reports the difference, 95 % CI, two-sided p and the counts of
   clips better and worse.
5. **What counts as an improvement.** Both must hold:
   - the difference is positive and its 95 % CI excludes 0;
   - not-Log recall on the 58 graded not-Log clips (3-seed mean) is at most 0.05 below v1's.

   A positive difference whose CI includes 0 is reported as "no demonstrated improvement", and v1 stays the
   default. A failed recall guard is reported as a trade-off, not an improvement.
6. **Secondary, descriptive only (no claims).** Macro accuracy, top-2, the share of Log clips answered "not Log",
   per-curve recall, and each seed's accuracy placed against the v1 five-seed range (0.143<!-- num:spread_test_acc_min --> to 0.196<!-- num:spread_test_acc_max -->).
7. **Reporting.** All of the above, whatever the outcome, in a generated `docs/findings_v2_test.md`, with the
   commands and the commit that ran them.
