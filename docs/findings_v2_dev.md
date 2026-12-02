# Findings: specialist v2 on the dev slice (part 1)

Status: selection rule fixed, variants not yet trained. This section was written and committed before any v2
model existed; the results are added below it once the runs finish.

## Selection rule (fixed before training)

Implemented in `scripts/v2_dev.py` (module docstring):

- `composite` = mean of four Log accuracies: real_dev clean, synth_scene, reencode, and real_dev re-delivered
  (mean of JPEG q70 and H.264 CRF 30, the `scripts/robustness.py` degradations).
- Eligible: real_dev Log accuracy, real_dev not-Log recall and synth_scene not-Log recall each at least the v1
  five-seed minimum.
- Beats v1: eligible and composite above the v1 five-seed maximum. Final config = the eligible variant with the
  highest composite above that maximum, else "none" (keep v1).
- Fourth training slot: the combination of the single changes whose composite is at least the v1 seed minimum,
  if there are at least two; otherwise unused.
