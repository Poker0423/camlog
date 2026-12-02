# Findings: specialist v2 on the dev slice (part 1)

Can the synthetic training data be changed so that the specialist fails less often on real footage? Three
changes, each aimed at a failure documented in [robustness](findings_robustness.md),
[error analysis](error_analysis.md) and [ablations](findings_ablations.md), were trained once each (seed 0) and
compared with the five v1 seeds on the dev slice and the benchmark's synthetic sets.

**Outcome: none of the three beats v1, so the final config is "none" and v1 stays the specialist.** Every variant
scores below even the weakest v1 seed on the selection score, which was fixed before training. The codec change
does make the model much less sensitive to re-encoding, but it loses accuracy on clean frames.

| script | table | statistics |
|---|---|---|
| `scripts/v2_dev.py` (`make v2-dev`) | [tables/v2_dev.md](tables/v2_dev.md) | `stats/v2_dev.json` |

Every number below comes from `stats/v2_dev.json` and carries a number marker checked by
`tests/test_docs_numbers.py`. Variants were trained with `scripts/legacy/v2_train.sh`, logs are in
`logs/train_v2_*.log`, and outputs are in `runs/model/v2_*` and `runs/robustness_v2/`.

**The test slice was not used.** `scripts/legacy/v2_train.sh` passes only real_dev, synth_scene, real_chart and reencode
to `camlog.train`. `scripts/robustness.py` refuses any set with "test" in its name or file. `scripts/v2_dev.py`
refuses test files and reads only the dev and synthetic entries of the v1 `metrics.json`. No `preds_real_test.jsonl`
exists for any v2 run. The [preregistration](preregistration_v2.md) records what this means for part 2.

## The three changes

All three are in `camlog/synth/augment.py`, behind `camlog.train` flags that are off by default. With every flag
off, the renderer reproduces v1 exactly, including its random stream, and a unit test checks this
(`tests/test_augment.py`). Each change is applied to a training render with probability 0.5. The synthetic
validation keeps clean v1 renders.

| variant | flag | what it adds | motivated by |
|---|---|---|---|
| `v2_codec` | `--codec-aug 0.5` | Y'CbCr round trip (BT.601/709, full or limited range, 8 bit), 4:2:0 chroma and, in 3 of 4 cases, JPEG-style 8x8 DCT quantisation at quality 60-98, on the 8-bit render | v1 has never seen a codec. JPEG q90 already changes about a quarter of its real_dev answers, and H.264 at CRF 44 sends about half of the Log clips to "not Log" |
| `v2_optics` | `--optics-aug 0.5` | lens blur (sigma ≤ 2 px), vignetting (≤ 50 % at the corners) and veiling glare (≤ 5 % of mean luminance), in scene light before the curve, for all classes | v1's most frequent wrong answer on real Log clips is "not Log" (0.185<!-- num:v2_v1s0_l2n --> of them for seed 0). Haze and flare lift the shadows of real footage, and the HDR panoramas have neither |
| `v2_graded` | `--graded-negatives 0.5` | a matte grade (lifted blacks 2-12 % with a slight tint, whites lowered to 88-100 %) on not-Log renders | graded not-Log footage is the benchmark's negative class. v1's not-Log renders always have true blacks, while a matte grade puts black near where most Log curves put it (about 9 % of full range), so black level alone no longer separates them |

## Selection rule (fixed before training)

This section was committed before any v2 model existed (commit `ae7aeb4`). It is implemented in
`scripts/v2_dev.py`:

- `composite` = mean of four Log accuracies: real_dev clean, synth_scene, reencode, and real_dev re-delivered
  (mean of JPEG q70 and H.264 CRF 30, the `scripts/robustness.py` degradations).
- Eligible: real_dev Log accuracy, real_dev not-Log recall and synth_scene not-Log recall each at least the v1
  five-seed minimum.
- Beats v1: eligible, with a composite above the v1 five-seed maximum. The final config is the eligible variant
  with the highest composite above that maximum, else "none" (keep v1).
- Fourth training slot: the combination of the single changes whose composite is at least the v1 seed minimum,
  if there are at least two. Otherwise the slot is unused.

## Results

1. **No variant reaches the v1 band.** The v1 seeds span a composite of 0.191<!-- num:v2_band_comp_min --> to 0.220<!-- num:v2_band_comp_max -->
   (seed 0: 0.205<!-- num:v2_v1s0_comp -->). The variants score 0.175<!-- num:v2_codec_comp --> (codec),
   0.165<!-- num:v2_optics_comp --> (optics) and 0.170<!-- num:v2_graded_comp --> (graded negatives). All three are below the band's minimum and none is
   eligible. No two changes passed the "not clearly harmful" bar, so the fourth slot (a combination) was not
   used. The final config is **none**.
2. **The codec change does what it was built for, but costs accuracy on clean frames.** Under re-encoding the codec
   model rarely sends Log clips to "not Log": at JPEG q70, 0.123<!-- num:v2_codec_jpeg70_l2n --> of real_dev Log clips against a v1 mean of
   0.280<!-- num:v2_v1_jpeg70_l2n -->. At H.264 CRF 44 the shares are 0.169<!-- num:v2_codec_h44_l2n --> and 0.532<!-- num:v2_v1_h44_l2n -->. Its re-delivered real_dev accuracy
   (0.162<!-- num:v2_codec_deliv -->) is at the top of the v1 band (up to 0.169<!-- num:v2_band_deliv_max -->). On clean real_dev, however, it gets
   0.092<!-- num:v2_codec_dev --> (6 of 65 clips) where every v1 seed gets 0.185<!-- num:v2_band_dev_min --> to 0.200<!-- num:v2_band_dev_max -->. Fewer clean Log clips go to "not Log"
   (0.108<!-- num:v2_codec_l2n -->), so the extra errors land on wrong Log curves. On the photographed charts it falls to
   0.067<!-- num:v2_codec_chart --> from 0.600<!-- num:v2_v1s0_chart -->: none of the 15 LogC4 charts are right, which is the same collapse v1 seed 4 shows. Its
   synth_scene accuracy (0.266<!-- num:v2_codec_synth -->) stays inside the v1 band.
3. **The codec model scores higher on re-encoded dev frames than on clean ones.** At JPEG q30 it gets 0.215<!-- num:v2_codec_jpeg30 -->
   (v1 mean 0.102<!-- num:v2_v1_jpeg30 -->), more than twice its clean score (sweep table in
   [tables/v2_dev.md](tables/v2_dev.md)). One reading is that its clean inputs now look less like its training
   renders than re-encoded ones do. The codec acts at 384x216 in training, but the real frames are compressed at
   capture and only then area-averaged by 5. This is one seed and was not part of the selection rule. It is a
   hypothesis for a new dev round ([TODO](TODO.md)), not a result.
4. **Graded negatives and optics push more Log clips to "not Log".** On real_dev the share of Log clips called
   "not Log" rises from 0.185<!-- num:v2_v1s0_l2n --> (v1 seed 0) to 0.262<!-- num:v2_optics_l2n --> (optics) and 0.292<!-- num:v2_graded_l2n --> (graded). synth_scene accuracy falls
   below the v1 band (0.187<!-- num:v2_optics_synth --> and 0.178<!-- num:v2_graded_synth -->; band minimum 0.238<!-- num:v2_band_synth_min -->). Under re-encoding both are worse than v1: at
   H.264 CRF 44 the optics model calls 0.985<!-- num:v2_optics_h44_l2n --> of real_dev Log clips "not Log" (sweep table). For graded negatives this was the known risk: "not Log" already absorbs Log frames that look
   unusual, and a wider not-Log class absorbs more. The optics model also misses a second not-Log dev clip
   (recall 0.895<!-- num:v2_optics_nl_dev -->, below the v1 minimum 0.947<!-- num:v2_band_nl_dev_min -->), which alone makes it ineligible. The clean real_dev accuracies, 0.139<!-- num:v2_optics_dev -->
   and 0.154<!-- num:v2_graded_dev -->, are also below the band.
5. **Synthetic validation again fails to predict real footage.** The optics model has the highest held-out-render
   accuracy of all runs (0.515<!-- num:v2_optics_synthval -->, above every v1 seed) and the lowest composite. This matches the seed analysis in
   [findings_ablations.md](findings_ablations.md).

## Caveats

- **One seed per variant.** The v1 band comes from five seeds of one config, so it measures training noise only.
  A single run below the band is evidence against a change, not proof. The real_dev gap of the codec run is large
  (6 clips against 12-13 for every v1 seed), but a second seed was not trained (the task allowed four runs, and the
  pre-declared rule left the fourth unused).
- **Small dev split.** One real_dev Log clip is 0.015 of accuracy, one not-Log clip 0.053 of recall. The composite
  pools 681 Log clips, but 550 of them come from synth_scene's 100 scenes, and reencode has six scenes.
- **One setting per change.** Every probability was 0.5 and the parameter ranges were set once from physical
  plausibility, not tuned. A milder codec setting, or the codec applied at the delivery's own resolution, could
  behave differently ([TODO](TODO.md)).
- **Reproduction.** Re-running the v2 checkpoints clean in `scripts/robustness.py` reproduces their recorded
  answers on all but 0-2 clips per set (bf16 near-ties, the same effect as in the v1 robustness study).
