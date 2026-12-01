# Findings: specialist robustness to delivery degradations

The specialist is trained only on clean renders of the vendors' formulas. Real footage reaches a user after
re-encoding, resizing, a different exposure or a light grade. This study asks how much each of those moves the
answers of the frozen specialist. It changes **one knob at a time**, with 3-4 levels per knob, on the dev slice and
the benchmark's synthetic sets. It reports the mean and sd over the five seed checkpoints (`camera_both`,
`_s1` ... `_s4`). Every number below comes from a generated file and carries a number marker checked by
`tests/test_docs_numbers.py`.

| script | table | statistics | figure |
|---|---|---|---|
| `scripts/robustness.py evaluate` → `report` (`make robustness`) | [tables/robustness.md](tables/robustness.md) | `stats/robustness.json` | [robustness.png](figures/robustness.png) |

**The test slice was not used.** The script refuses any set whose name or file mentions "test". The evaluation
ran on real_dev (65<!-- num:rb_dev_n_log --> Log / 19<!-- num:rb_dev_n_notlog --> not-Log clips), synth_scene (550 / 50) and reencode (66 / 12).

**Set-up.** Each degradation is applied to the full-resolution benchmark frame (1920 px wide), before the
model's own area resize to 384x216, which is where a re-delivered file would differ. Definitions are in
`camlog/degrade.py`, and unit tests in `tests/test_robustness.py` cover shapes, dtype, identity at level 0 and
what each knob does:

- JPEG re-save at quality 90 / 70 / 50 / 30 (4:2:0).
- One intra-coded H.264 frame (libx264, yuv420p) at CRF 23 / 30 / 37 / 44.
- Downscaling to 1/2, 1/4 and 1/8 of the width. 1/8 is 240 px, below the model's input.
- White Gaussian noise of sd 1 / 2 / 4 / 8 in 8-bit code values.
- Exposure shifts of ±0.5 and ±1 EV in scene light. The shift goes through the clip's gold transfer function,
  or BT.709 for not-Log clips.
- A display-style tanh S-curve blended in at weight 0.25 / 0.5 / 0.75 / 1. Weight 1 gives a mid-tone gain of
  1.66; this is the "graded" confound.

Noise draws use a fixed seed. Clips are scored exactly as in `camlog.train`. The clean condition reproduces
3836<!-- num:rb_agree_ok --> of the 3840<!-- num:rb_agree_tot --> recorded clip answers (5 seeds × 768 clips). All four differences are on synth_scene, where
the bfloat16 forward pass is the likely cause (see REPRODUCE.md on precision).

![Robustness](figures/robustness.png)

## Takeaways

1. **A mild contrast curve is the largest effect, and it turns Log into "not Log".** On real_dev, Log accuracy
   falls from 0.194<!-- num:rb_dev_clean --> (sd 0.008<!-- num:rb_dev_clean_sd -->) clean to 0.105<!-- num:rb_dev_con25 --> at weight 0.25, a mid-tone gain of only about 1.17. The share
   of Log clips answered "not Log" rises from 0.185<!-- num:rb_dev_l2n_clean --> to 0.348<!-- num:rb_dev_con25_l2n -->. At weight 1, accuracy is 0.037<!-- num:rb_dev_con100 --> and 0.815<!-- num:rb_dev_con100_l2n --> of
   Log clips are called "not Log". On synth_scene the figures are 0.011<!-- num:rb_synth_con100 --> and 0.952<!-- num:rb_synth_con100_l2n -->. The mechanism
   is visible in the renderer: the training "not Log" class is a display rendering with random contrast, so
   added contrast pushes a frame towards that class. Part of this may even be the right answer, because a
   Log file with a contrast curve baked in is no longer a pure Log encoding. The benchmark gives no label for that
   case. Either way, the specialist cannot identify the curve under a grade, so graded footage is out of scope
   for it.
2. **Re-compression costs accuracy at every quality setting, and the training data has none.** On real_dev:
   - JPEG q90 gives 0.157<!-- num:rb_dev_jpeg90 --> Log accuracy and changes 0.236<!-- num:rb_dev_jpeg90_chg --> of all answers. q30 gives 0.102<!-- num:rb_dev_jpeg30 -->.
   - H.264 at CRF 23 (libx264's default) gives 0.160<!-- num:rb_dev_h23 --> and changes 0.295<!-- num:rb_dev_h23_chg --> of answers.
   - H.264 at CRF 44 gives 0.022<!-- num:rb_dev_h44 -->, with 0.532<!-- num:rb_dev_h44_l2n --> of Log clips called "not Log".

   synth_scene follows the same curve, from 0.254<!-- num:rb_synth_clean --> clean to 0.227<!-- num:rb_synth_jpeg90 --> (JPEG q90) and 0.166<!-- num:rb_synth_h23 --> (H.264 CRF 23).
   The real frames come from camera video files, which are normally compressed already, so this is usually a
   second generation on top.
   The renderer (`camlog/synth/render.py`) adds noise, clipping and a slight blur but no codec. Training-time
   JPEG / H.264 augmentation is the obvious next experiment (docs/TODO.md). This study did not isolate which part
   of the codec matters: block artifacts, chroma subsampling, or the YCbCr / limited-range requantisation.
3. **Downscaling and exposure barely matter.** Delivering at 1/4 width leaves real_dev at 0.188<!-- num:rb_dev_ds4 -->. At 1/8, which is
   below the model's input size, it is 0.172<!-- num:rb_dev_ds8 --> (synth_scene 0.259<!-- num:rb_synth_ds8 -->), and 0.126<!-- num:rb_dev_ds8_chg --> of answers change. At 1/2, only 0.021<!-- num:rb_dev_ds2_chg -->
   change. Exposure shifts of ±1 EV keep real_dev between 0.175<!-- num:rb_dev_evm1 --> (−1 EV) and 0.206<!-- num:rb_dev_evp1 --> (+1 EV), and synth_scene
   between 0.268<!-- num:rb_synth_evm1 --> and 0.251<!-- num:rb_synth_evp1 -->. Both are within about one seed sd of clean. Answers still change (0.200<!-- num:rb_dev_evp1_chg --> at +1 EV),
   but the overall accuracy holds. This matches what the renderer trains for: random exposure of about ±3 stops
   and a slight blur, with a fixed 384x216 input.
4. **Noise sensitivity depends on the seed.** Mean real_dev accuracy at sd 8 is 0.117<!-- num:rb_dev_noise8 --> (synth_scene
   0.169<!-- num:rb_synth_noise8 -->), with an sd over seeds of 0.056<!-- num:rb_dev_noise8_sd -->. Seeds 1 and 3 change 0.55<!-- num:rb_dev_noise8_chg_s1 --> and 0.50<!-- num:rb_dev_noise8_chg_s3 --> of their answers, against
   0.26<!-- num:rb_dev_noise8_chg_s2 --> and 0.25<!-- num:rb_dev_noise8_chg_s4 --> for seeds 2 and 4. The same two seeds are the most fragile under compression too: at JPEG q30,
   they call 0.54<!-- num:rb_dev_jpeg30_l2n_s1 --> and 0.49<!-- num:rb_dev_jpeg30_l2n_s3 --> of real_dev Log clips "not Log", against 0.22<!-- num:rb_dev_jpeg30_l2n_s2 --> for seed 2. Clean accuracy does not reveal this
   (all seeds score 0.185<!-- num:spread_dev_acc_min --> to 0.200<!-- num:spread_dev_acc_max --> on real_dev). That supports averaging seeds, as the CLI's ensemble does, and
   argues against picking a seed on clean dev accuracy. The noise is added at 1920 px, and the model's 5x area
   resize divides its sd by about 5, so sd 1 is almost invisible to the model (0.050<!-- num:rb_dev_noise1_chg --> of answers change).
5. **Degradations push answers towards "not Log", rarely away from it.** not-Log recall on real_dev stays at or
   above its clean 0.958<!-- num:rb_dev_clean_nl --> under compression and contrast, reaching 1.000<!-- num:rb_dev_con100_nl --> at contrast weight 1. It dips only
   under brightening and noise, to 0.937<!-- num:rb_dev_evp1_nl --> at +1 EV, less than one of the 19 clips on average. Under compression and grading,
   the errors land in the "not Log" bucket rather than on a wrong Log curve. That is the safer failure for a
   colourist, but it also means not-Log recall alone would hide the damage.

## How this relates to the benchmark's reencode set

CameraLogBench's `reencode` subset holds six real frames that were inverted to scene light and re-encoded with
every official curve: identical content, different answers. It tests whether a system reads the curve rather
than the scene. Its frames are clean, losslessly stored encodes, so it says nothing about delivery. This study
is the complement: identical answers, different pixels.

On reencode itself, the specialist behaves much as it does on synth_scene. Log accuracy is 0.245<!-- num:rb_reenc_clean --> clean and
0.097<!-- num:rb_reenc_h44 --> at H.264 CRF 44. At contrast weight 0.5 it is 0.173<!-- num:rb_reenc_con50 --> (synth_scene 0.061<!-- num:rb_synth_con50 -->, real_dev 0.080<!-- num:rb_dev_con50 -->). One difference stands out.
Noise at sd 8 leaves reencode accuracy almost unchanged (0.221<!-- num:rb_reenc_noise8 -->), and it lowers the share of Log clips called
"not Log" from 0.227<!-- num:rb_reenc_l2n_clean --> to 0.091<!-- num:rb_reenc_noise8_l2n -->, while not-Log recall drops to 0.900<!-- num:rb_reenc_noise8_nl -->. This data does not explain why. With six
scenes it is an observation about these scenes, not a general property.

## Limitations

- **One knob at a time.** Real deliveries combine a grade, a resize and a re-encode. Interactions are not
  measured, and the effects are unlikely to be additive.
- **Simplified physics.** The noise is added in code values, whereas real sensor noise enters before the curve
  and is stronger in the shadows. The exposure shift uses the gold curve, and BT.709 for every not-Log clip,
  although some real not-Log clips use other transfer functions. Highlights clipped in the original stay
  clipped. H.264 is a single intra frame without inter prediction.
- **Uncertainty.** The sd is over five training seeds only. It does not cover clip sampling: one real_dev Log clip
  is 0.015 of accuracy and one not-Log clip is 0.053 of recall. real_dev is small. The synthetic sets have 684 clips
  between them but few distinct scenes (reencode has six). Read differences of a few hundredths as noise.
- **Dev and synthetic only, by design.** These are not test-slice estimates. The absolute accuracies are low
  (about 0.2 clean on real_dev), so a degradation that drops a model to chance has little room to show more.
  The "changed answers" column is the more sensitive measure.
