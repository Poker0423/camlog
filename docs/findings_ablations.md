# Findings: specialist ablations (seed spread, data scaling, calibration)

Three questions about the synthetic-only specialist (`camera_both`, the frozen config of the
[model card](MODEL_CARD.md)): how much do its numbers move between training seeds, would more training scenes help,
and does its softmax mean what it says? Every number below comes from a generated file and carries a
number marker (an HTML comment) checked by `tests/test_docs_numbers.py`:

| question | script | table | statistics | figure |
|---|---|---|---|---|
| seed spread | `scripts/seed_spread.py` | [tables/seed_spread.md](tables/seed_spread.md) | `stats/seed_spread.json` | none |
| data scaling | `scripts/data_scaling.py` | [tables/data_scaling.md](tables/data_scaling.md) | `stats/data_scaling.json` | [data_scaling.png](figures/data_scaling.png) |
| calibration | `python -m camlog.calibration` | [tables/calibration.md](tables/calibration.md) | `stats/calibration.json` | [calibration.png](figures/calibration.png) |

`make ablation-tables RUNS=...` regenerates all three. **The test slice was not used for anything new here.** The
seed table reads the `real_test` scores recorded by each frozen checkpoint's single evaluation; for seeds 3 and 4
that evaluation ran when they were trained, after the headline, and nothing was selected on it. The scaling
runs and the temperature fit use real_dev and the synthetic sets only, and both scripts refuse a test-slice input.

## 1. Seed spread (5 seeds of the frozen config)

Seeds 3 and 4 were trained after the headline evaluation, with the same config and no change to anything else
(`scripts/legacy/gpu_seeds.sh`).

- **Real test Log accuracy** over five seeds: mean 0.170<!-- num:spread_test_acc_mean -->, sd 0.021<!-- num:spread_test_acc_sd -->, from 0.143<!-- num:spread_test_acc_min --> to 0.196<!-- num:spread_test_acc_max -->.
  The 3-seed headline mean (seeds 0-2) is 0.170<!-- num:spread_test_acc_headline -->, the same at three decimals, so adding two seeds does not move the headline.
  The seed range is wider than the half-width of one seed's 95 % clip-bootstrap CI (0.043-0.047,
  [findings_test.md](findings_test.md)), which is why the docs compare seed means only.
- **real_dev cannot rank seeds.** Its 65 Log clips put every seed at 0.185<!-- num:spread_dev_acc_min --> or 0.200<!-- num:spread_dev_acc_max --> (12 or 13 clips
  right, sd 0.008<!-- num:spread_dev_acc_sd -->). The three seeds tied at 0.200 on dev score 0.158<!-- num:spread_test_acc_seed0 -->, 0.185<!-- num:spread_test_acc_seed2 --> and 0.196<!-- num:spread_test_acc_seed4 --> on test.
- **The synthetic validation does not rank them either.** Seed 1 has the best held-out-render accuracy
  (0.497<!-- num:spread_synthval_seed1 -->; mean over seeds 0.457<!-- num:spread_synthval_mean -->) and a middling test score (0.166<!-- num:spread_test_acc_seed1 -->). Seed 4 has one of the lowest (0.438<!-- num:spread_synthval_seed4 -->)
  and the best test score. With five seeds this is an observation, not a measured correlation.
- **One seed can fail a whole set.** On the photographed charts, seed 4 scores 0.133<!-- num:spread_chart_acc_seed4 --> against
  0.533<!-- num:spread_chart_acc_seed1 --> to 0.600<!-- num:spread_chart_acc_seed0 --> for the others. Half of the 30 chart clips are ARRI LogC4, and seed 4 gets 2 of those 15 right where
  the other seeds get 14-15 (model card, per-seed table). That set measures one curve, not the model in general.

## 2. Data scaling (dev slice only, one seed)

The frozen config (seed 0, 20 000 steps, so the same number of rendered images) was trained on 25 % and 50 % of
the training panoramas: whole panoramas, a nested and deterministic subset (`camlog.train --crop-fraction`). The
100 % point is `camera_both`. Both runs were evaluated on real_dev and the synthetic sets only.

![Data scaling](figures/data_scaling.png)

- **On held-out renders, more scenes clearly help, and the curve has not flattened.** Synthetic validation
  accuracy rises from 0.324<!-- num:scale_synthval_25 --> (222<!-- num:scale_panos_25 --> panoramas) to 0.379<!-- num:scale_synthval_50 --> (444<!-- num:scale_panos_50 -->) to 0.445<!-- num:scale_synthval_100 --> (887<!-- num:scale_panos_100 -->). The five
  seeds at 100 % range from 0.435<!-- num:scale_band_synthval_min --> to 0.497<!-- num:scale_band_synthval_max -->, so both reduced points lie below the whole training-noise band.
  The second doubling adds at least as much as the first.
- **Fewer scenes means memorising them.** With the same steps, the training accuracy over the last 500 steps
  is 0.942<!-- num:scale_train_25 --> at 25 % and 0.900<!-- num:scale_train_50 --> at 50 %: going from half to a quarter of the scenes raises the fit to the training
  renders while held-out accuracy drops. The 100 % run's training curve was not kept in its `metrics.json`.
- **Real footage points the same way, but real_dev cannot resolve it.** real_dev Log accuracy is
  0.108 [0.053, 0.206]<!-- num:scale_dev_25 --> at 25 %, 0.092 [0.043, 0.187]<!-- num:scale_dev_50 --> at 50 % and 0.200 [0.121, 0.313]<!-- num:scale_dev_100 --> at 100 %. Both reduced runs fall below the
  5-seed band at 100 % (0.185<!-- num:scale_band_dev_min --> to 0.200<!-- num:scale_band_dev_max -->), but the CIs overlap, and 25 % vs 50 % is one clip, in the "wrong"
  order. The benchmark's synthetic scenes give the cleaner signal: synth_scene Log accuracy is
  0.187<!-- num:scale_synth_scene_25 --> → 0.211<!-- num:scale_synth_scene_50 --> → 0.255<!-- num:scale_synth_scene_100 --> on 550 Log clips.
- **Reading.** Scene diversity has a measured effect on held-out renders and no sign of saturation, so more
  training panoramas are a reasonable next step. The size of the gain on real footage is unknown at this dev
  size. This is one seed per fraction, so treat the shape of the curve as indicative.

## 3. Calibration: temperature scaling fitted on real_dev

One temperature T per seed divides the clip logits. It is fitted by minimising the gold-class negative
log-likelihood on real_dev (Guo et al., 2017), and the test slice is never read. Temperature scaling cannot change any
answer, only the confidence. The dev ECE after the fit is in-sample, so the honest dev number is leave-one-clip-out:
each dev clip is scored with the T fitted on the other 83.

- **The raw softmax is over-confident by a factor of about three in logit scale.** The fitted temperature is
  2.84<!-- num:cal_T_mean --> on average (range 2.69<!-- num:cal_T_min --> to 2.96<!-- num:cal_T_max --> over the five seeds), so the fit is stable across seeds.
- **ECE drops on every set** (mean over seeds, 10 equal-width bins): real_dev 0.341<!-- num:cal_dev_ece_before --> → 0.113<!-- num:cal_dev_ece_loo --> (leave-one-out;
  in-sample 0.113<!-- num:cal_dev_ece_after -->), synth_scene 0.391<!-- num:cal_synth_ece_before --> → 0.050<!-- num:cal_synth_ece_after -->, reencode 0.369<!-- num:cal_reencode_ece_before --> → 0.125<!-- num:cal_reencode_ece_after -->, real_chart
  0.372<!-- num:cal_chart_ece_before --> → 0.240<!-- num:cal_chart_ece_after -->. For seed 0 on real_dev that is 0.358 [0.269, 0.448]<!-- num:cal_dev_ece_seed0_before --> → 0.104 [0.054, 0.219]<!-- num:cal_dev_ece_seed0_loo -->
  (clip bootstrap). A T fitted on 84 real clips transfers to the benchmark's synthetic sets.
- **One temperature cannot fit both kinds of clip.** On real_dev, Log clips are right 0.194<!-- num:cal_dev_log_acc --> of the time at a
  mean confidence of 0.645<!-- num:cal_dev_log_conf_before --> before and 0.271<!-- num:cal_dev_log_conf_after --> after. Not-Log clips are right 0.958<!-- num:cal_dev_notlog_acc --> of the time, and their confidence falls
  from 0.918<!-- num:cal_dev_notlog_conf_before --> to 0.350<!-- num:cal_dev_notlog_conf_after -->. So after scaling, the not-Log clips are
  under-confident, and the Log clips are still somewhat over-confident. The not-Log clips land in the low-to-mid
  confidence bins, where they help lift the scaled curve above the diagonal ([figure](figures/calibration.png)).
  A per-class (vector) scaling or a separate not-Log temperature is the next thing to try on real_dev
  ([TODO](TODO.md)).

![Reliability before and after temperature scaling](figures/calibration.png)

## Caveats

- **Small dev split.** real_dev has 84 clips (65 Log, 19 not-Log). The scaling points and the fitted temperatures
  carry that sampling error. The Wilson CIs in the scaling table treat clips as independent, and the ECE CIs come
  from a clip bootstrap. ECE is biased upwards on small sets, so its bootstrap CI can sit mostly above the point.
- **One seed per scaling fraction.** The 5-seed band at 100 % shows how far training noise alone moves a point.
  A difference between fractions smaller than that band is not evidence.
- **Calibration is not deployed.** `camlog predict` still shows the raw softmax, and the dev-calibrated reject
  threshold of [selective prediction](findings_selective.md) was set on raw probabilities. Shipping T means
  re-fitting that threshold on real_dev.
- **Reproduction.** The calibration recomputes the clip logits from the checkpoints. On the GPU these give the
  recorded answers on every real_dev clip, but differ on 0-2 of the 600 synth_scene clips per seed (bf16 near-ties;
  counts in the calibration table).

Reference: Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks.
*Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 1321-1330.
