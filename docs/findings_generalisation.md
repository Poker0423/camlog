# Findings: generalisation to the benchmark's other real subsets

Source: `docs/stats/generalisation.md` / `generalisation.json` (`make followup`, i.e.
`python -m camlog.followup generalisation`), figure `docs/figures/generalisation.png`. Report: Section 6.6, Table F1.

**What ran.** After the main evaluation, the frozen Opus 5.5 protocol (prompt v5, arms `view` / `full` / `expert`,
specialist seed 0 as the expert tool, medium effort, 2 option orders) ran once on CameraLogBench's two other real
subsets (an unattended queue, not shipped, running `python -m camlog.agent_cli` with the settings of
`make agent-test` on their annotation files; 684 calls, no errors, 2026-12-03). A second queue on 2026-12-06 ran
the expert arm once more at high effort (228 calls, no errors). Nothing was selected on either run. The specialist
seeds 0-2 and the training-free formula baseline are scored on the same clips from their recorded predictions
(`preds_<subset>.jsonl` of each run, `runs/baseline/<subset>__formula.jsonl`); no model was re-run.

- `real_chart`: 30<!-- num:gen_chart_n_log --> Log clips of a colour chart shot in camera, half of them ARRI LogC4, no not-Log clip.
- `reencode`: 72<!-- num:gen_reenc_n_log --> Log and 12<!-- num:gen_reenc_n_notlog --> not-Log frames, made by inverting 6<!-- num:gen_reenc_n_scenes --> real frames to scene light and re-encoding them
  with every curve (six clips per curve, D-Log M included), plus Rec.709 and "fake Log" negatives.
- Both subsets ship one frame per item; the test slice has three.

One score per clip (mean over option orders or seeds), 95 % CIs from 10 000 clip-bootstrap resamples, paired tests
Holm-adjusted over the 6 tests of each subset. The high-effort run's two tests per subset (vs medium effort, vs the
specialist) form a family of their own, so the six planned tests keep their adjusted p-values.

1. **A chart in frame is where the measurement tools pay off.** On `real_chart`, Opus goes from
   0.167 [0.083, 0.250]<!-- num:gen_chart_view --> with frames only to 0.700 [0.550, 0.850]<!-- num:gen_chart_full --> with measurement tools (+0.533 [0.350, 0.700]<!-- num:gen_chart_pair_full_view -->,
   Holm p = 0.0006<!-- num:gen_chart_pair_full_view_holm -->), above the 0.500<!-- num:gen_chart_majority --> of always answering LogC4. The agent calls `find_patches` in 90 %<!-- num:gen_chart_patches_full -->
   of its tools-arm calls on charts (19 %<!-- num:gen_reenc_patches_full --> on `reencode`), samples 4.8<!-- num:gen_chart_sample_full --> regions per call (`sample_region`),
   and makes 11.6<!-- num:gen_chart_tools_full --> tool calls per call there against
   3.5<!-- num:gen_reenc_tools_full --> on `reencode`. The formula baseline (run without chart patch positions, `make baseline`) scores 0.067<!-- num:gen_chart_formula -->.
2. **The specialist transfers to charts through one curve.** It reaches 0.567 [0.389, 0.733]<!-- num:gen_chart_spec --> (vs the formula
   baseline +0.500<!-- num:gen_chart_pair_spec_formula -->), but its LogC4 recall is 0.978<!-- num:gen_chart_logc4_spec --> and on the 15 non-LogC4 clips it is right on only 0.156<!-- num:gen_chart_off_spec -->;
   Opus with tools is right on 0.467<!-- num:gen_chart_off_full --> of them, with the specialist on 0.400<!-- num:gen_chart_off_expert -->. The tools-only agent vs the specialist
   (+0.133<!-- num:gen_chart_pair_full_spec -->, Holm p = 0.098<!-- num:gen_chart_pair_full_spec_holm -->) is not significant after correction.
3. **On charts the agent overrules the specialist correctly.** Opus with the specialist scores 0.700<!-- num:gen_chart_expert -->, the same as
   with tools alone (+0.000<!-- num:gen_chart_pair_expert_full -->), and beats the specialist by +0.133 [0.050, 0.233]<!-- num:gen_chart_pair_expert_spec --> (Holm p = 0.0024<!-- num:gen_chart_pair_expert_spec_holm -->);
   when the two disagree the agent is right 6<!-- num:gen_chart_expert_disagree_llm_right --> times and the specialist 0<!-- num:gen_chart_expert_disagree_spec_right -->.
4. **On re-encoded footage the test-slice picture returns.** Opus 0.083<!-- num:gen_reenc_view --> (frames only), 0.104<!-- num:gen_reenc_full --> (tools),
   0.201 [0.125, 0.292]<!-- num:gen_reenc_expert --> (tools + specialist); the specialist alone 0.218 [0.139, 0.301]<!-- num:gen_reenc_spec -->, the formula baseline 0.139<!-- num:gen_reenc_formula -->; any
   constant answer 0.083<!-- num:gen_reenc_majority --> (all curves are tied). The specialist arm scores above tools alone by +0.097 [0.007, 0.194]<!-- num:gen_reenc_pair_expert_full -->
   (uncorrected p = 0.038<!-- num:gen_reenc_pair_expert_full_p -->, not significant after Holm: 0.23<!-- num:gen_reenc_pair_expert_full_holm -->) and ties the specialist (−0.016 [−0.090, +0.058]<!-- num:gen_reenc_pair_expert_spec -->, Holm 1.0<!-- num:gen_reenc_pair_expert_spec_holm -->). Specialist vs formula
   (+0.079<!-- num:gen_reenc_pair_spec_formula -->, Holm 0.74<!-- num:gen_reenc_pair_spec_formula_holm -->) is not significant here. The agent follows the specialist less than on test
   (56 %<!-- num:gen_reenc_expert_agree --> of Log calls).
5. **Both test-slice failure modes reappear on `reencode`.** Frames-only Opus answers S-Log3 on 0.285<!-- num:gen_reenc_prior_view --> of Log
   clips against a gold share of 0.083<!-- num:gen_reenc_gold_prior --> (the prior), and measurement tools lower not-Log recall from 0.542<!-- num:gen_reenc_notlog_view -->
   to 0.417<!-- num:gen_reenc_notlog_full -->, while the specialist (0.944<!-- num:gen_reenc_notlog_spec -->) restores it in the expert arm (0.875<!-- num:gen_reenc_notlog_expert -->).
6. **High effort changes nothing off the test slice either.** The expert arm at high effort scores 0.700<!-- num:gen_chart_expert_high --> on
   `real_chart` and 0.188 [0.104, 0.278]<!-- num:gen_reenc_expert_high --> on `reencode`; paired against medium effort +0.000 [−0.050, +0.050]<!-- num:gen_chart_pair_high_med -->
   (Holm p = 1.0<!-- num:gen_chart_pair_high_med_holm -->) and −0.014 [−0.049, +0.021]<!-- num:gen_reenc_pair_high_med --> (Holm p = 0.80<!-- num:gen_reenc_pair_high_med_holm -->). The two efforts give the same answer on 82 %<!-- num:gen_chart_same_high -->
   and 81 %<!-- num:gen_reenc_same_high --> of Log questions. On charts it again beats the specialist, by +0.133 [+0.039, +0.244]<!-- num:gen_chart_pair_high_spec -->
   (Holm p = 0.0044<!-- num:gen_chart_pair_high_spec_holm -->; in disagreements the agent is right 6<!-- num:gen_chart_high_disagree_llm_right --> times, the specialist 0<!-- num:gen_chart_high_disagree_spec_right -->), and on `reencode` it ties
   it (−0.030 [−0.100, +0.039]<!-- num:gen_reenc_pair_high_spec -->) with not-Log recall 0.875<!-- num:gen_reenc_notlog_expert_high -->. It costs 1.38<!-- num:gen_chart_ratio_cost_high -->× (charts) and 1.39<!-- num:gen_reenc_ratio_cost_high -->× (`reencode`) as
   much per call as medium effort. Together with the test slice ([findings_effort.md](findings_effort.md)), more
   reasoning helps on none of the three real subsets.

![Log accuracy with 95 % clip-bootstrap CIs on the test slice, real_chart and reencode; dashed: always answering the subset's most frequent curve](figures/generalisation.png)

## Caveats

- **Few independent units.** `reencode`'s 72 Log clips come from six scenes, so clip CIs overstate the precision;
  resampling scenes instead widens the expert arm's CI to 0.201 [0.083, 0.396]<!-- num:gen_reenc_expert_scene_ci --> (with six scenes the scene-level percentile
  interval is itself rough; `generalisation.md` lists it for every system and pair). `real_chart` is 30 clips,
  half of one curve, from few cameras.
- **One frame, not three.** These items show a single frame, so absolute numbers are not fully comparable with the
  test slice; comparisons between systems on the same subset are. On the test slice, one frame instead of three
  moved the expert arm by only −0.011 [−0.042, +0.019]<!-- num:frm_pair --> ([findings_effort.md](findings_effort.md)), so the frame count
  alone does not explain the chart result; the tools arm was not run with one frame on the test slice.
- **Not untouched for the specialist.** Every specialist training run evaluates `real_chart` and `reencode` (they
  are in `make train`'s evaluation list, and the v2 round's dev score uses `reencode`). The v1 design choices were
  made on real_dev and synth_scene, but these subsets were visible during development. For Opus they are new.
- **D-Log M.** `reencode` has six D-Log M clips. The specialist can never answer D-Log M (no published formula, so it
  is not in its training classes; recall 0.000<!-- num:gen_reenc_dlogm_spec -->). The formula baseline (via the benchmark's unverified fitted
  D-Log M curve) and Opus can and do (D-Log M recall 0.333<!-- num:gen_reenc_dlogm_formula -->
  and 0.417<!-- num:gen_reenc_dlogm_expert --> with the specialist), so these clips favour the agent over the specialist, not over the formula baseline.
- **One run per setting.** One Opus run per arm and effort, one model version. The high-effort run repeats the
  expert arm, but at another effort, so its answer agreement mixes run-to-run noise with the effort change;
  run-to-run variance alone is not measured.
