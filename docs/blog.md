# Which Log curve did this camera record? Lessons from a synthetic-only classifier and tool-using LLM agents

*camlog project blog post, December 2026. Numbers come with 95 % clip-bootstrap CIs where one exists, and
`tests/test_docs_numbers.py` checks each one against the generated statistics in `docs/stats/`. The full write-up
is the [technical report](report.md) ([PDF](report.pdf)).*

## The problem

Professional cameras record "Log" footage: scene light is squeezed into 10 or 12 bits through a vendor-specific
logarithmic curve (Sony S-Log3, ARRI LogC3, Canon C-Log2, ...). A colourist has to undo exactly that curve, but
only the file metadata records it, and metadata gets lost. A wrong guess does not crash anything; it shifts
contrast and colour in plausible ways that travel into VFX plates and deliverables.

[CameraLogBench](https://arxiv.org/abs/2611.32172) makes this a benchmark: given three frames of a clip, pick
the encoding out of 17 options (15 curves, `not_log` for graded footage, `undetermined`). camlog asks two
follow-up questions. Can a classifier that never sees a real frame learn the curves from the published formulas
alone? And do LLM agents do better when they can *measure* the frames instead of only looking at them?

## Why it is hard

- **The curves look alike.** Several curves share a black floor near code value 95 and a mid-grey near 420
  (10-bit). Two pairs (Apple Log / Apple Log 2, F-Log2 / F-Log2 C) share one transfer curve and differ only in
  gamut, which three frames without a colour chart rarely pin down.
- **The scene confounds the curve.** Exposure and white balance move the code values too.
- **The baselines are deceptively strong.** Chance is 1/16, but always answering the most frequent curve (D-Log)
  scores 0.162<!-- num:ref_majority_test --> on our test slice. A learned prior looks competent until you check macro recall.

## The protocol

We split the real subset once, with a fixed seed and stratified by curve. 84<!-- num:dev_n_clips --> dev clips made every decision
(prompts, tools, architectures, thresholds). The test slice of 265<!-- num:test_n_log --> Log and 58<!-- num:test_n_notlog --> graded clips was evaluated
once. Each clip gets one score, CIs come from 10 000<!-- num:test_bootstrap --> clip-bootstrap resamples, comparisons are paired on the
same clips, and p-values are Holm-adjusted over all 15<!-- num:test_n_pairs --> paired tests.

## What worked

**A renderer that looks like a camera, not like the benchmark.** The specialist (a ResNet-18 plus a histogram
MLP) learns from CC0 HDR panoramas that the GPU renders through each vendor's formula. Trained on the benchmark's
own synthetic recipe, it scores 0.604<!-- num:abl_formula_synth_scene --> on the benchmark's synthetic scenes but 0.077<!-- num:abl_formula_dev --> on real dev clips.
Adding exposure and white-balance error, clipping, noise and blur lifts real dev accuracy to
0.200 [0.121, 0.313]<!-- num:abl_camera_dev --> and *lowers* the synthetic score to 0.255<!-- num:abl_camera_synth_scene -->. A synthetic test set built like your
training data rewards fitting the recipe.

**The specialist transfers, a little.** On the test slice the three-seed mean reaches
0.170 [0.133, 0.211]<!-- num:acc_specialist --> Log accuracy, against 0.087 [0.053, 0.121]<!-- num:acc_formula --> for a training-free formula baseline (paired
+0.083 [+0.031, +0.135]<!-- num:pair_specialist_formula -->). It detects graded footage with 0.971<!-- num:notlog_recall_specialist --> recall and runs on a CPU in seconds. Over
five seeds, test accuracy ranges from 0.143<!-- num:spread_test_acc_min --> to 0.196<!-- num:spread_test_acc_max --> (sd 0.021<!-- num:spread_test_acc_sd -->). Dev could not rank seeds, so we
compare seed means.

**Measurement tools help the LLM, and the specialist as a tool gives the largest gain.** Each question runs as one headless
Claude Code session with its own MCP server. The `view` arm can only fetch frames. `full` adds code-value
statistics, an eyedropper, the published curve table and a tool that decodes the frame with every candidate
curve. `expert` adds the specialist. Claude Opus 5.5 goes from 0.104<!-- num:acc_opus_view --> to 0.166<!-- num:acc_opus_full --> to
0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->; frames only to `expert` is +0.126 [+0.070, +0.181]<!-- num:pair_expert_view --> (Holm p = 0.0015<!-- num:pair_expert_view_holm -->). The step from tools to tools + specialist alone (+0.064<!-- num:pair_expert_full -->) does not survive
the Holm correction (p = 0.162<!-- num:pair_expert_full_holm -->), so "the specialist adds to the tools" is suggestive, not established.

**The agent beats the tool it is given.** Opus with the specialist beats the exact checkpoint it calls by
+0.072 [+0.038, +0.108]<!-- num:pair_expert_seed0 -->. When the two disagree, Opus is right on 47<!-- num:expert_disagree_llm_right --> calls, the specialist on
9<!-- num:expert_disagree_specialist_right -->, and both are wrong on 106<!-- num:expert_disagree_both_wrong -->. The agent does not simply copy the hint.

**A second vendor's model shows no detectable difference with the specialist.** GPT-6.2 Sol ran the frozen protocol on the
same test clips through the Codex CLI (one option order). With the specialist it scores
0.223 [0.174, 0.275]<!-- num:acc_sol_expert -->; paired with Opus on the identical prompt, the difference is +0.011 [−0.026, +0.049]<!-- num:r0_pair_sol_opus_expert -->. That
interval allows a small gap either way, so it is no proof of equal accuracy, but the agent-with-specialist result
is not a quirk of one model.

## What did not work

**"Tools help" is about Opus, not about LLMs.** From the frames alone Sol scores 0.238 [0.189, 0.291]<!-- num:acc_sol_view -->, the highest
point estimate of any system and +0.140 [+0.087, +0.196]<!-- num:r0_pair_sol_opus_view --> over Opus from frames on identical prompts. Sol's measurement tools cost it
−0.087 [−0.125, −0.053]<!-- num:pair_sol_full_view --> (Holm p = 0.0015<!-- num:pair_sol_full_view_holm -->), and adding the specialist only wins that back. Much of Sol's frames-only
accuracy sits on two curves (D-Log recall 0.81<!-- num:recall_sol_view_dlog -->, S-Log3 0.71<!-- num:recall_sol_view_slog3 -->), and S-Log3 is also its most common answer
(0.272<!-- num:slog3_share_sol_view --> of Log clips against a gold share of 0.091<!-- num:test_gold_slog3_share -->). That overprediction fits a
prior toward S-Log3, but these counts alone cannot say how much of the lead, if any, it explains.

**The middle step is not established.** Tools → tools + specialist is +0.064<!-- num:pair_expert_full --> (raw p = 0.027<!-- num:pair_expert_full_p -->, Holm
0.162<!-- num:pair_expert_full_holm -->): plausible, but not a claim we can make.

**The specialist is close to a majority guess in top-1 accuracy.** Its value lies in macro recall
(0.169<!-- num:macro_specialist --> against 0.077<!-- num:ref_majority_test_macro --> for always D-Log), in not-Log detection and in its use as a tool.

**Nobody says "I don't know".** On a probe twin of each question the benchmark removes the true curve, so the
right answer becomes `undetermined`. Opus never gives it: 0 of 530<!-- num:absent_calls_opus_view --> probe calls in every arm. Yet in the `expert` arm,
353<!-- num:eg_expert_hedged_absent --> of 530 probe answers say in words that the call is uncertain and then name a curve anyway. GPT-6.2 Sol has the opposite problem: with tools it answers `undetermined` on
29<!-- num:dev_sol_full_undet_on_log --> of 65<!-- num:dev_n_log --> dev Log calls and on 0.449<!-- num:undet_on_log_sol_full --> of test Log clips where the true curve *is* offered, about as often as
on the probe (0.434<!-- num:absent_sol_full -->). The specialist's reject option is only weakly informative
(AURC 0.773<!-- num:aurc_msp --> against 0.838<!-- num:aurc_random --> for a random score and 0.544<!-- num:aurc_oracle --> for an oracle). Its conformal sets reach their
nominal coverage, but they hold 12.7<!-- num:lac10_size --> of 15 classes on average: valid, and almost useless.

**A tool pushed the agent into wrong answers.** With measurement tools, Opus's not-Log recall falls from
0.70<!-- num:notlog_recall_opus_view --> to 0.53<!-- num:notlog_recall_opus_full -->. The candidate check rules out every curve whose black level sits above the frame's
shadows. Graded footage has true blacks, and D-Log M's published black (code value 2.7<!-- num:eg_dlogm_black -->) is far below every
other curve's. So D-Log M was the only survivor in 102<!-- num:eg_funnel_only_dlogm --> of 116<!-- num:eg_funnel_n --> not-Log calls, because the tool has no
not-Log candidate.

**Better synthetic data did not help, this time.** A second round added codec artefacts, lens effects and graded
negatives to the renderer, with the selection rule written down before training. Every variant scored below the
weakest of the five original seeds on the dev composite (0.175<!-- num:v2_codec_comp -->, 0.165<!-- num:v2_optics_comp -->, 0.170<!-- num:v2_graded_comp --> against
0.191<!-- num:v2_band_comp_min -->). The rule selected none, so the test slice was not touched again.

## Lessons on evaluating tool-using agents

1. **Make the tools hermetic.** A file path names the clip, and the dataset directory holds the labels. So each
   question gets a fresh MCP server that knows only its three frames and addresses them by number. No tool
   output or error message contains a path.
2. **Pair, correct, and report what does not survive.** Paired tests on the same clips are much tighter than two
   overlapping CIs. With fifteen comparisons, a raw p of 0.027<!-- num:pair_expert_full_p --> is not a finding.
3. **Measure run-to-run variance, or say you did not.** We ran each arm once. Opus changes its answer between two
   orders of the same options on 93<!-- num:eg_flip_view -->, 113<!-- num:eg_flip_full --> and 53<!-- num:eg_flip_expert --> of 323 test clips (frames only, tools, +
   specialist). That is a lower bound on noise the bootstrap does not capture.
4. **Look at the answer distribution.** Without the specialist, Opus answers S-Log3 for 45 %<!-- num:top_share_opus_view --> (frames only)
   and 51 %<!-- num:top_share_opus_full --> (tools) of Log clips. Accuracy alone hides such a prior; the top-answer share and the entropy show it.
5. **Read the traces and count failure modes.** The D-Log M funnel is a tool-design bug that only showed up
   once we classified the calls. In the tools arm, 238<!-- num:eg_slog3_full --> of 530 Log calls are
   wrong-brand S-Log3 answers.
6. **Probe abstention separately.** If every question has an answer, calibrated and overconfident agents look
   the same.
7. **Put cost next to accuracy.** High reasoning effort was not measurably better for Opus on dev
   (+0.023<!-- num:eff_pair_full -->, p = 0.48<!-- num:eff_pair_full_p -->) and cost 0.176<!-- num:eff_cost_high_full --> instead of 0.118<!-- num:dev_cost_opus_full --> USD per call, so the test run used medium effort.
8. **Make every number checkable.** Every table and figure is regenerated from recorded outputs. Numbers in the
   prose carry invisible markers that a test resolves against the statistics files, so stale prose fails CI.

## Try it

Code, recorded agent outputs (labels removed) and a demo: start with the [README](../README.md),
[reproduction guide](REPRODUCE.md) and [architecture](architecture.md), or the [project page](site/index.html).
