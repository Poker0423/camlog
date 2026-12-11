# Findings: reasoning effort and frame input on the test slice (Claude Opus 5.5)

Source: `docs/stats/effort_test.md` / `effort_test.json` (`make followup`, i.e. `python -m camlog.followup effort`),
`docs/stats/effort_traces.md` / `effort_traces.json` (`python -m camlog.followup traces`, from the per-call traces,
which are not shipped) and `docs/stats/frames_test.md` / `frames_test.json` (`python -m camlog.followup frames`),
figure `docs/figures/effort_test.png`. Report: Section 6.6, Tables F2 and F3.

**What ran.** The test protocol uses medium effort and three frames per clip, both chosen on dev (report Table D3).
After the main evaluation the same frozen protocol ran again on the test slice, each time changing one setting
(unattended queues, not shipped, running `python -m camlog.agent_cli` with the settings of `make agent-test`):

| run | effort | frames | arms | when | records |
|---|---|---|---|---|---|
| main (Table 1) | medium | 3 | view, full, expert | 2026-12-01 | `results/agent/test__opus_med.*` |
| high effort | high | 3 | view, full, expert | 2026-12-03 | `results/agent/test__opus_high.*` |
| low effort | low | 3 | expert | 2026-12-03 to 12-05 | `results/agent/test__opus_low.*` |
| one frame | medium | the middle one | expert | 2026-12-05 to 12-06 | `results/agent/test__opus_med_single.*` |

Nothing was selected on these runs. Every run is compared with the main run on identical questions: same clips,
same option orders, same prompts apart from the one setting. One score per clip, 95 % CIs from 10 000
clip-bootstrap resamples; the four effort tests against medium are Holm-adjusted as one family.

## Reasoning effort

1. **At low effort Opus mostly answers without looking.** The harness rejects an answer given without viewing a
   frame (the answer cannot have used the image) and retries the call. At low effort, only 0.395<!-- num:efft_cov_low --> of the questions got
   a valid answer, after 13173<!-- num:efft_cov_low_sessions --> CLI sessions for 1176 questions (the harness retries a rejected call, and the queue resumed
   the unanswered questions twice); the first session was valid for 0.104<!-- num:efft_cov_low_first --> of them. The medium and high runs needed
   one session per question (`effort_test.md`, Coverage). Every rejected final
   session had called the specialist and `frame_stats` (share 1.000<!-- num:efft_low_failed_spec -->): low effort reads the specialist's verdict and
   the frame statistics and answers from them. It looked far more often on not-Log clips (0.853<!-- num:efft_cov_low_notlog --> of their curve
   questions answered) than on Log clips (0.351<!-- num:efft_cov_low_log -->).
2. **As a protocol, low effort fails.** Scoring a question without a valid answer as wrong, as for every other
   run, low effort reaches 0.075 [0.049, 0.104]<!-- num:efft_acc_low_expert --> with the specialist, −0.155 [−0.196, −0.115]<!-- num:efft_pair_low --> below medium (Holm p = 0.0004<!-- num:efft_pair_low_holm -->).
3. **When low effort does look, it answers like medium.** On the 186<!-- num:efft_pair_low_answered_n --> Log questions both runs answered, low − medium
   is −0.008 [−0.041, +0.023]<!-- num:efft_pair_low_answered --> and the two give the same answer 82 %<!-- num:efft_same_low --> of the time. These questions are the ones low effort
   chose to look at, so this is not a random sample: its accuracy on them, 0.211 [0.143, 0.282]<!-- num:efft_acc_low_answered --> over 133<!-- num:efft_acc_low_answered_n_log --> Log clips, is
   not comparable with the 0.230<!-- num:acc_opus_expert --> of Table 1.
4. **High effort does not change accuracy.** Log accuracy at high effort: 0.092 [0.062, 0.126]<!-- num:efft_acc_high_view --> frames only,
   0.183 [0.142, 0.226]<!-- num:efft_acc_high_full --> with tools, 0.234 [0.187, 0.283]<!-- num:efft_acc_high_expert --> with the specialist (medium: 0.104<!-- num:acc_opus_view -->, 0.166<!-- num:acc_opus_full -->, 0.230<!-- num:acc_opus_expert -->).
   Paired high − medium: −0.011 [−0.038, +0.013]<!-- num:efft_pair_view -->, +0.017 [−0.009, +0.045]<!-- num:efft_pair_full -->, +0.004 [−0.021, +0.028]<!-- num:efft_pair_expert -->
   (Holm p 0.84<!-- num:efft_pair_view_holm -->, 0.76<!-- num:efft_pair_full_holm -->, 0.84<!-- num:efft_pair_expert_holm -->). The CIs exclude gains above 0.05 in every arm. This confirms the dev pilot on
   about four times as many clips.
5. **High effort changes answers, not outcomes.** On the same Log question, medium and high give the same answer
   only 67 %<!-- num:efft_same_view --> (frames only), 64 %<!-- num:efft_same_full --> (tools) and 78 %<!-- num:efft_same_expert --> (specialist) of the time; the questions high effort wins and
   loses cancel out. A single run at either effort therefore carries answer-level noise of this size, which the
   clip bootstrap does not see.
6. **The failure modes are effort-independent.** With tools the S-Log3 share on Log clips is 0.547<!-- num:efft_prior_high_full --> at high
   effort vs 0.513<!-- num:efft_prior_med_full --> at medium, no probe call abstains at either effort (0.000<!-- num:efft_absent_high_full -->), and not-Log recall with the
   specialist stays high (0.897<!-- num:efft_notlog_high_expert -->).
7. **Cost grows with effort, more with more tools.** Per answered call with the specialist: 0.056<!-- num:efft_cost_low_expert --> USD at low,
   0.100<!-- num:efft_cost_med_expert --> at medium, 0.177<!-- num:efft_cost_high_expert --> at high (CLI list-price equivalent; the runs used a subscription). Median thinking tokens:
   94<!-- num:efft_think_low_expert -->, 368<!-- num:efft_think_med_expert -->, 1020<!-- num:efft_think_high_expert -->; median tool calls 4<!-- num:efft_tools_low_expert -->, 6<!-- num:efft_tools_med_expert -->, 10<!-- num:efft_tools_high_expert -->; median latency 17.8<!-- num:efft_lat_low_expert -->, 23.7<!-- num:efft_lat_med_expert -->, 33.0<!-- num:efft_lat_high_expert --> s. Paired ratios over
   identical calls, against medium: low 0.59<!-- num:efft_ratio_cost_low -->× the cost and 0.29<!-- num:efft_ratio_think_low -->× the thinking tokens; high 1.77<!-- num:efft_ratio_cost_expert -->× the cost,
   2.87<!-- num:efft_ratio_think_expert -->× the thinking tokens and 1.72<!-- num:efft_ratio_tools_expert -->× the tool calls, 1.44<!-- num:efft_ratio_lat_expert -->× the latency (209<!-- num:efft_total_high_expert --> vs 118<!-- num:efft_total_med_expert --> USD for the 1176-call arm).
   Frames only, high effort costs 1.04<!-- num:efft_ratio_cost_view -->× (thinking 1.46<!-- num:efft_ratio_think_view -->×); with tools alone 1.50<!-- num:efft_ratio_cost_full -->× (0.182<!-- num:efft_cost_high_full --> vs 0.121<!-- num:efft_cost_med_full --> USD per call).
   Low effort's saving is per valid answer only: every rejected session costs too (the last one per record
   averaged 0.029<!-- num:efft_low_failed_cost --> USD), and the run needed many of them.

## Frame input

8. **One frame instead of three costs nothing measurable.** With the specialist at medium effort, the middle
   frame alone scores 0.219 [0.172, 0.266]<!-- num:frm_acc_single --> against 0.230 [0.185, 0.279]<!-- num:frm_acc_k3 --> with three frames; paired −0.011 [−0.042, +0.019]<!-- num:frm_pair -->
   (p = 0.54<!-- num:frm_pair_p -->), so the CI excludes losses larger than about 0.04. The answer is the same on 75 %<!-- num:frm_same --> of Log questions,
   a change rate like that of high effort. Not-Log recall stays at 0.914<!-- num:frm_notlog_single -->; the S-Log3 share on Log clips is
   0.087<!-- num:frm_prior_single --> instead of 0.058<!-- num:frm_prior_k3 -->. One frame needs 0.77<!-- num:frm_ratio_tools -->× the tool calls, 0.80<!-- num:frm_ratio_cost -->× the cost (0.080<!-- num:frm_cost_single --> USD per call) and 0.83<!-- num:frm_ratio_lat -->× the latency.

## Recommendation

Keep medium effort. Low effort costs 0.59<!-- num:efft_ratio_cost_low -->× as much per valid answer but skips the frame on most questions, so the
harness cannot get answers from it; high effort costs 1.77<!-- num:efft_ratio_cost_expert -->× for no gain. Three frames are not needed for accuracy with
the specialist: a single frame would cut cost by a fifth at no measurable loss, but the test protocol stays as
preregistered. Our interpretation is that the bottleneck is evidence in the frame rather than reasoning or the
number of frames: on the benchmark's colour-chart clips the same medium-effort tools reach 0.700<!-- num:gen_chart_full -->
([findings_generalisation.md](findings_generalisation.md)). Those are different clips (one frame, a chart in view), so
this is not a controlled comparison with the test slice.

![Log accuracy (left) and mean cost per answered call (right) of Opus at low, medium and high effort on the test slice](figures/effort_test.png)

## Caveats

- **Runs on different days.** The four runs span 2026-12-01 to 12-06 through the same Claude Code CLI version (the
  traces of the three effort runs record it; `effort_traces.md`). Opus is a served model, so any change between
  the days is part of each difference.
- **One run per setting, some on one arm.** Findings 5 and 8 show that answers move between runs; a second
  medium run would measure that noise directly. Low effort and the single frame ran only the expert arm (the
  headline arm), so how the frames-only and tools arms react to them is unknown; on charts, where the tools arm
  matters most, the input is one frame anyway.
- **The frame-viewing check is the harness's rule.** `camlog.agent_cli` rejects an answer given without a
  `view_frame` call, because the question is about the frames. A harness that puts the frames into the prompt
  would get an answer at low effort every time; how good those answers are is not measured here. The rejected
  sessions' answers are not recorded, only their tools and cost.
- **Cost is the CLI's list-price estimate** for subscription calls, not an invoice. Latency is wall-clock per call
  (CLI start-up, model and tool time) over calls that needed one attempt and finished within 1500 s. Each record
  keeps the cost of its last session only, so the low-effort run's total spend is not known.
- **Token counts** come from the CLI's session totals; the medians of thinking tokens per call are in
  `docs/stats/effort_traces.md`, which also summarises the rejected low-effort sessions apart.
