# Findings: reasoning effort on the test slice (Claude Opus 5.5)

Source: `docs/stats/effort_test.md` / `effort_test.json` (`make followup`, i.e. `python -m camlog.followup effort`)
and `docs/stats/effort_traces.md` / `effort_traces.json` (`python -m camlog.followup traces`, from the per-call
traces, which are not shipped), figure `docs/figures/effort_test.png`. Report: Section 6.6, Table F2.

**What ran.** The test protocol uses medium effort, chosen on dev (report Table D3). After the main evaluation the
same frozen protocol ran once more on the test slice at high effort, all three arms with both option orders
(an unattended queue, not shipped, running `python -m camlog.agent_cli` with the settings of `make agent-test` and
`--effort high`; 3528 calls, every arm complete, no errors, same Claude Code CLI version as the
medium run). Nothing was selected on it. Medium and high are compared on identical questions: same clips, same
option orders, same prompts apart from the effort setting. One score per clip, 95 % CIs from 10 000
clip-bootstrap resamples; the three high − medium tests are Holm-adjusted as one family.

1. **High effort does not change accuracy.** Log accuracy at high effort: 0.092 [0.062, 0.126]<!-- num:efft_acc_high_view --> frames only,
   0.183 [0.142, 0.226]<!-- num:efft_acc_high_full --> with tools, 0.234 [0.187, 0.283]<!-- num:efft_acc_high_expert --> with the specialist (medium: 0.104<!-- num:acc_opus_view -->, 0.166<!-- num:acc_opus_full -->, 0.230<!-- num:acc_opus_expert -->).
   Paired high − medium: −0.011 [−0.038, +0.013]<!-- num:efft_pair_view -->, +0.017 [−0.009, +0.045]<!-- num:efft_pair_full -->, +0.004 [−0.021, +0.028]<!-- num:efft_pair_expert -->
   (Holm p 0.84<!-- num:efft_pair_view_holm -->, 0.76<!-- num:efft_pair_full_holm -->, 0.84<!-- num:efft_pair_expert_holm -->). The CIs exclude gains above 0.05 in every arm. This confirms the dev pilot on
   about four times as many clips.
2. **It changes answers, not outcomes.** On the same Log question, medium and high give the same answer only
   67 %<!-- num:efft_same_view --> (frames only), 64 %<!-- num:efft_same_full --> (tools) and 78 %<!-- num:efft_same_expert --> (specialist) of the time; the questions high effort wins and
   loses cancel out. A single run at either effort therefore carries answer-level noise of this size, which the
   clip bootstrap does not see.
3. **The failure modes are effort-independent.** With tools the S-Log3 share on Log clips is 0.547<!-- num:efft_prior_high_full --> at high
   effort vs 0.513<!-- num:efft_prior_med_full --> at medium, no probe call abstains at either effort (0.000<!-- num:efft_absent_high_full -->), and not-Log recall with the
   specialist stays high (0.897<!-- num:efft_notlog_high_expert -->).
4. **The extra thinking is paid for, more with more tools.** Paired ratios, high over medium, over identical calls:
   cost 1.04<!-- num:efft_ratio_cost_view -->× frames only, 1.50<!-- num:efft_ratio_cost_full -->× with tools, 1.77<!-- num:efft_ratio_cost_expert -->× with the specialist; thinking tokens 1.46<!-- num:efft_ratio_think_view -->× frames only
   and 2.87<!-- num:efft_ratio_think_expert -->× with the specialist. With the specialist, high effort makes a median 10<!-- num:efft_tools_high_expert --> tool calls instead of 6<!-- num:efft_tools_med_expert -->
   (1.72<!-- num:efft_ratio_tools_expert -->× in total), takes a median 33.0<!-- num:efft_lat_high_expert --> s instead of 23.7<!-- num:efft_lat_med_expert --> s (1.44<!-- num:efft_ratio_lat_expert -->× in total), and costs 0.177<!-- num:efft_cost_high_expert --> instead of
   0.100<!-- num:efft_cost_med_expert --> USD per call: 209<!-- num:efft_total_high_expert --> vs 118<!-- num:efft_total_med_expert --> USD for the 1176-call arm (CLI list-price equivalent; the runs used a
   subscription). With tools alone: 0.182<!-- num:efft_cost_high_full --> vs 0.121<!-- num:efft_cost_med_full --> USD per call.
5. **Recommendation:** keep medium effort. Our interpretation is that the bottleneck is evidence in the frame rather
   than reasoning: on the benchmark's colour-chart clips the same medium-effort tools reach 0.700<!-- num:gen_chart_full -->
   ([findings_generalisation.md](findings_generalisation.md)). Those are different clips (one frame, a chart in view), so
   this is not a controlled comparison with the test slice.

![Log accuracy (left) and mean cost per call (right) of Opus at medium and high effort on the test slice](figures/effort_test.png)

## Caveats

- **Two runs two days apart.** Medium ran on 2026-12-01, high on 2026-12-03, both through the same CLI version
  (each trace records it; `effort_traces.md`). Opus is a served model, so any change between the two days is part
  of the difference; with no difference found, this does not change the conclusion.
- **One run per effort.** Finding 2 shows that answers move between runs; a second medium run would measure that
  noise directly. Low effort ran later and only partly (`STATUS.md`, run E5); it is not analysed here.
- **Cost is the CLI's list-price estimate** for subscription calls, not an invoice. Latency is wall-clock per call
  (CLI start-up, model and tool time) over calls that needed one attempt and finished within 1500 s.
- **Token counts** come from the CLI's session totals; the medians of thinking tokens per call are in
  `docs/stats/effort_traces.md` (with the specialist: 368<!-- num:efft_think_med_expert --> at medium, 1020<!-- num:efft_think_high_expert --> at high).
