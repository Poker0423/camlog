# Findings on the dev slice: Claude Opus 5.5 vs GPT-6.2 Sol

Source: `docs/stats/dev.md` / `dev.json` and the order-matched variant `docs/stats/dev_r0.md` / `dev_r0.json`,
written by `make analysis-dev` (`python -m camlog.analysis --split dev ... --usage`; command below). Figures:
[accuracy](figures/dev_accuracy_ci.png), [paired differences](figures/dev_paired_differences.png),
[confusions](figures/dev_confusions.png), [latency / tool calls / tokens](figures/dev_usage.png).

**Read this as a pilot, not a result.**

- **Small slice:** real_dev has 84<!-- num:dev_n_clips --> clips, 65<!-- num:dev_n_log --> of them Log and 19<!-- num:dev_n_notlog --> graded not-Log. One clip moves a Log accuracy by
  0.015, and 95 % CIs (10 000<!-- num:dev_bootstrap --> clip-bootstrap resamples) are about ±0.09 wide.
- **Unequal option orders:** Opus ran both option orders and Sol only one (order 0, with the same option list
  as Opus's order 0). A Sol clip score is 0 or 1, while an Opus clip score averages two calls. That adds
  order noise to Sol's estimate: Opus gives the same answer in both orders on only 0.71<!-- num:dev_rotcons_opus_full --> (tools) to
  0.86<!-- num:dev_rotcons_opus_expert --> (tools + specialist) of clips. `dev_r0` compares the two models on order 0 only, where both got
  identical prompts.
- **Tuned on dev:** the prompts, the tools and the specialist's configuration were chosen on this slice
  (`docs/architecture.md`, "Dev/test protocol"), so absolute dev numbers are optimistic. Sol ran the same
  frozen protocol (prompt v5, medium effort) without changes.
- **Many tests:** 15<!-- num:dev_n_pairs --> paired tests share one Holm correction. On this slice, only one difference
  survives it.
- **Test slice:** Sol's held-out test run (all three arms) is analysed in [findings_test.md](findings_test.md),
  findings 9-12. There no Sol − Opus difference is detected with tools or with the specialist, and its specialist gain does not survive
  the Holm correction; its frames-only lead over Opus and its loss from the tools, not significant here, hold on
  test.

## Accuracy on the 65 Log clips (95 % CI)

| arm | Claude Opus 5.5 (2 orders) | GPT-6.2 Sol (1 order) |
|---|---|---|
| frames only (`view`) | 0.100 [0.038, 0.169]<!-- num:dev_acc_opus_view --> | 0.185 [0.092, 0.277]<!-- num:dev_acc_sol_view --> |
| + measurement tools (`full`) | 0.177 [0.100, 0.262]<!-- num:dev_acc_opus_full --> | 0.108 [0.046, 0.185]<!-- num:dev_acc_sol_full --> |
| + tools + specialist (`expert`) | 0.223 [0.131, 0.323]<!-- num:dev_acc_opus_expert --> | 0.292 [0.185, 0.400]<!-- num:dev_acc_sol_expert --> |

For reference on the same clips: the specialist alone (3 seeds) gets 0.195 [0.113, 0.287]<!-- num:dev_acc_specialist -->, and the formula
baseline 0.062 [0.015, 0.123]<!-- num:dev_acc_formula -->. That baseline is the dev part of the training-free run over all real clips,
`runs/baseline/real__formula.jsonl`.

## What the comparison shows

1. **Sol gains the most from the specialist tool, and this is the only difference that survives Holm.**
   Sol + specialist vs Sol + tools: +0.185 [0.092, 0.277]<!-- num:dev_pair_sol_expert_full --> (p_Holm = 0.0015<!-- num:dev_pair_sol_expert_full_holm -->). The specialist arm is right on
   12<!-- num:dev_pair_sol_expert_full_better --> clips where the tools-only arm is wrong, and the reverse happens on 0<!-- num:dev_pair_sol_expert_full_worse --> clips. Sol follows the specialist on 78 %<!-- num:dev_sol_expert_agrees --> of
   Log calls. In its 14<!-- num:dev_sol_expert_disagree --> disagreements Sol was right 6<!-- num:dev_sol_expert_disagree_llm --> times and the specialist 0<!-- num:dev_sol_expert_disagree_spec --> times. Opus agrees on 75 %<!-- num:dev_opus_expert_agrees -->,
   with 7<!-- num:dev_opus_expert_disagree_llm --> vs 4<!-- num:dev_opus_expert_disagree_spec --> disagreements won.
2. **No model is clearly better.** Sol − Opus, paired on the same clips:
   - frames only: +0.085 [−0.008, 0.185]<!-- num:dev_pair_view --> (p = 0.098<!-- num:dev_pair_view_p -->)
   - with tools: −0.069 [−0.177, 0.031]<!-- num:dev_pair_full --> (p = 0.19<!-- num:dev_pair_full_p -->)
   - with tools + specialist: +0.069 [0.000, 0.146]<!-- num:dev_pair_expert --> (p = 0.069<!-- num:dev_pair_expert_p -->, p_Holm = 0.69<!-- num:dev_pair_expert_holm -->; 8<!-- num:dev_pair_expert_better --> clips Sol better, 2<!-- num:dev_pair_expert_worse --> Opus better)

   On order 0 only (`dev_r0`, identical prompts) the picture is the same: +0.062 [−0.046, 0.169]<!-- num:dev_r0_pair_view -->,
   −0.077 [−0.185, 0.015]<!-- num:dev_r0_pair_full -->, and +0.077 [0.000, 0.154]<!-- num:dev_r0_pair_expert --> (p = 0.066<!-- num:dev_r0_pair_expert_p -->). So the expert-arm gap is
   suggestive at most, and the slice is too small to rank the models.
3. **The two models react to the measurement tools in opposite directions.**
   - **Opus** improves with tools, +0.077 [0.008, 0.154]<!-- num:dev_pair_opus_full_view --> (p = 0.033<!-- num:dev_pair_opus_full_view_p -->, p_Holm = 0.39<!-- num:dev_pair_opus_full_view_holm -->). As on the test
     slice, its tools-only answers lean on S-Log3: recall 0.92<!-- num:dev_recall_slog3_opus_full --> for S-Log3 but 0.14<!-- num:dev_recall_dlog_opus_full --> for D-Log.
   - **Sol** gets worse with tools, −0.077 [−0.154, −0.015]<!-- num:dev_pair_sol_full_view --> (p = 0.010<!-- num:dev_pair_sol_full_view_p -->, p_Holm = 0.13<!-- num:dev_pair_sol_full_view_holm -->). The tools make it
     abstain: it answers "undetermined" in 29<!-- num:dev_sol_full_undet_on_log --> of 65 Log curve calls (45 %<!-- num:dev_sol_full_top_share --> of them, its most common
     answer), and its S-Log3 recall drops to 0.00<!-- num:dev_recall_slog3_sol_full -->. Its top-2 accuracy stays at 0.308<!-- num:dev_top2_sol_full -->, level with Opus's
     0.300<!-- num:dev_top2_opus_full -->, so the right curve is often still among its two candidates when it declines to choose. Sol with
     tools also has the highest D-Log recall, 0.45<!-- num:dev_recall_dlog_sol_full -->.
4. **Sol abstains, but not selectively.** The abstention probe removes the true curve from the options, so
   "undetermined" is the correct answer there. No Opus arm abstains on it (tools arm: 0.000<!-- num:dev_absent_opus_full --> of 130
   calls). Sol abstains in 0.200<!-- num:dev_absent_sol_view --> (frames only), 0.508<!-- num:dev_absent_sol_full --> (tools) and 0.154<!-- num:dev_absent_sol_expert --> (tools + specialist) of
   its 65<!-- num:dev_absent_n_sol --> probe calls. With tools, though, it abstains almost as often when the true curve *is* offered
   (finding 3). Its abstention therefore barely separates the two cases and is not yet usable as a reject option.
5. **Sol misses fewer graded (not-Log) clips.** Not-Log recall without the specialist:
   - frames only: Sol 0.947<!-- num:dev_notlog_recall_sol_view -->, Opus 0.684<!-- num:dev_notlog_recall_opus_view -->
   - with tools: Sol 0.789<!-- num:dev_notlog_recall_sol_full -->, Opus 0.684<!-- num:dev_notlog_recall_opus_full -->

   With 19 negatives these CIs are very wide (see `docs/stats/dev.md`).

## Cost, latency and tool use

Per call, over both tasks (`curve` + `curve_absent`; source: the "Latency, tool use, tokens and cost" table of
`docs/stats/dev.md`, figure [dev_usage.png](figures/dev_usage.png)):

| | Opus view | Opus tools | Opus expert | Sol view | Sol tools | Sol expert |
|---|---|---|---|---|---|---|
| median latency (s) | 15.7<!-- num:dev_lat_opus_view --> | 23.4<!-- num:dev_lat_opus_full --> | 22.7<!-- num:dev_lat_opus_expert --> | 68.6<!-- num:dev_lat_sol_view --> | 42.0<!-- num:dev_lat_sol_full --> | 45.5<!-- num:dev_lat_sol_expert --> |
| median tool calls | 3 | 6<!-- num:dev_tools_opus_full --> | 5<!-- num:dev_tools_opus_expert --> | 3 | 31<!-- num:dev_tools_sol_full --> | 29<!-- num:dev_tools_sol_expert --> |
| mean cost (USD, CLI list-price estimate) | 0.069<!-- num:dev_cost_opus_view --> | 0.118<!-- num:dev_cost_opus_full --> | 0.096<!-- num:dev_cost_opus_expert --> | not recorded | not recorded | not recorded |

- **Tool use:** Sol calls the tools about five times as often as Opus. Its tools arm averages 15.4<!-- num:dev_decode_sol_full -->
  `decode_region` and 12.1<!-- num:dev_sample_sol_full --> `sample_region` calls per answer, two tools Opus barely uses. One Sol call
  (R196, `curve`, tools arm) made 1100<!-- num:dev_tools_sol_full_max --> tool calls, mostly `sample_region`. The Opus maximum is 11<!-- num:dev_tools_opus_full_max -->.
- **Tokens:** median input tokens per call with tools are 120168<!-- num:dev_tok_sol_full --> (Sol) vs 25320<!-- num:dev_tok_opus_full --> (Opus). These
  are session totals as each CLI reports them, and the two count cached prompt tokens differently
  (`camlog.analysis.tokens`), so compare orders of magnitude, not digits. In the frames-only arm Sol writes
  longer answers than with tools (median output 2547<!-- num:dev_out_sol_view --> vs 1178<!-- num:dev_out_sol_full --> tokens), which matches its higher latency
  there.
- **Cost:** the Codex CLI reports no price, so there is no dollar figure for Sol. Both runs used subscriptions,
  so the Opus figure is an equivalent list price, not money spent.
- **Latency caveat:** latency is wall-clock per call and includes CLI start-up and the local tool server. Calls
  that needed a retry, and single-attempt calls slower than the 1500 s timeout, are left out of the medians. The
  slow ones are usage-cap pauses of the subscription, which the runner times inside the call. That excludes
  2<!-- num:dev_waited_sol_view --> (frames only) and 4<!-- num:dev_waited_sol_full --> (tools) Sol calls, plus the 5<!-- num:dev_retried_sol_expert --> retried expert calls. Opus had none.

## Coverage and errors

Coverage of both runs is complete, with nothing dropped or imputed:

- **Opus:** 2 orders × (84 `curve` + 65 `curve_absent`) per arm.
- **Sol:** 1 order, 149<!-- num:dev_sol_records --> records per arm.

No record has an error, an unparsed reply or a missing answer, and there are no duplicates (coverage table in
`docs/stats/dev.md`). Five Sol expert calls failed once and succeeded on the retry; the runner keeps the
successful attempt. The full Sol run is shipped label-free in `results/agent/dev__sol_med.{jsonl,sealed}` (447
records). `camlog.results verify` reports 0 differences from the original, and the analysis on the restored
file reproduces `docs/stats/dev.md` byte for byte.

## Reproduce

```bash
make analysis-dev FIGURES=docs/figures      # restores results/agent/, then the two commands below and the figures
python -m camlog.analysis --split dev \
    --agent runs/agent/dev__opus_med.jsonl runs/agent/dev__sol_med.jsonl \
    --formula runs/baseline/real__formula.jsonl --only-clips splits/real_dev.jsonl \
    --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \
    --usage --out runs/analysis/dev                    # add --rotation 0 --out runs/analysis/dev_r0
python -m camlog.figures runs/analysis/dev.json --split dev --prefix dev_ --out docs/figures
```

`--only-clips` is needed because the formula file covers all 407 real clips. Without it, the test clips would
enter the clip set.
