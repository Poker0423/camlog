# Findings on the held-out real test slice (for the report)

Source: `docs/stats/test.md` / `test.json` (`python -m camlog.analysis`), figures in `docs/figures/`.
265<!-- num:test_n_log --> Log clips + 58<!-- num:test_n_notlog --> graded not-Log clips, never used for tuning. One score per clip (mean over 2 option orders for
Opus, over 3 seeds for the specialist); 95 % CIs from 10 000<!-- num:test_bootstrap --> clip-bootstrap resamples; differences are paired.
p is the two-sided paired bootstrap p; p_Holm is Holm-Bonferroni adjusted over the 9<!-- num:test_n_pairs --> paired tests of
`docs/stats/test.md` (all reported, none dropped).

1. **Tools help, and the specialist as a tool gives the largest gain.** Opus Log accuracy: view only 0.104 [0.072, 0.138]<!-- num:acc_opus_view -->
   → measurement tools 0.166 [0.128, 0.206]<!-- num:acc_opus_full --> → tools + specialist 0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->. Frames only → tools is
   +0.062<!-- num:pair_full_view --> (p = 0.0016<!-- num:pair_full_view_p -->, p_Holm = 0.010<!-- num:pair_full_view_holm -->) and frames only → tools + specialist is +0.126<!-- num:pair_expert_view --> (p = 0.0001<!-- num:pair_expert_view_p -->,
   p_Holm = 0.0009<!-- num:pair_expert_view_holm -->). The middle step, tools → tools + specialist (+0.064<!-- num:pair_expert_full -->, p = 0.027<!-- num:pair_expert_full_p -->), does **not** survive the
   Holm correction (p_Holm = 0.081<!-- num:pair_expert_full_holm -->), so "the specialist adds to the measurement tools" is suggestive, not
   established.
2. **A classifier trained only on synthetic renders transfers to real footage.** Specialist (3 seeds)
   0.170 [0.133, 0.211]<!-- num:acc_specialist --> vs the formula baseline 0.087<!-- num:acc_formula --> (+0.083<!-- num:pair_specialist_formula -->, p = 0.0016<!-- num:pair_specialist_formula_p -->, p_Holm = 0.010<!-- num:pair_specialist_formula_holm -->), and it detects graded
   not-Log footage at 0.97<!-- num:notlog_recall_specialist --> recall. It matches Opus with measurement tools (+0.004<!-- num:pair_specialist_full -->, p = 0.91<!-- num:pair_specialist_full_p -->) at a tiny fraction of
   the cost, on CPU. Its edge over Opus frames-only (+0.066<!-- num:pair_specialist_view -->, p = 0.020<!-- num:pair_specialist_view_p -->) does not survive Holm (p_Holm = 0.079<!-- num:pair_specialist_view_holm -->).
3. **The LLM adds value over the tool it is given.** Opus + specialist beats the exact checkpoint it was offered by
   +0.072<!-- num:pair_expert_seed0 --> (p = 0.0002<!-- num:pair_expert_seed0_p -->, p_Holm = 0.0016<!-- num:pair_expert_seed0_holm -->; 33<!-- num:pair_expert_seed0_better --> clips better vs 5<!-- num:pair_expert_seed0_worse --> worse). It follows the specialist 69 %<!-- num:expert_agrees_specialist --> of the time; when they disagree the
   LLM is right 47<!-- num:expert_disagree_llm_right --> times and the specialist 9<!-- num:expert_disagree_specialist_right --> times (106<!-- num:expert_disagree_both_wrong --> both wrong).
4. **Without evidence, Opus answers by prior: "S-Log3".** View-only and tools-only Opus answer S-Log3 for 45 %<!-- num:top_share_opus_view --> and
   51 %<!-- num:top_share_opus_full --> of Log clips (gold share 9 %), prediction entropy 2.0<!-- num:entropy_opus_view --> / 2.4<!-- num:entropy_opus_full --> bits. With the specialist the answer
   distribution flattens (top share 14 %<!-- num:top_share_opus_expert -->, 3.75<!-- num:entropy_opus_expert --> bits) and S-Log3 stops absorbing errors.
5. **Zero abstention.** When the true curve is removed from the options, no Opus arm ever answers
   "undetermined" (0 of 530<!-- num:absent_calls_opus_view --> calls per arm); it picks S-Log3 / D-Log M instead. Tools do not fix calibration.
6. **Measurement tools hurt not-Log detection** (recall 0.70<!-- num:notlog_recall_opus_view --> view → 0.53<!-- num:notlog_recall_opus_full --> tools; Opus calls graded footage
   "D-Log M" 43 % of the time once it measures a lifted black level). The specialist restores it (0.92).
7. **Hard pairs are hard for everyone:** the D-Log / D-Log M, Apple Log / Apple Log 2 and F-Log2 / F-Log2 C families,
   and curves with few test clips (Kine Log3 n = 4, Nikon N-Log n = 10) have wide per-curve uncertainty;
   report per-curve recall only as descriptive.
8. **Seed variance is large relative to effects:** specialist seeds 0.158<!-- num:acc_seed0 --> / 0.166<!-- num:acc_seed1 --> / 0.185<!-- num:acc_seed2 --> (95 % CI half-widths 0.043–0.047). Two later
   seeds of the same frozen config (evaluated once, nothing tuned) widen the range to 0.143<!-- num:spread_test_acc_min --> – 0.196<!-- num:spread_test_acc_max -->: over five seeds the
   mean is 0.170<!-- num:spread_test_acc_mean --> with sd 0.021<!-- num:spread_test_acc_sd --> ([docs/tables/seed_spread.md](tables/seed_spread.md)), so the 3-seed headline mean is not a lucky draw. Always
   report the seed mean; single-seed comparisons are not reliable.

Caveats: Claude results run through the Claude Code CLI backend (frames via an MCP `view_frame` tool), not the
paper's raw API path; both rotations share the same frames, so CIs resample clips, not calls. This page
covers Opus only. The GPT-6.2 Sol comparison on the dev slice (one option order) is in
[findings_dev.md](findings_dev.md); its test-slice run is merged separately.

Multiple comparisons: the 9 paired tests share the same clips; `docs/stats/test.md` reports each raw bootstrap p
next to its Holm-Bonferroni adjusted value (Holm, S. (1979). A Simple Sequentially Rejective Multiple Test
Procedure. *Scandinavian Journal of Statistics* 6(2), 65-70).
