# Findings on the held-out real test slice (for the report)

Source: `docs/stats/test.md` / `test.json` and `test_r0.md` / `test_r0.json` (`make analysis`, i.e.
`python -m camlog.analysis`), figures in `docs/figures/`.
265<!-- num:test_n_log --> Log clips + 58<!-- num:test_n_notlog --> graded not-Log clips, never used for tuning. One score per clip (mean over 2 option orders for
Opus, over 3 seeds for the specialist; GPT-6.2 Sol ran 1 order); 95 % CIs from 10 000<!-- num:test_bootstrap --> clip-bootstrap resamples;
differences are paired. p is the two-sided paired bootstrap p; p_Holm is Holm-Bonferroni adjusted over the 15<!-- num:test_n_pairs -->
paired tests of `docs/stats/test.md` (all reported, none dropped). The six Sol tests were fixed in
`camlog.analysis.DEFAULT_PAIRS` before Sol ran on test; adding them to Opus's nine raised every adjusted p but
changed no verdict at the 5 % level.

1. **Tools help, and the specialist as a tool gives the largest gain.** Opus Log accuracy: view only 0.104 [0.072, 0.138]<!-- num:acc_opus_view -->
   → measurement tools 0.166 [0.128, 0.206]<!-- num:acc_opus_full --> → tools + specialist 0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->. Frames only → tools is
   +0.062<!-- num:pair_full_view --> (p = 0.0016<!-- num:pair_full_view_p -->, p_Holm = 0.016<!-- num:pair_full_view_holm -->) and frames only → tools + specialist is +0.126<!-- num:pair_expert_view --> (p = 0.0001<!-- num:pair_expert_view_p -->,
   p_Holm = 0.0015<!-- num:pair_expert_view_holm -->). The middle step, tools → tools + specialist (+0.064<!-- num:pair_expert_full -->, p = 0.027<!-- num:pair_expert_full_p -->), does **not** survive the
   Holm correction (p_Holm = 0.162<!-- num:pair_expert_full_holm -->), so "the specialist adds to the measurement tools" is suggestive, not
   established.
2. **A classifier trained only on synthetic renders transfers to real footage.** Specialist (3 seeds)
   0.170 [0.133, 0.211]<!-- num:acc_specialist --> vs the formula baseline 0.087<!-- num:acc_formula --> (+0.083<!-- num:pair_specialist_formula -->, p = 0.0016<!-- num:pair_specialist_formula_p -->, p_Holm = 0.016<!-- num:pair_specialist_formula_holm -->), and it detects graded
   not-Log footage at 0.97<!-- num:notlog_recall_specialist --> recall. It matches Opus with measurement tools (+0.004<!-- num:pair_specialist_full -->, p = 0.91<!-- num:pair_specialist_full_p -->) at a tiny fraction of
   the cost, on CPU. Its edge over Opus frames-only (+0.066<!-- num:pair_specialist_view -->, p = 0.020<!-- num:pair_specialist_view_p -->) does not survive Holm (p_Holm = 0.139<!-- num:pair_specialist_view_holm -->).
3. **The LLM adds value over the tool it is given.** Opus + specialist beats the exact checkpoint it was offered by
   +0.072<!-- num:pair_expert_seed0 --> (p = 0.0002<!-- num:pair_expert_seed0_p -->, p_Holm = 0.0024<!-- num:pair_expert_seed0_holm -->; 33<!-- num:pair_expert_seed0_better --> clips better vs 5<!-- num:pair_expert_seed0_worse --> worse). It follows the specialist 69 %<!-- num:expert_agrees_specialist --> of the time; when they disagree the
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
9. **With tools, no difference between GPT-6.2 Sol and Opus is detected on the test slice.** Sol ran the frozen protocol once, on one option order
   (order 0), arms in the order `expert`, `full`, `view`, all three on all 323<!-- num:test_n_clips --> clips. Sol scores 0.151 [0.109, 0.196]<!-- num:acc_sol_full -->
   with tools and 0.223 [0.174, 0.275]<!-- num:acc_sol_expert --> with tools + specialist. Paired with Opus on the same option order (the
   identical prompt, `docs/stats/test_r0.md`), Sol − Opus is −0.011 [−0.064, +0.042]<!-- num:r0_pair_sol_opus_full --> with tools and +0.011 [−0.026, +0.049]<!-- num:r0_pair_sol_opus_expert -->
   with the specialist (p = 0.63<!-- num:r0_pair_sol_opus_expert_p -->, p_Holm = 1.0<!-- num:r0_pair_sol_opus_expert_holm -->); against Opus's 2-order mean it is −0.015<!-- num:pair_sol_opus_full --> and −0.008<!-- num:pair_sol_opus_expert -->. The CIs
   exclude differences larger than about 0.05 either way with the specialist. The dev pilot's Sol lead (+0.069
   with the specialist, `findings_dev.md`) does not reappear.
10. **From frames alone, Sol is far ahead of Opus, and tools make Sol worse.** Sol's frames-only arm scores
   0.238 [0.189, 0.291]<!-- num:acc_sol_view -->, the highest point estimate of any system on the test slice, against Opus's
   0.104<!-- num:acc_opus_view -->: +0.134 [+0.085, +0.185]<!-- num:pair_sol_opus_view --> (p_Holm = 0.0015<!-- num:pair_sol_opus_view_holm -->), and +0.140 [+0.087, +0.196]<!-- num:r0_pair_sol_opus_view --> on the identical order-0 prompt (p_Holm =
   0.0015<!-- num:r0_pair_sol_opus_view_holm -->; the two models give the same answer on only 21 %<!-- num:r0_agree_view --> of Log questions). Within Sol the order is the
   reverse of Opus's: tools cost −0.087 [−0.125, −0.053]<!-- num:pair_sol_full_view --> (p_Holm = 0.0015<!-- num:pair_sol_full_view_holm -->), and tools + specialist only recover
   that loss (vs frames only −0.015 [−0.075, +0.045]<!-- num:pair_sol_expert_view -->, p = 0.69<!-- num:pair_sol_expert_view_p -->). Both directions repeat the dev pilot (frames-only lead
   +0.085<!-- num:dev_pair_view -->, tools −0.077<!-- num:dev_pair_sol_full_view -->; neither survived Holm on 65<!-- num:dev_n_log --> Log clips) and now hold on 265<!-- num:test_n_log -->. The lead is narrow in where it
   comes from: frames-only Sol answers S-Log3 on 0.272<!-- num:slog3_share_sol_view --> of Log clips (gold share 0.091<!-- num:test_gold_slog3_share -->) and recalls D-Log
   (0.81<!-- num:recall_sol_view_dlog -->) and S-Log3 (0.71<!-- num:recall_sol_view_slog3 -->) far better than any other Log curve (`docs/stats/test.md`, per-curve recall, descriptive).
   Part of the S-Log3 recall is that prior; its D-Log answers, in contrast, are mostly right (confusion counts
   in `docs/stats/test.json`). With tools + specialist neither model's point estimate exceeds Sol from frames alone
   (that comparison is not among the 15 tests), so "tools help" is a statement about Opus, not about LLM agents
   in general.
11. **The specialist helps Sol's tool arm, but not significantly after correction.** Sol tools → tools + specialist is
   +0.072 [+0.015, +0.128]<!-- num:pair_sol_expert_full --> (p = 0.013<!-- num:pair_sol_expert_full_p -->, p_Holm = 0.107<!-- num:pair_sol_expert_full_holm -->); on dev this was the one difference that survived Holm. With
   the specialist, both models mostly follow it and therefore each other: they give the same answer on
   74 %<!-- num:r0_agree_expert --> of Log questions (21 %<!-- num:r0_agree_full --> with tools only). Sol follows the specialist on 82 %<!-- num:sol_expert_agrees_specialist --> of Log clips and, when
   they disagree, is right 21<!-- num:sol_expert_disagree_llm_right --> times against the specialist's 4<!-- num:sol_expert_disagree_specialist_right -->.
12. **Sol has a different failure mode: abstention, not S-Log3.** With tools only, Sol answers "undetermined" on
   0.449 [0.389, 0.509]<!-- num:undet_on_log_sol_full --> of Log clips although the true curve is offered, and on 0.434<!-- num:absent_sol_full --> of probe calls where it is not:
   its abstention does not separate a missing answer from a hard one. S-Log3 takes 0.136<!-- num:slog3_share_sol_full --> of its Log answers
   (gold share 0.091<!-- num:test_gold_slog3_share -->), against 51 %<!-- num:top_share_opus_full --> for Opus with tools. With the specialist Sol never answers "undetermined" on
   a normal question (0.000<!-- num:undet_on_log_sol_expert -->) and abstains on 0.121<!-- num:absent_sol_expert --> of probe calls: its abstentions then fall only on the probe, but it still names a
   wrong curve on most probe calls. From frames only Sol sits in between: "undetermined" on 0.260 [0.208, 0.313]<!-- num:undet_on_log_sol_view --> of
   Log clips with the true curve offered and on 0.264<!-- num:absent_sol_view --> of probe calls without it, again no separation. Sol also
   detects graded footage better than Opus (not-Log recall 0.983<!-- num:notlog_recall_sol_view --> from frames, 0.948<!-- num:notlog_recall_sol_full --> with tools, vs 0.534<!-- num:notlog_recall_opus_full --> for
   Opus with tools; descriptive, not tested).

Caveats: Claude results run through the Claude Code CLI backend (frames via an MCP `view_frame` tool), not the
paper's raw API path, and Sol through the Codex CLI; both rotations share the same frames, so CIs resample clips,
not calls. Each arm ran once, so run-to-run variance is not measured. Sol's arms ran in sequence between quota pauses
from 2026-12-02 to 2026-12-11 (`expert` first, `view` last; STATUS log of the queue) under the frozen protocol, while
Opus ran its three arms in one pass. The GPT-6.2 Sol dev pilot is in [findings_dev.md](findings_dev.md).

Multiple comparisons: the 15 paired tests share the same clips; `docs/stats/test.md` reports each raw bootstrap p
next to its Holm-Bonferroni adjusted value (Holm, S. (1979). A Simple Sequentially Rejective Multiple Test
Procedure. *Scandinavian Journal of Statistics* 6(2), 65-70).
