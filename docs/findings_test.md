# Findings on the held-out real test slice (for the report)

Source: `docs/stats/test.md` / `test.json` (`python -m camlog.analysis`), figures in `docs/figures/`.
265 Log clips + 58 graded not-Log clips, never used for tuning. One score per clip (mean over 2 option orders for
Opus, over 3 seeds for the specialist); 95 % CIs from 10 000 clip-bootstrap resamples; differences are paired.
p is the two-sided paired bootstrap p; p_Holm is Holm-Bonferroni adjusted over the 9 paired tests of
`docs/stats/test.md` (all reported, none dropped).

1. **Tools help, and the specialist as a tool helps most.** Opus Log accuracy: view only 0.104 [0.072, 0.138]
   → measurement tools 0.166 [0.128, 0.206] → tools + specialist 0.230 [0.185, 0.279]. Frames only → tools is
   +0.062 (p = 0.0016, p_Holm = 0.010) and frames only → tools + specialist is +0.126 (p = 0.0001,
   p_Holm = 0.0009). The middle step, tools → tools + specialist (+0.064, p = 0.027), does **not** survive the
   Holm correction (p_Holm = 0.081), so "the specialist adds to the measurement tools" is suggestive, not
   established.
2. **A classifier trained only on synthetic renders transfers to real footage.** Specialist (3 seeds)
   0.170 [0.133, 0.211] vs the formula baseline 0.087 (+0.083, p = 0.0016, p_Holm = 0.010), and it detects graded
   not-Log footage at 0.97 recall. It matches Opus with measurement tools (+0.004, p = 0.91) at a tiny fraction of
   the cost, on CPU. Its edge over Opus frames-only (+0.066, p = 0.020) does not survive Holm (p_Holm = 0.079).
3. **The LLM adds value over the tool it is given.** Opus + specialist beats the exact checkpoint it was offered by
   +0.072 (p = 0.0002, p_Holm = 0.0016; 33 clips better vs 5 worse). It follows the specialist 69 % of the time; when they disagree the
   LLM is right 47 times and the specialist 9 times (106 both wrong).
4. **Without evidence, Opus answers by prior: "S-Log3".** View-only and tools-only Opus answer S-Log3 for 45 % and
   51 % of Log clips (gold share 9 %), prediction entropy 2.0 / 2.4 bits. With the specialist the answer
   distribution flattens (top share 14 %, 3.75 bits) and S-Log3 stops absorbing errors.
5. **Zero abstention.** When the true curve is removed from the options, no Opus arm ever answers
   "undetermined" (0 of 530 calls per arm); it picks S-Log3 / D-Log M instead. Tools do not fix calibration.
6. **Measurement tools hurt not-Log detection** (recall 0.70 view → 0.53 tools; Opus calls graded footage
   "D-Log M" 43 % of the time once it measures a lifted black level). The specialist restores it (0.92).
7. **Hard pairs are hard for everyone:** the D-Log / D-Log M, Apple Log / Apple Log 2 and F-Log2 / F-Log2 C families,
   and curves with few test clips (Kine Log3 n = 4, Nikon N-Log n = 10) have wide per-curve uncertainty;
   report per-curve recall only as descriptive.
8. **Seed variance is large relative to effects:** specialist seeds 0.158 / 0.166 / 0.185 (CIs ±0.045). Always
   report the seed mean; single-seed comparisons are not reliable.

Caveats: Claude results run through the Claude Code CLI backend (frames via an MCP `view_frame` tool), not the
paper's raw API path; both rotations share the same frames, so CIs resample clips, not calls. GPT-6.2 Sol has
only a partial run on the dev slice (it stopped at the subscription's usage cap; `results/README.md`).

Multiple comparisons: the 9 paired tests share the same clips; `docs/stats/test.md` reports each raw bootstrap p
next to its Holm-Bonferroni adjusted value (Holm, S. (1979). A Simple Sequentially Rejective Multiple Test
Procedure. *Scandinavian Journal of Statistics* 6(2), 65-70).
