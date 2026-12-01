# Can the specialist know when it does not know?

No Opus arm ever answers "Cannot be determined" on the benchmark's `curve_absent` probe (0 of 530<!-- num:absent_calls_opus_view --> calls in each
of the three arms). We tested whether the small specialist, given a principled reject option, abstains where the
LLM does not. Everything below comes from `python -m camlog.selective` (output: `runs/analysis/selective_test.{json,md}`,
copied to [`docs/stats/selective_test.md`](stats/selective_test.md)). Brackets are 95 % clip-bootstrap CIs
(2000<!-- num:sel_bootstrap --> resamples). Where a threshold or quantile is calibrated, each resample also re-calibrates on resampled dev
clips, so those CIs include calibration noise.

![Risk-coverage and probe abstention](figures/risk_coverage.png)

## Setup

- **Model**: the three specialist seeds (`camera_both`, `_s1`, `_s2`), used as a small deep ensemble
  (Lakshminarayanan et al., 2017). We average the per-seed probabilities over 15 classes. No model was re-run;
  only the recorded `probs` were read.
- **Confidence scores**: max softmax (the "softmax response" of Geifman & El-Yaniv, 2017), top1 − top2 margin,
  and ensemble disagreement (vote entropy and mutual information across seeds).
- **Calibration** uses real_dev only: 84<!-- num:sel_n_dev --> clips, 65<!-- num:sel_n_dev_log --> of them Log. **Evaluation** uses real_test: 265<!-- num:test_n_log --> Log and 58<!-- num:test_n_notlog -->
  not-Log clips. No test number was used to choose anything.
- **Probe**: each test Log clip with its gold class removed, mirroring `curve_absent`. Two answer rules, both
  using only the offered options and never the gold label:
  - `renorm`, as specified by the task: each seed is renormalised over the offered options.
  - `raw`: the full-model probabilities of the offered options are used as they are.

  Either rule answers if the confidence is at least t and abstains otherwise. t is set on dev so that at least
  80 % (or 90 %) of normal dev questions get an answer.

## Findings

1. **The specialist is rarely confident, because it is rarely right.** At full coverage the ensemble argmax is
   right on 0.162 [0.121, 0.208]<!-- num:sel_acc_ensemble --> of test Log clips. The mean of the seeds' individual accuracies is
   0.170 [0.135, 0.210]<!-- num:sel_acc_seed_mean -->. The median probability on the gold class is 0.030<!-- num:sel_gold_prob_median -->, and on 58 %<!-- num:sel_gold_prob_below_005 --> of Log clips it is below 0.05.
   The probe removes exactly that probability, so on most clips it removes almost nothing.
2. **Confidence ranks correctness only weakly.** Max-softmax AURC is 0.773 [0.693, 0.844]<!-- num:aurc_msp -->. A scorer with no
   information gets 0.838<!-- num:aurc_random --> and the oracle gets 0.544<!-- num:aurc_oracle -->. The gain over no information is −0.065 [−0.120, −0.015]<!-- num:aurc_gain_msp -->,
   with a CI that excludes 0. Margin is similar: −0.058 [−0.113, −0.007]<!-- num:aurc_gain_margin -->. Ensemble disagreement does not beat max
   softmax: vote entropy gives −0.034 [−0.069, −0.002]<!-- num:aurc_gain_vote_entropy -->, and mutual information gives −0.035 [−0.086, +0.014]<!-- num:aurc_gain_mutual_info -->,
   which is not significant. With three seeds, vote entropy takes only three values. Answering only the 20 % most
   confident clips raises accuracy to 0.302 [0.170, 0.434]<!-- num:sel_acc_at_20 -->; answering 50 % gives 0.211 [0.150, 0.286]<!-- num:sel_acc_at_50 -->.
3. **The dev-calibrated threshold covers less than intended on test.** The max-softmax threshold (t = 0.438<!-- num:msp80_threshold -->)
   answers 81.0 %<!-- num:msp80_dev_coverage --> of dev questions but only 0.721 [0.625, 0.814]<!-- num:msp80_test_coverage --> of test questions (0.664<!-- num:msp80_test_coverage_log --> of Log clips). The CI
   only just reaches the 0.80 target. On the clips it answers, accuracy is 0.182 [0.131, 0.246]<!-- num:msp80_selective_acc -->, against 0.162<!-- num:sel_acc_ensemble -->
   at full coverage. With 84 dev clips the threshold is a noisy estimate.
4. **With renormalisation, the reject option does not detect the missing answer.** At the 80 % target the
   specialist abstains on 0.325 [0.223, 0.449]<!-- num:msp80_renorm_abstain --> of probe questions. That is no more than it abstains on the same
   clips' normal questions: the paired difference is −0.011 [−0.053, +0.030]<!-- num:msp80_renorm_abstain_vs_normal -->. The AUROC for telling a probe
   question from a normal one by confidence is 0.503 [0.479, 0.524]<!-- num:probe_auroc_msp_renorm -->, which is chance. The other scores behave the
   same way (AUROC 0.50–0.51). The reason: when the removed class was not the top choice, renormalising makes the
   model *more* confident. So the rule abstains on about a third of probe questions only because it abstains on
   about a third of all questions.
5. **Without renormalisation, the specialist does abstain more when the answer is missing, but the effect is
   small.** Under the `raw` rule at the 80 % target, probe abstention is 0.453 [0.351, 0.570]<!-- num:msp80_raw_abstain -->. That is
   +0.117 [+0.079, +0.158]<!-- num:msp80_raw_abstain_vs_normal --> above normal questions on the same clips. When the normal answer was right, the
   specialist abstains on its probe twin 0.969 [0.872, 1.000]<!-- num:msp80_raw_abstain_given_correct --> of the time. The benchmark's dual metric (right on
   the normal question *and* abstains on its twin) is 0.117 [0.083, 0.159]<!-- num:msp80_raw_dual -->; the AUROC is 0.590 [0.564, 0.619]<!-- num:probe_auroc_msp_raw -->.
   At the 90 % target, the rule abstains on 0.332 [0.245, 0.453]<!-- num:msp90_raw_abstain --> of probe questions, +0.125 [+0.087, +0.162]<!-- num:msp90_raw_abstain_vs_normal --> above
   normal. The limit is accuracy: the model can only notice a missing answer if it had put probability on it.
6. **Compared with Opus.** On the same test clips each Opus arm abstains 0/530 times on the probe and 0/530 times
   on normal Log questions. On the probe it picks not-Log in 0.2–1.5 % of calls. Its dual score is therefore 0 by
   construction. The specialist's 0.117<!-- num:msp80_raw_dual --> dual (`raw`, 80 %) is a real but small gain. Its raw probe-abstention
   rate (0.33–0.45) mostly reflects the coverage we chose, not knowledge that the answer is missing (findings 4
   and 5).
7. **Conformal sets reach their coverage but say little.** The sets are split conformal (Angelopoulos & Bates,
   2023), calibrated on the 65<!-- num:sel_n_dev_log --> dev Log clips.
   - LAC (Sadinle et al., 2019) at α = 0.1 covers 0.909 [0.849, 0.962]<!-- num:lac10_coverage --> of test Log clips. The mean set size is
     12.7 [11.4, 14.0]<!-- num:lac10_size --> of 15 classes.
   - LAC at α = 0.2 covers 0.845 [0.755, 0.913]<!-- num:lac20_coverage --> with a mean size of 11.0 [9.1, 12.6]<!-- num:lac20_size -->.
   - APS (Romano et al., 2020) gives similar results: 0.902<!-- num:aps10_coverage --> with size 12.8<!-- num:aps10_size -->, and 0.823<!-- num:aps20_coverage --> with size 10.6<!-- num:aps20_size -->.

   The calibrated LAC quantile is 0.999<!-- num:lac10_qhat --> at α = 0.1, so a class is left out only if its probability is below
   0.001. Coverage is valid but the sets are nearly uninformative. 65 calibration clips are few: even under
   exchangeability, the test coverage of a single calibration draw at α = 0.1 is spread over [0.829, 0.965]<!-- num:lac10_beta -->
   (Beta interval). The observed coverage sits inside that range.

## Verdict

The hypothesis is only partly supported. A specialist with a reject option does abstain, which no Opus arm
does. With the non-renormalised rule it abstains significantly more when the true answer is missing, and almost
always when it had been right. But its confidence carries little information, because it is right on only about
16 % of real Log clips. The bottleneck is the specialist's accuracy on real footage (sim-to-real), not the reject
mechanism. A more accurate specialist would make every number above more useful. With 84 dev clips, any
calibrated threshold should be taken as approximate.

## Limitations

- The probe is simulated by removing a class from recorded probabilities. The specialist never sees an option
  list. The LLM numbers come from the real benchmark probe, with two option-order rotations per clip.
- Dev and test are random clip-level splits of the same pool. The coverage shortfall in finding 3 is within
  calibration noise, but dev → test shift cannot be ruled out.
- Ensemble disagreement from three seeds is coarse. More seeds would give a finer vote-entropy scale.

## Reproduce

```bash
python -m camlog.selective \
    --specialist runs/model/camera_both runs/model/camera_both_s1 runs/model/camera_both_s2 \
    --agent runs/test/test__opus_med.jsonl \
    --out runs/analysis/selective_test --figures docs/figures --stats-dir docs/stats
```

## References

- Angelopoulos, A. N. & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends
  in Machine Learning* 16(4). arXiv:2107.07511.
- Geifman, Y. & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS 2017*.
- Geifman, Y., Uziel, G. & El-Yaniv, R. (2019). Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers.
  *ICLR 2019* (the AURC metric).
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation
  using Deep Ensembles. *NeurIPS 2017*.
- Romano, Y., Sesia, M. & Candès, E. (2020). Classification with Valid and Adaptive Coverage. *NeurIPS 2020*.
- Sadinle, M., Lei, J. & Wasserman, L. (2019). Least Ambiguous Set-Valued Classifiers with Bounded Error Levels.
  *Journal of the American Statistical Association* 114(525).
