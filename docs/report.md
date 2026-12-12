# Identifying a camera's Log curve from three frames: a synthetic-only specialist and tool-using LLM agents on CameraLogBench

*camlog technical report, December 2026. Code, statistics and figures: this repository.*

## Abstract

When Log footage loses its metadata, a colourist must guess its curve; a wrong guess corrupts every later
colour operation.
CameraLogBench asks a system to name that curve from three frames, out of 17 options. We compare two approaches on
its real footage, tuning on a dev slice and evaluating a held-out test slice once. A
classifier trained only on synthetic renders of the published formulas reaches
0.170 [0.133, 0.211]<!-- num:acc_specialist --> Log accuracy on 265<!-- num:test_n_log --> test Log clips (formula baseline 0.087<!-- num:acc_formula -->) and detects graded footage with
0.971<!-- num:notlog_recall_specialist --> recall, yet barely beats always answering the most frequent curve (0.162<!-- num:ref_majority_test -->). A
Claude Opus 5.5 agent improves from 0.104<!-- num:acc_opus_view --> (frames only) to 0.166<!-- num:acc_opus_full --> (measurement tools) and
0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> with the specialist as a tool, beating that checkpoint by +0.072<!-- num:pair_expert_seed0 --> (Holm p = 0.0024<!-- num:pair_expert_seed0_holm -->).
GPT-6.2 Sol − Opus with the specialist is +0.011 [−0.026, +0.049]<!-- num:r0_pair_sol_opus_expert --> (identical prompts); Sol scores
0.238<!-- num:acc_sol_view --> from frames alone; tools hurt it. Opus never answers "cannot be determined" when the true curve is
removed (0 of 530<!-- num:absent_calls_opus_view --> calls per arm), Sol abstains equally whether it is offered or not. More effort or frames
do not help; a colour chart in frame lifts tool-using Opus to 0.700<!-- num:gen_chart_full -->. The task remains unsolved.

## 1. Introduction

Professional cameras record "Log" footage: scene-linear light is compressed into code values with a logarithmic
transfer function (S-Log3, LogC3, C-Log2, ...) so that a wide dynamic range fits into 10 or 12 bits. Before any
grade, a colourist has to undo exactly that curve. The curve is recorded only in file metadata, which is easily
lost in transcoding, proxies and hand-offs. A wrong input transform does not fail loudly; it shifts contrast and
colour in plausible-looking ways, and the error propagates into VFX plates, matched shots and deliverables.
Practitioners identify the curve by experience (black level, where grey sits, highlight roll-off), with a chart
if one was shot, or by asking the camera department.

CameraLogBench ([Ma et al., 2026](#ref-cameralogbench2026)) turns this into a multiple-choice test: given three
frames of a clip, pick its Log encoding among 15 curve/gamut options, `not_log` (graded to a display look) and
`undetermined`. Its real subset holds 330 Log clips from 20 camera bodies and 77 graded negatives, plus controls:
synthetic scenes and charts encoded with the published formulas, photographed charts, and six real frames
re-encoded with every curve. The paper evaluates 11 multimodal models with frames only and finds the task "far from
solved": the best accuracy on real footage is 0.20, Claude Opus 5.5 reaches 0.13, and 7 of the 11 models stay
below always answering the most frequent curve (0.16). Tool use is named as future work. We take it up and
compare two complementary systems on the same held-out clips.

**Contributions.**

- **A clean protocol** on top of the benchmark: a seeded, curve-stratified dev/test split of the real subset;
  every prompt, tool, model and threshold chosen on dev; the test slice run once; clip-level bootstrap CIs, paired
  tests and a Holm correction over each slice's family of paired tests.
- **A synthetic-only specialist**: a two-branch network trained on GPU renders of the vendors' formulas applied
  to CC0 HDR panoramas, which never sees a real frame and still beats the formula baseline
  (+0.083 [+0.031, +0.135]<!-- num:pair_specialist_formula -->). The architecture follows the paper's "small classifier" (0.14 on the 330 real clips); our
  contribution is a realism ablation of the renderer, a five-seed analysis, calibration, a reject option,
  conformal sets and a robustness study, with an honest account of how little the gain is in absolute terms.
- **Tool-using LLM agents**: a harness that runs the official benchmark jobs through the Claude Code and Codex
  CLIs with a hermetic per-question Model Context Protocol (MCP) server ([Anthropic, 2024](#ref-anthropic2024mcp))
  of measurement tools and, in one arm, the specialist. Tools help Opus (+0.062<!-- num:pair_full_view -->, Holm p = 0.016<!-- num:pair_full_view_holm -->), the
  largest gain over frames only comes with the specialist as a tool (+0.126<!-- num:pair_expert_view -->; its step over tools alone is not
  significant after the correction), and the agent adds value over the tool it is given. GPT-6.2 Sol shows no
  detected difference from Opus with tools but leads from frames alone, where tools hurt it.
- **A negative result on abstention**: Opus never abstains, with or without tools; GPT-6.2 Sol with tools abstains
  often but not selectively, and with the specialist rarely; the specialist's reject option detects a missing
  answer only weakly.
- **A failure analysis** from the agents' traces and a robustness study of the specialist, both without touching
  the test slice again, in an open, tested, containerised implementation where every number is regenerated by code.

## 2. Related work

**Camera response and Log-curve estimation.** Recovering the mapping from scene radiance to pixel values is a
classic problem, solved from multiple exposures ([Debevec and Malik, 1997](#ref-debevec1997recovering);
[Mitsunaga and Nayar, 1999](#ref-mitsunaga1999radiometric)), with a learned space of response functions
([Grossberg and Nayar, 2004](#ref-grossberg2004space)), or from a single image via edge colour distributions and
geometric invariants ([Lin et al., 2004](#ref-lin2004radiometric); [Ng et al., 2007](#ref-ng2007using)), and
learned networks invert the response curve from one image as a step of single-image HDR reconstruction
([Liu et al., 2020](#ref-liu2020singlehdr)). These methods recover a continuous curve, usually for display-referred
photographs. Closest to us, Vazquez-Corral and
Bertalmío ([2016](#ref-vazquezcorral2016log)) estimate the Log encoding of cinema footage to stabilise colour
between shots. CameraLogBench instead poses identification among a closed set of published curves, which makes
the formulas usable as a training signal and as a hard consistency check.

**Camera and pipeline identification.** Sensor pattern noise identifies the individual sensor
([Lukáš et al., 2006](#ref-lukas2006digital)) and CNNs identify the camera model from processing traces
([Bondi et al., 2017](#ref-bondi2017first)); both are insensitive to the Log curve, a software setting one body
can switch. Learned pipelines such as DeepISP ([Schwartz et al., 2019](#ref-schwartz2019deepisp)) model the
forward pipeline rather than identify it.

**Synthetic training data.** Domain randomisation varies a simulator's nuisance parameters until the real world
looks like one more variation ([Tobin et al., 2017](#ref-tobin2017domain);
[Tremblay et al., 2018](#ref-tremblay2018training)), and Brooks et al. ([2019](#ref-brooks2019unprocessing))
synthesise realistic raw training data by inverting a camera pipeline step by step (tone, gamma, white balance,
noise). Our renderer does the converse for Log encoding: it starts from scene-linear HDR panoramas and applies a
parametric camera model (exposure, white balance, clipping, noise, blur, 8-bit quantisation) followed by the
vendor's published transfer function.

**Multimodal models and tools.** General-purpose multimodal models are weak at low-level perception
([Wu et al., 2024](#ref-wu2024qbench)) and misread instrument dials ([Lin et al., 2026](#ref-lin2026measurebench));
CameraLogBench adds a task where the answer depends on quantitative code values rather than semantics, and where
a scene prior (which camera usually films such content) is a tempting shortcut.
Language models can call tools ([Schick et al., 2023](#ref-schick2023toolformer)) and interleave reasoning with
actions ([Yao et al., 2023](#ref-yao2023react)); VisProg ([Gupta and Kembhavi, 2023](#ref-gupta2023visual)),
ViperGPT ([Surís et al., 2023](#ref-suris2023vipergpt)) and Visual Sketchpad ([Hu et al., 2024](#ref-hu2024visual))
compose vision tools. Our agents use domain tools and a learned specialist as one tool among several.

**Selective prediction and calibration.** The reject option goes back to Chow ([1970](#ref-chow1970optimum));
Geifman and El-Yaniv ([2017](#ref-geifman2017selective)) apply it to deep networks, and the area under the
risk-coverage curve (AURC) measures how well a confidence score ranks errors
([Geifman et al., 2019](#ref-geifman2019bias)). Deep ensembles ([Lakshminarayanan et al., 2017](#ref-lakshminarayanan2017simple))
and Monte Carlo dropout ([Gal and Ghahramani, 2016](#ref-gal2016dropout)) estimate uncertainty; temperature
scaling ([Guo et al., 2017](#ref-guo2017calibration)) calibrates it. Conformal prediction
([Vovk et al., 2005](#ref-vovk2005algorithmic); [Angelopoulos and Bates, 2023](#ref-angelopoulos2023conformal))
gives sets with finite-sample coverage; we use LAC ([Sadinle et al., 2019](#ref-sadinle2019least)) and APS
([Romano et al., 2020](#ref-romano2020classification)). Kadavath et al. ([2022](#ref-kadavath2022language)) ask
whether language models know when they are right; the benchmark's `curve_absent` probe tests the behavioural
counterpart, abstaining when no offered answer is right.

## 3. Benchmark and protocol

**Task.** Each real item shows three 8-bit frames (1920 px wide, at 25 %, 50 % and 75 % of the clip) and asks for
the Log encoding among 17 options: 15 encodings (14 with a published formula, plus DJI D-Log M, which has none and
is never the gold answer), `not_log` and `undetermined`. The `curve_absent` probe shows the same frames with the
correct option removed, so `undetermined` is the right answer. We use the official taxonomy, prompts, record
format and scorer from the `cameralogbench` package at a pinned commit.

**Our split.** The benchmark ships only an evaluation set. To have somewhere to tune, `camlog.split` holds out 20 %
of the real clips of each gold curve (seed 20261201), each graded negative following the clip it was graded from:
84<!-- num:dev_n_clips --> dev clips (65<!-- num:dev_n_log --> Log, 19<!-- num:dev_n_notlog --> not-Log) and 323 test clips (265<!-- num:test_n_log --> Log, 58<!-- num:test_n_notlog --> not-Log). Every choice in this report (the
specialist's realism arm and branches, the agent prompt, the tool set, the effort level, the reject thresholds and
conformal quantiles) was made on dev. The test slice was run once with the frozen systems. Two extra seeds of the
frozen specialist configuration (seeds 3 and 4) were trained later and evaluated on the test slice once, like
seeds 0-2; their test scores only describe the seed spread (Table B2) and nothing was selected on them. The other
later studies (data scaling, calibration, robustness, the dev effort pilot, the v2 data round) use dev and the synthetic sets only, and their scripts refuse a test-slice input.

**Metrics.** The primary metric is Log accuracy, the share of Log clips answered with an accepted curve. Every
system is reduced to one score per clip (the mean over two option orders for an LLM arm, over seeds for the
specialist); 95 % CIs come from 10 000<!-- num:test_bootstrap --> clip-bootstrap resamples, with Log and not-Log clips resampled separately.
Resampling clips rather than calls matters, because the two option orders share frames
([Efron and Tibshirani, 1993](#ref-efron1993introduction)). Differences are paired on the same clips (two-sided
bootstrap p, floored at 1/B), and all p-values of one report are Holm-Bonferroni adjusted
([Holm, 1979](#ref-holm1979simple)): 15<!-- num:test_n_pairs --> test-slice and 15<!-- num:dev_n_pairs --> dev-slice tests, all reported (the two effort comparisons of
Table D3 are a separate, unadjusted dev pilot). The test family has nine Opus/specialist tests and six GPT-6.2
Sol tests, all fixed in code before Sol ran; one family is the conservative choice; it raised every
Opus p_Holm but changed no verdict at the 5 % level. Opus vs Sol is also re-tested on the option order
both models ran (`docs/stats/test_r0.md`, its own family of 15<!-- num:r0_n_pairs --> tests). Because the bootstrap p is an approximation, a
paired sign-flip permutation test on the same clip scores re-checks the 15 test-slice tests; it gives the same
verdict at the 5 % level for every one of them, before and after Holm
([stats/permutation_test.md](stats/permutation_test.md)).
Secondary metrics: top-2
accuracy, macro recall over curves, not-Log recall and the abstention rate on the probe.

**Comparability with the paper.** The paper scores every call on all 330 real Log clips, with frames attached
inline, high reasoning effort and the providers' APIs. Our Opus numbers average two calls per clip on the 265 test
clips (Sol: one call per clip), at medium effort, through the Claude Code and Codex CLIs with frames fetched by a
tool. All comparisons in Section 6
are between systems run on the same clips under our protocol.

## 4. Method A: a specialist trained only on synthetic renders

**Training scenes.** 973 HDR panoramas from Poly Haven (CC0), excluding those behind the benchmark's synthetic
scenes, are cut into crops normalised to a log-average luminance of 0.18 and stored scene-linear; every tenth
panorama is held out for synthetic validation, leaving 887<!-- num:scale_panos_100 --> for training.

**Renderer.** At every step each crop gets a uniformly drawn class and is rendered on the GPU, so no image is seen
twice. A Log class is encoded with the vendor's published formula (from `cameralogbench.curves`) in its native
gamut, through a 16 385-knot lookup table, dense near black, whose error against the formula is below 0.07
10-bit code values on non-negative light, far under the 8-bit storage step. The `not_log` class is a
display rendering (Reinhard-style shoulder, random contrast, saturation and signal range, Rec.709 OETF). Three
cumulative realism arms define the camera model: `formula` (nominal exposure only, the benchmark's own synthetic
recipe); `exposure` (+ about ±3 stops of exposure and a white-balance error); `camera` (+ sensor clipping, shot and
read noise before encoding, slight blur). Every arm ends with 8-bit quantisation. The renderer has 15 classes, so
the specialist can never answer D-Log M or `undetermined`.

**Model and training.** A randomly initialised ResNet-18 ([He et al., 2016](#ref-he2016deep)) over the frame at
384 × 216 and an MLP over per-channel 256-bin code-value histograms are concatenated and passed through dropout
and a linear head. Training: 20 000 steps, batch 192, AdamW ([Loshchilov and Hutter, 2019](#ref-loshchilov2019decoupled)),
learning rate 1e-3, weight decay 1e-4, warm-up then cosine decay, label smoothing 0.05
([Szegedy et al., 2016](#ref-szegedy2016rethinking)), bfloat16 on one GPU. A clip's decision averages the frames'
log-probabilities; a seed ensemble averages the seeds' clip probabilities. The `camera` arm with both branches was
chosen on dev (Appendix B); three seeds were trained for the headline and two more later for the seed spread.

## 5. Method B: tool-using LLM agents

**Harness.** `camlog.agent_cli` turns each official benchmark job into one headless CLI session (`claude -p` for
Claude, `codex exec` for GPT-6.2 Sol). Each question starts in a fresh temporary directory with built-in tools,
user settings and session persistence disabled and only one MCP server allowed (Codex additionally runs in a
read-only sandbox). The server is started per question
with the frame paths in its environment; the model addresses frames by number and no tool output or error message
contains a path, because a path names the clip and the dataset directory holds the labels. The official system
prompt and question are used, with only the sentence about attached frames replaced; records are scored by the
official scorer. A usage guard pauses subscription backends near their caps.

**Tools and arms.** The arms are cumulative:

- `view`: `view_frame` only, approximating the official frames-only tier (frames arrive by tool call, not inline).
- `measure` (dev only): + `frame_stats` (percentiles, black floor, highlight plateau, histogram), `sample_region`
  (eyedropper) and `find_patches`.
- `full`: + `curve_table` (the published key code values of each curve), `candidate_check` (decodes the frame with
  every candidate formula and tests physical consistency, for example a black level above the frame's shadows)
  and `decode_region`.
- `expert`: + `specialist_model`, the seed-0 specialist checkpoint, described as "a hint to cross-check, not an
  oracle".

**Runs.** Both CLIs ran on subscription logins with the same prompt version. On dev, Opus ran a high-effort queue
(`view`, `measure`, `full`) and a medium-effort queue (`view`, `full`, `expert`); the test slice used medium effort,
which on dev was not measurably worse and was cheaper (Appendix D). On the test slice Opus ran each medium arm once
with two option orders per question (3528 recorded calls). Sol ran the three medium arms on dev with one option
order and, later, the same frozen protocol on the test slice with one option order (order 0, which Opus also saw),
arms in the order `expert`, `full`, `view` so that its quota went to the headline arm first; with quota pauses the
arms took ten days and cover all 323<!-- num:test_n_clips --> clips.

## 6. Results

### 6.1 Main result on the held-out test slice

<!-- BEGIN table:report_main -->
Held-out real test slice: 265 Log and 58 graded not-Log clips, one score per clip, 95 % clip-bootstrap CIs (10000 resamples). Opus rows average 2 option orders, GPT-6.2 Sol rows have 1 (order 0). Probe: share of `curve_absent` calls answered `undetermined` (the correct answer). Source: `docs/stats/test.json`; the two reference rows are computed from its gold counts.

| system | Log acc | top-2 | macro recall | not-Log recall | probe: abstains | most common answer on Log clips |
|---|---|---|---|---|---|---|
| Uniform guess over the 17 options | 0.059 | - | 0.059 | - | - | - |
| Always `dji_dlog` (most frequent gold curve) | 0.162 | - | 0.077 | 0.000 | - | - |
| Formula baseline (training-free) | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.090 | 0.000 [0.000, 0.000] | n/a | `dji_dlogm` 18% |
| Specialist, mean of 3 seeds | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.169 | 0.971 [0.925, 1.000] | n/a | `red_log3g10` 16% |
| Claude Opus 5.5, frames only | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.071 | 0.698 [0.586, 0.810] | 0.000 | `sony_slog3` 45% |
| Claude Opus 5.5, + measurement tools | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.152 | 0.534 [0.414, 0.647] | 0.000 | `sony_slog3` 51% |
| Claude Opus 5.5, + tools + specialist | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.197 | 0.922 [0.845, 0.983] | 0.000 | `nikon_nlog` 14% |
| GPT-6.2 Sol, frames only | 0.238 [0.189, 0.291] | 0.351 [0.294, 0.408] | 0.171 | 0.983 [0.948, 1.000] | 0.264 | `sony_slog3` 27% |
| GPT-6.2 Sol, + measurement tools | 0.151 [0.109, 0.196] | 0.340 [0.283, 0.396] | 0.100 | 0.948 [0.879, 1.000] | 0.434 | `undetermined` 45% |
| GPT-6.2 Sol, + tools + specialist | 0.223 [0.174, 0.275] | 0.358 [0.302, 0.419] | 0.188 | 0.983 [0.948, 1.000] | 0.121 | `nikon_nlog` 15% |
<!-- END table:report_main -->

*Table 1. Main result. The reference rows have no CI because they involve no choice.*

![Figure 1. Log accuracy on the test slice with 95 % clip-bootstrap CIs.](figures/accuracy_ci.png)

Three observations frame everything else. First, the task is hard: the best system is right on fewer than a
quarter of Log clips, and Opus with frames only (0.104<!-- num:acc_opus_view -->) is below always answering D-Log (0.162<!-- num:ref_majority_test -->), as the paper
found for most models. Second, the specialist's accuracy (0.170<!-- num:acc_specialist -->) is close to that majority baseline; what
separates it from a majority predictor is its macro recall (0.169<!-- num:macro_specialist --> against 0.077<!-- num:ref_majority_test_macro -->) and its not-Log detection.
Third, only three systems have a CI entirely above the majority baseline: the agents with the specialist as a tool
(Opus 0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->, Sol 0.223 [0.174, 0.275]<!-- num:acc_sol_expert -->) and Sol from frames alone (0.238 [0.189, 0.291]<!-- num:acc_sol_view -->).

### 6.2 Paired comparisons

Figure 2 shows all 15 paired tests of the test slice; Table A1 lists them with raw and Holm-adjusted p-values.

- **Measurement tools help Opus.** Frames only → tools is +0.062<!-- num:pair_full_view --> (p = 0.0016<!-- num:pair_full_view_p -->, Holm 0.016<!-- num:pair_full_view_holm -->), and frames
  only → tools + specialist +0.126<!-- num:pair_expert_view --> (p = 0.0001<!-- num:pair_expert_view_p -->, Holm 0.0015<!-- num:pair_expert_view_holm -->).
- **The middle step is not established.** Tools → tools + specialist is +0.064<!-- num:pair_expert_full --> (p = 0.027<!-- num:pair_expert_full_p -->) for Opus and
  +0.072<!-- num:pair_sol_expert_full --> (p = 0.013<!-- num:pair_sol_expert_full_p -->) for Sol; neither survives the correction (Holm 0.162<!-- num:pair_expert_full_holm --> and 0.107<!-- num:pair_sol_expert_full_holm -->).
- **The specialist beats the formula baseline** (+0.083<!-- num:pair_specialist_formula -->, p = 0.0016<!-- num:pair_specialist_formula_p -->, Holm 0.016<!-- num:pair_specialist_formula_holm -->) and **ties Opus with
  tools** (+0.004<!-- num:pair_specialist_full -->, p = 0.91<!-- num:pair_specialist_full_p -->) without any LLM call. Its edge over Opus with frames only (+0.066<!-- num:pair_specialist_view -->,
  p = 0.020<!-- num:pair_specialist_view_p -->) does not survive Holm (0.139<!-- num:pair_specialist_view_holm -->).
- **The agent adds value over its tool.** Opus + specialist beats the exact checkpoint it was offered by
  +0.072<!-- num:pair_expert_seed0 --> (p = 0.0002<!-- num:pair_expert_seed0_p -->, Holm 0.0024<!-- num:pair_expert_seed0_holm -->): it is right on 33<!-- num:pair_expert_seed0_better --> clips where the checkpoint is wrong and wrong on
  5<!-- num:pair_expert_seed0_worse --> where it is right.
- **With tools, Opus and Sol do not differ.** Against Opus's two-order mean, Sol − Opus is −0.015<!-- num:pair_sol_opus_full --> with tools and
  −0.008<!-- num:pair_sol_opus_expert --> with the specialist (Holm 1.0 for both); Section 6.5 pairs them on identical prompts.
- **From frames alone they do.** Sol − Opus is +0.134 [+0.085, +0.185]<!-- num:pair_sol_opus_view --> (Holm 0.0015<!-- num:pair_sol_opus_view_holm -->), and Sol's tools cost it
  −0.087 [−0.125, −0.053]<!-- num:pair_sol_full_view --> (Holm 0.0015<!-- num:pair_sol_full_view_holm -->).

![Figure 2. Paired differences in Log accuracy on the test slice (95 % CIs).](figures/paired_differences.png)

### 6.3 What makes the specialist work (dev and synthetic sets)

The realism of the renderer matters more than anything else we varied (Table B1). Trained on the benchmark's own
synthetic recipe (`formula` arm), the network reaches 0.604<!-- num:abl_formula_synth_scene --> on the benchmark's synthetic scenes, which are made the
same way, but only 0.077<!-- num:abl_formula_dev --> on real_dev, near chance. Exposure and white-balance variation recovers most of the real
accuracy (0.185<!-- num:abl_exposure_dev -->), and the full camera model gives 0.200 [0.121, 0.313]<!-- num:abl_camera_dev --> while *lowering* synth_scene accuracy to
0.255<!-- num:abl_camera_synth_scene -->: the benchmark's synthetic set rewards fitting its recipe, not robustness. Both branches are needed (image
alone 0.154<!-- num:abl_image_dev -->, histogram alone 0.123<!-- num:abl_hist_dev --> on real_dev), training twice as long did not help on dev, and more panoramas help on
held-out renders without the curve flattening (0.324<!-- num:scale_synthval_25 --> with 25 % of the panoramas, 0.445<!-- num:scale_synthval_100 --> with all). Over five
training seeds, test Log accuracy averages 0.170<!-- num:spread_test_acc_mean --> (sd 0.021<!-- num:spread_test_acc_sd -->, range 0.143<!-- num:spread_test_acc_min --> to 0.196<!-- num:spread_test_acc_max -->), so the three-seed
headline is not a lucky draw, but neither real_dev nor synthetic validation can rank seeds; every comparison
therefore uses seed means. With 65 dev Log clips the ablation CIs overlap, so the ranking is indicative.

### 6.4 Selective prediction and conformal sets

The specialist is rarely confident because it is rarely right: the median probability on the gold class is
0.030<!-- num:sel_gold_prob_median -->. Max-softmax confidence ranks correctness only weakly (AURC 0.773<!-- num:aurc_msp --> against 0.838<!-- num:aurc_random --> for a no-information score
and 0.544<!-- num:aurc_oracle --> for the oracle), and the threshold calibrated for 80 % coverage on dev answers only 0.721<!-- num:msp80_test_coverage --> of test
questions. Without renormalisation over the remaining options, the specialist abstains +0.117 [+0.079, +0.158]<!-- num:msp80_raw_abstain_vs_normal --> more
often on the probe than on the same clips' normal questions; its dual score (right on the question and
abstaining on its probe twin) is 0.117 [0.083, 0.159]<!-- num:msp80_raw_dual -->, where every Opus arm scores 0 by construction. Conformal sets
reach their nominal coverage (LAC at α = 0.1: 0.909<!-- num:lac10_coverage -->) but contain 12.7<!-- num:lac10_size --> of 15 classes on average: valid and
nearly uninformative. Temperature scaling lowers the calibration error but cannot change the ranking (Appendix C).

![Figure 3. Specialist ensemble: risk-coverage curve and probe abstention (thresholds from real_dev).](figures/risk_coverage.png)

### 6.5 A second model on the test slice, reasoning effort and cost


**Opus vs Sol on the test slice.** Paired on option order 0, the identical prompt for both models, Sol − Opus is
−0.011 [−0.064, +0.042]<!-- num:r0_pair_sol_opus_full --> with tools (p = 0.72<!-- num:r0_pair_sol_opus_full_p -->) and +0.011 [−0.026, +0.049]<!-- num:r0_pair_sol_opus_expert --> with the specialist (p = 0.63<!-- num:r0_pair_sol_opus_expert_p -->, Holm
1.0<!-- num:r0_pair_sol_opus_expert_holm -->; Table D5), but +0.140 [+0.087, +0.196]<!-- num:r0_pair_sol_opus_view --> from frames alone. On that order Opus scores 0.162<!-- num:r0_acc_opus_full --> and 0.211<!-- num:r0_acc_opus_expert -->, a little below its two-order means. With the
specialist the CI rules out differences beyond about 0.05, so the dev pilot's Sol lead
(below) does not hold up. The two models agree on 74 %<!-- num:r0_agree_expert --> of Log questions with the specialist, because both mostly
follow it (Sol on 82 %<!-- num:sol_expert_agrees_specialist --> of Log clips; when they disagree Sol is right 21<!-- num:sol_expert_disagree_llm_right --> times, the specialist 4<!-- num:sol_expert_disagree_specialist_right -->), and on only
21 %<!-- num:r0_agree_full --> with tools alone, where they fail differently: Opus falls back on S-Log3, Sol on `undetermined` (Section 7).
Descriptively, Sol detects graded footage better (not-Log recall 0.948<!-- num:notlog_recall_sol_full --> with tools and 0.983<!-- num:notlog_recall_sol_expert --> with the
specialist, Table 1); not-Log recall was not among the paired tests.

**Dev pilot.** On the dev slice (Appendix D), only one difference survives the Holm correction: GPT-6.2 Sol gains
+0.185 [0.092, 0.277]<!-- num:dev_pair_sol_expert_full --> from the specialist tool over its tools-only arm (Holm 0.0015<!-- num:dev_pair_sol_expert_full_holm -->). The two models react to the
measurement tools in opposite directions: Opus improves, Sol gets worse because the tools make it abstain, answering
`undetermined` in 29<!-- num:dev_sol_full_undet_on_log --> of 65 Log curve calls even though the true curve is offered. Neither model is clearly better
(Sol − Opus with the specialist: +0.069 [0.000, 0.146]<!-- num:dev_pair_expert -->, Holm 0.69<!-- num:dev_pair_expert_holm -->). On test, Sol's specialist gain is less
than half as large and does not survive the correction; its frames-only lead and tool loss hold (Section 6.2). High reasoning effort is not measurably better
for Opus (+0.023<!-- num:eff_pair_full --> with tools, p = 0.48<!-- num:eff_pair_full_p -->) but costs 0.176<!-- num:eff_cost_high_full --> instead of 0.118<!-- num:dev_cost_opus_full --> USD per call, which is why the test
protocol uses medium effort. At medium effort Opus answers in a median 15.7<!-- num:dev_lat_opus_view --> to 23.4<!-- num:dev_lat_opus_full --> s per call; Sol makes about
five times as many tool calls (median 31<!-- num:dev_tools_sol_full --> vs 6<!-- num:dev_tools_opus_full --> with tools). The specialist itself makes no LLM call.

### 6.6 Follow-up: other real subsets, reasoning effort and frame input

Run afterwards, nothing selected (Appendix F). On `real_chart` (30<!-- num:gen_chart_n_log --> chart clips) tools lift Opus from
0.167<!-- num:gen_chart_view --> to 0.700 [0.550, 0.850]<!-- num:gen_chart_full --> (Holm p = 0.0006<!-- num:gen_chart_pair_full_view_holm -->), above the specialist (0.567<!-- num:gen_chart_spec -->); on `reencode` (72<!-- num:gen_reenc_n_log --> Log frames,
6<!-- num:gen_reenc_n_scenes --> scenes) the test-slice picture returns. High effort changes no arm (+0.004 [−0.021, +0.028]<!-- num:efft_pair_expert --> with the
specialist) at 1.77<!-- num:efft_ratio_cost_expert -->× the cost. Low effort mostly answers without viewing a frame, which the harness rejects
(285<!-- num:efft_cov_low_curve --> of 646<!-- num:efft_cov_low_curve_n --> curve questions answered): it scores 0.075<!-- num:efft_acc_low_expert --> but matches medium where it looked
(−0.008 [−0.041, +0.023]<!-- num:efft_pair_low_answered -->). One frame does as well as three (−0.011 [−0.042, +0.019]<!-- num:frm_pair -->).

## 7. Analysis

**The S-Log3 prior.** Without evidence that separates the curves, Opus answers S-Log3: for 45 %<!-- num:top_share_opus_view --> of Log clips
with frames only and 51 %<!-- num:top_share_opus_full --> with tools, although S-Log3 is 24 of the 265 test Log clips. Classified by primary failure
mode, 238<!-- num:eg_slog3_full --> of the tools arm's 530 Log calls are wrong-brand S-Log3 answers ([error_analysis.md](error_analysis.md)).
In the traces the agent cites a black floor near code value 95 and a mid-grey near 420 (10-bit), values that
several curves share, and then names S-Log3. The paper reports the same prior for 10 of 11 models. The specialist
as a tool removes it: the expert arm's top answer share falls to 14 %<!-- num:top_share_opus_expert --> (prediction entropy 3.75<!-- num:entropy_opus_expert --> bits), and
per-curve recall rises on curves the prior had absorbed (RED Log3G10, LogC3, C-Log3, N-Log; Table E1). GPT-6.2 Sol
has a weaker prior: S-Log3 takes 0.272<!-- num:slog3_share_sol_view --> of its Log answers from frames only and 0.136<!-- num:slog3_share_sol_full --> with tools (gold share
0.091<!-- num:test_gold_slog3_share -->); with the specialist both models stay below the gold share (Opus 0.058<!-- num:slog3_share_opus_expert -->, Sol 0.038<!-- num:slog3_share_sol_expert -->; Table D5).

**Abstention failure.** No Opus arm answers `undetermined` on the probe (0 of 530<!-- num:absent_calls_opus_view --> calls per arm). This is not for
lack of expressed doubt: in the expert arm, 353<!-- num:eg_expert_hedged_absent --> of the 530 probe answers state in words that the call is uncertain,
and then name a curve anyway. Written hedging does carry signal (with tools, accuracy is 0.13<!-- num:eg_full_acc_hedged --> on hedged answers
vs 0.23<!-- num:eg_full_acc_plain --> on plain ones), so the gap is between the model's stated uncertainty and its forced choice. A reject option
on the specialist abstains but carries little information (Section 6.4). GPT-6.2 Sol shows the opposite failure:
with tools it answers `undetermined` on 0.449 [0.389, 0.509]<!-- num:undet_on_log_sol_full --> of Log clips whose true curve *is* offered and on
0.434<!-- num:absent_sol_full --> of probe calls where it is not, so its abstentions say nothing about whether an answer exists. With the
specialist it never abstains on a normal question (0.000<!-- num:undet_on_log_sol_expert -->) and does so on 0.121<!-- num:absent_sol_expert --> of probe calls: selective, but
it still names a wrong curve on most probes.

**Not-Log detection.** Measurement tools *hurt* Opus on graded footage: not-Log recall drops from 0.70<!-- num:notlog_recall_opus_view --> to
0.53<!-- num:notlog_recall_opus_full -->. `candidate_check` rules out a curve whose black level sits above the frame's shadows; D-Log M's published black
is code value 2.7<!-- num:eg_dlogm_black --> while every other curve's is above 93, and the tool has no not-Log candidate. On display-referred
footage with true blacks it left D-Log M as the only surviving curve in 102<!-- num:eg_funnel_only_dlogm --> of the 116<!-- num:eg_funnel_n --> not-Log calls, and the agent
then answered D-Log M in 41<!-- num:eg_funnel_answered --> of them. The specialist, trained with an explicit not-Log class, detects graded footage at
0.971<!-- num:notlog_recall_specialist --> and restores the agent's recall in the expert arm (0.92<!-- num:notlog_recall_opus_expert -->); the flip side is that it calls 0.116<!-- num:false_notlog_specialist --> of Log
clips not-Log.

**Hard pairs.** Three families are confused by every system: D-Log / D-Log M, Apple Log / Apple Log 2 and
F-Log2 / F-Log2 C. The last two pairs share one transfer curve and differ only in gamut, which three frames
without a chart rarely pin down. D-Log M has no published formula, so the specialist cannot answer it and the formula
checks use the benchmark's unverified fit, and D-Log is the most frequent gold curve (43 test clips), on which the specialist scores
0.02. Curves with few test clips (Kine Log3 with 4, N-Log with 10) are descriptive only (Table E1).

**Evidence rather than reasoning (our reading).** A chart in frame lets the tools work (0.700<!-- num:gen_chart_full -->); more thinking
or frames do not (Section 6.6), on different clips.

**Robustness of the specialist.** Trained on clean renders, the specialist is sensitive to delivery (Appendix B).
On real_dev, a mild display-style contrast curve is the largest effect: at blend weight 0.25 Log accuracy falls from
0.194<!-- num:rb_dev_clean --> to 0.105<!-- num:rb_dev_con25 -->, because the training not-Log class *is* a display rendering with random contrast. H.264 at
libx264's default CRF 23 gives 0.160<!-- num:rb_dev_h23 -->; downscaling and exposure shifts of ±1 EV barely matter. A codec-augmented training
round did not beat the original on dev (Appendix B.1), so making the renderer match real delivery remains open.

## 8. Limitations and threats to validity

- **Claude through the CLI, not the raw API.** Frames are fetched by an MCP tool (PNG, long side capped at
  1568 px) rather than attached inline, so our `view` arm approximates, but does not equal, the paper's
  frames-only setting (paper: Opus 0.13 on 330 clips, per call, high effort; ours: 0.104<!-- num:acc_opus_view --> on 265 clips, per clip,
  medium effort). GPT-6.2 Sol ran through the Codex CLI with the same caveat.
- **One run per arm.** LLM run-to-run variance is not measured; the bootstrap covers clip sampling only. Opus
  changes its answer between the two option orders on 93<!-- num:eg_flip_view -->, 113<!-- num:eg_flip_full --> and 53<!-- num:eg_flip_expert --> of 323 test clips (frames only, tools,
  tools + specialist), a lower bound on that variance.
- **Small dev split.** 84 clips (65 Log) chose every design and calibrated every threshold. One dev clip moves Log
  accuracy by 0.015, dev cannot rank specialist seeds, and the reject threshold calibrated there under-covers on
  test. Absolute dev numbers are optimistic because prompts and tools were tuned on them.
- **Split by clip, not by shoot.** The split is stratified by curve but not grouped by camera body or shoot (the
  annotations name the body but carry no shoot id), so dev and test clips of one curve often come from the same
  shoot. Choices tuned on dev may therefore transfer to test more easily than to footage from new shoots, and
  the test slice estimates in-benchmark rather than out-of-distribution accuracy.
- **Closed, changing models.** Opus and Sol are served models: their weights can change between runs, and we
  cannot rule out that their training data include the public benchmark (frames and annotations are on the
  Hugging Face Hub). The low frames-only accuracy argues against memorised labels, but does not exclude
  contamination. The recorded outputs are the reference, not a rerun.
- **Two LLMs, run differently.** Sol ran one option order on test (Opus two), so Opus vs Sol is paired on the
  shared order; Sol's per-clip scores come from one call instead of the mean of two, so they carry more
  option-order noise. Sol's arms ran over ten days, Opus's in one pass; both are single runs of one model version
  each.
- **Small follow-up subsets.** `reencode` has six scenes (scene-level CI, Opus with the specialist:
  0.201 [0.083, 0.396]<!-- num:gen_reenc_expert_scene_ci -->), `real_chart` 30 clips, and the specialist saw both in development.
- **Synthetic-only training.** The camera model omits codecs, grading, lens effects and real sensor noise
  structure; a contrast curve or a second compression moves the specialist substantially. It cannot answer
  D-Log M or `undetermined`, and its accuracy is within its CI of always answering D-Log: its value lies in macro
  recall, not-Log detection and its use as a tool.
- **Per-curve imbalance.** Several curves have fewer than 20 test clips; six official curves come from a single
  shoot with a single body each, so per-curve results may reflect one camera or scene.
- **Multiple comparisons.** Every paired test is reported with a Holm correction per report, but analyses chosen
  after looking at dev results (for example the failure-mode taxonomy) are exploratory.
- **Benchmark scope and licence.** Frames are 8-bit renditions of 10-bit recordings, and footage is ungraded except
  for the graded negatives. CameraLogBench is CC BY-NC 4.0; we do not redistribute its frames or labels, and the
  recorded agent outputs we ship have their label fields removed and label-revealing parts encrypted. Our results
  say nothing about recovering the curve from graded or heavily re-encoded material.

## 9. Reproducibility statement

The code is in this repository (Apache-2.0) with a Dockerfile, a CPU test suite and CI. The official benchmark
code is installed at a pinned commit and the dataset at a pinned revision. The split is regenerated
byte-identically from its seed, and `make reproduce-small` checks the formula baseline and the specialist's
recorded dev answers on a CPU in minutes ([REPRODUCE.md](REPRODUCE.md)). Training the three headline seeds takes
about 1.5 h on one RTX 5090; the trained checkpoints are v0.1.0 release assets
(`camlog fetch-weights`). The recorded agent outputs ship without
labels in `results/agent/`; after restoring the labels from the dataset, `make analysis` and `make analysis-dev`
regenerate `docs/stats/test{,_r0}.md` and `docs/stats/dev{,_r0}.md` byte for byte, without any LLM call, and
`make followup` does the same for the follow-up studies (except `effort_traces.*`, which needs the unshipped
per-call traces).

Every table between `BEGIN table` / `END table` comments of the Markdown source is generated by
`scripts/make_report_tables.py` from `docs/stats/` (`make report`). Every number quoted in the prose carries an
invisible marker that `tests/test_docs_numbers.py` resolves through `docs/numbers.yml` to the generated file it
comes from; numbers attributed to the benchmark paper are quoted from it. The reference list is generated from
`docs/references.bib`, every entry checked against the publisher, DBLP, arXiv or OpenReview. This PDF is built
from the same Markdown by `make report-pdf`. Known numerical caveats (bf16 vs float32 on the CPU changes a few
specialist answers) are documented in [REPRODUCE.md](REPRODUCE.md).

## 10. Conclusion and future work

Naming a camera's Log curve from three frames remains hard for every system we tried. A classifier that has never
seen a real frame, trained on renders of the published formulas through a simple camera model, transfers to real
footage better than the training-free formula baseline and detects graded footage reliably, but its top-1 accuracy
is close to a majority-class guess; its value lies in macro recall, not-Log detection and its use as a tool. A
frontier LLM with frames only falls into a strong S-Log3 prior; measurement tools help, and the specialist as a
tool gives the largest gain over frames only (its step over tools alone is not significant after correction), with
the agent overruling the specialist correctly far more often than wrongly. A second vendor's model, GPT-6.2 Sol,
matches it with the specialist but does as well from frames alone, where its tools hurt it. The clearest gap
is abstention: Opus voices doubt in words but never says "cannot be determined", and neither a calibrated reject
option on the specialist nor GPT-6.2 Sol's frequent abstentions with tools separate a missing answer from a hard
one.

- **Better rendering**: codec augmentation at the delivery's own scale, grading-style contrast changes with a label
  convention, real sensor noise models and more panoramas (the scaling curve has not flattened).
- **Calibrated abstention for agents**: feed the specialist's calibrated probabilities (temperature-scaled, or a
  conformal set) to the agent, score abstention explicitly, and test whether an agent can use a set-valued hint
  where it ignores a point hint.
- **Fix the formula check**: add a not-Log candidate to `candidate_check` and report "no curve fits" explicitly,
  so that a display-referred black level stops pointing at D-Log M.
- **Variance and breadth**: repeat each agent arm, evaluate open-weight models through
  the OpenAI-compatible tool loop (implemented, no recorded results), and use the dataset's native 10-bit ProRes
  recordings.

## References

<!-- BEGIN references -->
- <a id="ref-angelopoulos2023conformal"></a>Angelopoulos, A. N. and Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning* 16(4), 494-591. <https://doi.org/10.1561/2200000101>
- <a id="ref-anthropic2024mcp"></a>Anthropic (2024). Introducing the Model Context Protocol. *Anthropic News, 25 November 2024*. <https://www.anthropic.com/news/model-context-protocol>
- <a id="ref-bondi2017first"></a>Bondi, L., Baroffio, L., Güera, D., Bestagini, P., Delp, E. J. and Tubaro, S. (2017). First Steps Toward Camera Model Identification With Convolutional Neural Networks. *IEEE Signal Processing Letters* 24(3), 259-263. <https://doi.org/10.1109/LSP.2016.2641006>
- <a id="ref-brooks2019unprocessing"></a>Brooks, T., Mildenhall, B., Xue, T., Chen, J., Sharlet, D. and Barron, J. T. (2019). Unprocessing Images for Learned Raw Denoising. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11028-11037. <https://doi.org/10.1109/CVPR.2019.01129>
- <a id="ref-chow1970optimum"></a>Chow, C. (1970). On Optimum Recognition Error and Reject Tradeoff. *IEEE Transactions on Information Theory* 16(1), 41-46. <https://doi.org/10.1109/TIT.1970.1054406>
- <a id="ref-debevec1997recovering"></a>Debevec, P. E. and Malik, J. (1997). Recovering High Dynamic Range Radiance Maps from Photographs. *Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '97)*, 369-378. <https://doi.org/10.1145/258734.258884>
- <a id="ref-efron1993introduction"></a>Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. *Chapman & Hall, New York*. <https://doi.org/10.1007/978-1-4899-4541-9>
- <a id="ref-gal2016dropout"></a>Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML), PMLR* 48, 1050-1059. <https://proceedings.mlr.press/v48/gal16.html>
- <a id="ref-geifman2017selective"></a>Geifman, Y. and El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *Advances in Neural Information Processing Systems* 30. <https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html>
- <a id="ref-geifman2019bias"></a>Geifman, Y., Uziel, G. and El-Yaniv, R. (2019). Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=SJfb5jCqKm>
- <a id="ref-grossberg2004space"></a>Grossberg, M. D. and Nayar, S. K. (2004). Modeling the Space of Camera Response Functions. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 26(10), 1272-1282. <https://doi.org/10.1109/TPAMI.2004.88>
- <a id="ref-guo2017calibration"></a>Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR* 70, 1321-1330. <https://proceedings.mlr.press/v70/guo17a.html>
- <a id="ref-gupta2023visual"></a>Gupta, T. and Kembhavi, A. (2023). Visual Programming: Compositional Visual Reasoning without Training. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 14953-14962. <https://doi.org/10.1109/CVPR52729.2023.01436>
- <a id="ref-he2016deep"></a>He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep Residual Learning for Image Recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778. <https://doi.org/10.1109/CVPR.2016.90>
- <a id="ref-holm1979simple"></a>Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* 6(2), 65-70. <https://www.jstor.org/stable/4615733>
- <a id="ref-hu2024visual"></a>Hu, Y., Shi, W., Fu, X., Roth, D., Ostendorf, M., Zettlemoyer, L. et al. (2024). Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models. *Advances in Neural Information Processing Systems* 37, 139348-139379. <https://proceedings.neurips.cc/paper_files/paper/2024/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html>
- <a id="ref-kadavath2022language"></a>Kadavath, S. et al. (2022). Language Models (Mostly) Know What They Know. arXiv:2207.05221. <https://arxiv.org/abs/2207.05221>
- <a id="ref-lakshminarayanan2017simple"></a>Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *Advances in Neural Information Processing Systems* 30. <https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html>
- <a id="ref-lin2026measurebench"></a>Lin, F., Liu, Y., Xu, H., Chen, Y., He, Z., Zhao, M. et al. (2026). Do Vision-Language Models Measure Up? Benchmarking Visual Measurement Reading with MeasureBench. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 38544-38553. <https://openaccess.thecvf.com/content/CVPR2026/html/Lin_Do_Vision-Language_Models_Measure_Up_Benchmarking_Visual_Measurement_Reading_with_CVPR_2026_paper.html>
- <a id="ref-lin2004radiometric"></a>Lin, S., Gu, J., Yamazaki, S. and Shum, H. Y. (2004). Radiometric Calibration from a Single Image. *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)* 2, 938-945. <https://doi.org/10.1109/CVPR.2004.1315266>
- <a id="ref-liu2020singlehdr"></a>Liu, Y. L., Lai, W. S., Chen, Y. S., Kao, Y. L., Yang, M. H., Chuang, Y. Y. et al. (2020). Single-Image HDR Reconstruction by Learning to Reverse the Camera Pipeline. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 1651-1660. <https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Single-Image_HDR_Reconstruction_by_Learning_to_Reverse_the_Camera_Pipeline_CVPR_2020_paper.html>
- <a id="ref-loshchilov2019decoupled"></a>Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=Bkg6RiCqY7>
- <a id="ref-lukas2006digital"></a>Lukáš, J., Fridrich, J. and Goljan, M. (2006). Digital Camera Identification From Sensor Pattern Noise. *IEEE Transactions on Information Forensics and Security* 1(2), 205-214. <https://doi.org/10.1109/TIFS.2006.873602>
- <a id="ref-cameralogbench2026"></a>Ma, M., Hu, W., Wang, Q., Wang, Y., Zhao, J., Wang, Q. et al. (2026). MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve? arXiv:2611.32172. <https://arxiv.org/abs/2611.32172>
- <a id="ref-mitsunaga1999radiometric"></a>Mitsunaga, T. and Nayar, S. K. (1999). Radiometric Self Calibration. *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 374-380. <https://doi.org/10.1109/CVPR.1999.786966>
- <a id="ref-ng2007using"></a>Ng, T. T., Chang, S. F. and Tsui, M. P. (2007). Using Geometry Invariants for Camera Response Function Estimation. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1-8. <https://doi.org/10.1109/CVPR.2007.383000>
- <a id="ref-romano2020classification"></a>Romano, Y., Sesia, M. and Candès, E. (2020). Classification with Valid and Adaptive Coverage. *Advances in Neural Information Processing Systems* 33, 3581-3591. <https://proceedings.neurips.cc/paper_files/paper/2020/hash/244edd7e85dc81602b7615cd705545f5-Abstract.html>
- <a id="ref-sadinle2019least"></a>Sadinle, M., Lei, J. and Wasserman, L. (2019). Least Ambiguous Set-Valued Classifiers With Bounded Error Levels. *Journal of the American Statistical Association* 114(525), 223-234. <https://doi.org/10.1080/01621459.2017.1395341>
- <a id="ref-schick2023toolformer"></a>Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E. et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools. *Advances in Neural Information Processing Systems* 36, 68539-68551. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html>
- <a id="ref-schwartz2019deepisp"></a>Schwartz, E., Giryes, R. and Bronstein, A. M. (2019). DeepISP: Toward Learning an End-to-End Image Processing Pipeline. *IEEE Transactions on Image Processing* 28(2), 912-923. <https://doi.org/10.1109/TIP.2018.2872858>
- <a id="ref-suris2023vipergpt"></a>Surís, D., Menon, S. and Vondrick, C. (2023). ViperGPT: Visual Inference via Python Execution for Reasoning. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 11854-11864. <https://doi.org/10.1109/ICCV51070.2023.01092>
- <a id="ref-szegedy2016rethinking"></a>Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. and Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2818-2826. <https://doi.org/10.1109/CVPR.2016.308>
- <a id="ref-tobin2017domain"></a>Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W. and Abbeel, P. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 23-30. <https://doi.org/10.1109/IROS.2017.8202133>
- <a id="ref-tremblay2018training"></a>Tremblay, J., Prakash, A., Acuna, D., Brophy, M., Jampani, V., Anil, C. et al. (2018). Training Deep Networks with Synthetic Data: Bridging the Reality Gap by Domain Randomization. *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*. <https://doi.org/10.1109/CVPRW.2018.00143>
- <a id="ref-vazquezcorral2016log"></a>Vazquez-Corral, J. and Bertalmío, M. (2016). Log-Encoding Estimation for Color Stabilization of Cinematic Footage. *IEEE International Conference on Image Processing (ICIP)*, 3349-3353. <https://doi.org/10.1109/ICIP.2016.7532980>
- <a id="ref-vovk2005algorithmic"></a>Vovk, V., Gammerman, A. and Shafer, G. (2005). Algorithmic Learning in a Random World. *Springer, New York*. <https://doi.org/10.1007/b106715>
- <a id="ref-wilson1927probable"></a>Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association* 22(158), 209-212. <https://doi.org/10.1080/01621459.1927.10502953>
- <a id="ref-wu2024qbench"></a>Wu, H., Zhang, Z., Zhang, E., Chen, C., Liao, L., Wang, A. et al. (2024). Q-Bench: A Benchmark for General-Purpose Foundation Models on Low-level Vision. *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=0V5TVt9bk0>
- <a id="ref-yao2023react"></a>Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=WE_vluYUL-X>
<!-- END references -->

## Appendix A. All paired comparisons

<!-- BEGIN table:report_pairs -->
Paired differences in Log accuracy on the same clips; p is the two-sided paired bootstrap p (floored at 1/B), p (Holm) is Holm-Bonferroni adjusted over all 15 tests of the table. Source: `docs/stats/test.json`.

| a - b | difference [95 % CI] | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| `opus:full - opus:view` | +0.062 [+0.025, +0.102] | 0.0016 | 0.0160 | 40 / 19 |
| `opus:expert - opus:full` | +0.064 [+0.008, +0.121] | 0.0270 | 0.1620 | 50 / 33 |
| `opus:expert - opus:view` | +0.126 [+0.070, +0.181] | 0.0001 | 0.0015 | 58 / 24 |
| `opus:expert - specialist:seeds` | +0.060 [+0.025, +0.097] | 0.0004 | 0.0044 | 44 / 29 |
| `opus:expert - specialist:camera_both` | +0.072 [+0.038, +0.108] | 0.0002 | 0.0024 | 33 / 5 |
| `specialist:seeds - formula:formula` | +0.083 [+0.031, +0.135] | 0.0016 | 0.0160 | 60 / 21 |
| `opus:view - formula:formula` | +0.017 [-0.030, +0.066] | 0.5248 | 1.0000 | 35 / 23 |
| `specialist:seeds - opus:view` | +0.066 [+0.013, +0.119] | 0.0198 | 0.1386 | 68 / 34 |
| `specialist:seeds - opus:full` | +0.004 [-0.056, +0.062] | 0.9054 | 1.0000 | 63 / 56 |
| `sol:full - sol:view` | -0.087 [-0.125, -0.053] | 0.0001 | 0.0015 | 2 / 25 |
| `sol:expert - sol:full` | +0.072 [+0.015, +0.128] | 0.0134 | 0.1072 | 37 / 18 |
| `sol:expert - sol:view` | -0.015 [-0.075, +0.045] | 0.6860 | 1.0000 | 34 / 38 |
| `sol:view - opus:view` | +0.134 [+0.085, +0.185] | 0.0001 | 0.0015 | 51 / 13 |
| `sol:full - opus:full` | -0.015 [-0.060, +0.030] | 0.5448 | 1.0000 | 28 / 34 |
| `sol:expert - opus:expert` | -0.008 [-0.043, +0.028] | 0.7162 | 1.0000 | 16 / 23 |
<!-- END table:report_pairs -->

*Table A1. All paired tests on the test slice.*

Opus with the specialist agrees with the specialist on 69 %<!-- num:expert_agrees_specialist --> of Log calls; when they disagree, the LLM is right
47<!-- num:expert_disagree_llm_right --> times, the specialist 9<!-- num:expert_disagree_specialist_right --> times, and both are wrong 106<!-- num:expert_disagree_both_wrong --> times. The dev-slice tests, including GPT-6.2 Sol, are in
Table D2.

## Appendix B. Specialist: ablations, seeds and robustness

### B.1 Design ablations

<!-- BEGIN table:report_ablations -->
Specialist design ablations, seed 0 each, chosen and evaluated on real_dev (65 Log clips; Wilson 95 % CI) and the benchmark's synthetic scenes (`synth_scene`, 550 Log clips), never on the test slice. Synthetic validation is on held-out panoramas rendered with each arm. The last row is the range over the five seeds of the frozen config. Source: `docs/stats/report_ablations.json` (from `runs/model/*/metrics.json`) and `docs/stats/seed_spread.json`.

| run | render arm | branches | steps | synth val (formula / exposure / camera) | real_dev Log acc | real_dev macro | real_dev not-Log recall | synth_scene Log acc |
|---|---|---|---|---|---|---|---|---|
| `camera_both` | camera | both | 20000 | 0.37 / 0.37 / 0.44 | 0.200 [0.121, 0.313] | 0.223 | 0.947 | 0.255 |
| `exposure_both` | exposure | both | 20000 | 0.38 / 0.39 / 0.35 | 0.185 [0.109, 0.296] | 0.193 | 0.947 | 0.238 |
| `formula_both` | formula | both | 20000 | 0.82 / 0.18 / 0.17 | 0.077 [0.033, 0.168] | 0.053 | 1.000 | 0.604 |
| `camera_image` | camera | image | 20000 | 0.34 / 0.35 / 0.51 | 0.154 [0.086, 0.261] | 0.143 | 1.000 | 0.180 |
| `camera_hist` | camera | hist | 20000 | 0.37 / 0.31 / 0.34 | 0.123 [0.064, 0.225] | 0.107 | 0.947 | 0.335 |
| `camera_both_long` | camera | both | 40000 | 0.33 / 0.33 / 0.45 | 0.169 [0.097, 0.278] | 0.165 | 1.000 | 0.165 |
| 5 seeds of `camera_both` | camera | both | 20000 | 0.36 / 0.36 / 0.46 | 0.185 - 0.200 | - | - | 0.238 - 0.276 |
<!-- END table:report_ablations -->

*Table B1. Design ablations of the specialist; the test slice was not used.*

Trained on the `formula` arm, the network reaches 0.82<!-- num:abl_formula_val_formula --> on held-out `formula` renders but only 0.17<!-- num:abl_formula_val_camera --> on `camera`
renders, so its real-footage collapse also shows on realistic synthetic data. The histogram branch alone scores
0.335<!-- num:abl_hist_synth_scene --> on synth_scene despite 0.123<!-- num:abl_hist_dev --> on real_dev. Training twice as long gives 0.169<!-- num:abl_long_dev --> on real_dev and 0.165<!-- num:abl_long_synth_scene --> on
synth_scene. With 65 dev Log clips the Wilson score CIs ([Wilson, 1927](#ref-wilson1927probable)) of all rows
overlap; the `formula` arm's drop is the largest.

**Training scenes.** Synthetic validation accuracy rises from 0.324<!-- num:scale_synthval_25 --> (25 % of the panoramas) to 0.379<!-- num:scale_synthval_50 --> (50 %) to
0.445<!-- num:scale_synthval_100 --> (100 %), and both reduced points lie below the five-seed band at 100 %
([findings_ablations.md](findings_ablations.md)). On real_dev the reduced runs also score lower (0.108<!-- num:scale_dev_25 --> and
0.092<!-- num:scale_dev_50 -->), but their CIs overlap the full run's.

**A second data round.** Three further training-data changes (codec, optics and graded-negative augmentation)
were selected under a rule fixed before training; every variant's composite dev score (0.165<!-- num:v2_optics_comp --> to 0.175<!-- num:v2_codec_comp -->) fell
below the v1 five-seed band (0.191<!-- num:v2_band_comp_min --> to 0.220<!-- num:v2_band_comp_max -->), so no variant was evaluated on the test slice
([findings_v2_dev.md](findings_v2_dev.md)).

### B.2 Seed variance

<!-- BEGIN table:report_seeds -->
Log accuracy of the five training seeds of the frozen specialist config (seeds 0-4; seeds 3 and 4 trained after the headline evaluation, nothing re-tuned). sd is over seeds (training noise only). Source: `docs/stats/seed_spread.json`.

| set | Log clips | seeds 0 / 1 / 2 / 3 / 4 | mean | sd | min - max |
|---|---|---|---|---|---|
| `real_dev` | 65 | 0.200 / 0.185 / 0.200 / 0.185 / 0.200 | 0.194 | 0.008 | 0.185 - 0.200 |
| `real_test` | 265 | 0.158 / 0.166 / 0.185 / 0.143 / 0.196 | 0.170 | 0.021 | 0.143 - 0.196 |
| `synth_scene` | 550 | 0.255 / 0.238 / 0.256 / 0.245 / 0.276 | 0.254 | 0.014 | 0.238 - 0.276 |
| `reencode` | 66 | 0.227 / 0.288 / 0.197 / 0.242 / 0.273 | 0.245 | 0.036 | 0.197 - 0.288 |
| `real_chart` | 30 | 0.600 / 0.533 / 0.567 / 0.567 / 0.133 | 0.480 | 0.195 | 0.133 - 0.600 |
| synthetic validation (`camera` arm) | - | 0.445 / 0.497 / 0.435 / 0.468 / 0.438 | 0.457 | 0.026 | 0.435 - 0.497 |
<!-- END table:report_seeds -->

*Table B2. Training-seed spread of the frozen specialist configuration.*

The three-seed headline mean (0.170<!-- num:spread_test_acc_headline -->) equals the five-seed mean. Neither real_dev (every seed at 0.185<!-- num:spread_dev_acc_min --> or
0.200<!-- num:spread_dev_acc_max -->) nor the synthetic validation can rank seeds: seed 1 has the best synthetic score (0.497<!-- num:spread_synthval_seed1 -->) and a middling
test score (0.166<!-- num:spread_test_acc_seed1 -->). One seed can fail a whole set: seed 4 is right on 0.133<!-- num:spread_chart_acc_seed4 --> of the photographed charts against
0.533<!-- num:spread_chart_acc_seed1 --> to 0.600<!-- num:spread_chart_acc_seed0 --> for the others, because half of that set is a single curve (LogC4). The seed range is wider than the
half-width of a single seed's CI.

### B.3 Robustness to delivery degradations

<!-- BEGIN table:report_robustness -->
Frozen specialist under one delivery degradation at a time, on real_dev (mildest and strongest level of each knob; all levels in `docs/tables/robustness.md`). Mean ± sd over the five seed checkpoints. Source: `docs/stats/robustness.json`.

| degradation | level | Log acc | answers changed | Log called not-Log | not-Log recall |
|---|---|---|---|---|---|
| clean | - | 0.194 ± 0.008 | - | 0.185 | 0.958 |
| jpeg | q90 | 0.157 ± 0.030 | 0.236 | 0.237 | 0.968 |
| jpeg | q30 | 0.102 ± 0.044 | 0.433 | 0.354 | 0.968 |
| h264 | CRF 23 | 0.160 ± 0.030 | 0.295 | 0.295 | 0.968 |
| h264 | CRF 44 | 0.022 ± 0.008 | 0.540 | 0.532 | 0.979 |
| downscale | 1/2 | 0.185 ± 0.011 | 0.021 | 0.182 | 0.958 |
| downscale | 1/8 | 0.172 ± 0.020 | 0.126 | 0.157 | 0.958 |
| noise | sd 1 | 0.185 ± 0.015 | 0.050 | 0.169 | 0.958 |
| noise | sd 8 | 0.117 ± 0.056 | 0.386 | 0.105 | 0.937 |
| exposure | -1 EV | 0.175 ± 0.023 | 0.198 | 0.185 | 1.000 |
| exposure | +1 EV | 0.206 ± 0.018 | 0.200 | 0.160 | 0.937 |
| contrast | 0.25 | 0.105 ± 0.030 | 0.350 | 0.348 | 0.968 |
| contrast | 1 | 0.037 ± 0.014 | 0.593 | 0.815 | 1.000 |
<!-- END table:report_robustness -->

*Table B3. The specialist under delivery degradations on real_dev (dev only).*

![Figure B1. The specialist under one delivery degradation at a time: mean of five seeds, band ±1 sd (dev and synthetic sets only).](figures/robustness.png)

At contrast weight 1, Log accuracy falls to 0.037<!-- num:rb_dev_con100 --> with 0.815<!-- num:rb_dev_con100_l2n --> of Log clips called not-Log. Re-compression costs accuracy
at every setting (at CRF 23, 0.295<!-- num:rb_dev_h23_chg --> of answers change). Noise sensitivity depends on the seed (sd over seeds 0.056<!-- num:rb_dev_noise8_sd --> at
noise sd 8), another argument for ensembling.

## Appendix C. Selective prediction and calibration

<!-- BEGIN table:report_selective -->
Specialist seed ensemble with a reject option; thresholds and conformal quantiles calibrated on real_dev (84 clips), evaluated on the test slice; 95 % clip-bootstrap CIs (2000 resamples, each re-calibrating on resampled dev clips). Source: `docs/stats/selective_test.json`.

| quantity | value |
|---|---|
| accuracy at full coverage (ensemble argmax) | 0.162 [0.121, 0.208] |
| AURC, max softmax (no-information scorer / oracle) | 0.773 [0.693, 0.844] (0.838 / 0.544) |
| selective accuracy at 20 % / 50 % coverage | 0.302 [0.170, 0.434] / 0.211 [0.150, 0.286] |
| 80% target: test coverage (dev coverage) | 0.721 [0.625, 0.814] (0.810) |
| 80% target: probe abstention, `raw` rule (minus normal questions) | 0.453 [0.351, 0.570] (+0.117 [+0.079, +0.158]) |
| 80% target: dual metric (right, and abstains on the probe twin) | 0.117 [0.083, 0.159] |
| 90% target: test coverage (dev coverage) | 0.830 [0.731, 0.895] (0.905) |
| 90% target: probe abstention, `raw` rule (minus normal questions) | 0.332 [0.245, 0.453] (+0.125 [+0.087, +0.162]) |
| 90% target: dual metric (right, and abstains on the probe twin) | 0.125 [0.087, 0.166] |
| conformal LAC, alpha = 0.1: coverage / mean set size (of 15) | 0.909 [0.849, 0.962] / 12.7 [11.4, 14.0] |
| conformal LAC, alpha = 0.2: coverage / mean set size (of 15) | 0.845 [0.755, 0.913] / 11.0 [9.1, 12.6] |
| conformal APS, alpha = 0.1: coverage / mean set size (of 15) | 0.902 [0.815, 0.955] / 12.8 [10.9, 13.7] |
| conformal APS, alpha = 0.2: coverage / mean set size (of 15) | 0.823 [0.740, 0.891] / 10.6 [8.7, 12.4] |
<!-- END table:report_selective -->

*Table C1. The specialist ensemble with a reject option and with conformal prediction sets.*

The gold-class probability is below 0.05 on 58 %<!-- num:sel_gold_prob_below_005 --> of test Log clips. Ensemble disagreement ranks errors no better than
max softmax (vote-entropy AURC gain −0.034 [−0.069, −0.002]<!-- num:aurc_gain_vote_entropy --> against −0.065 [−0.120, −0.015]<!-- num:aurc_gain_msp -->), partly because three seeds give a
three-valued vote entropy. The 80 % threshold (t = 0.438<!-- num:msp80_threshold -->) under-covers on test; its CI only just reaches the target. On
the probe, renormalising the remaining classes makes the model *more* confident, so the renormalised rule cannot
tell a probe from a normal question (AUROC 0.503<!-- num:probe_auroc_msp_renorm -->); the `raw` rule abstains on the probe 0.969<!-- num:msp80_raw_abstain_given_correct --> of the time when
it had been right on the normal question. The conformal sets are large because the calibrated LAC quantile is
0.999<!-- num:lac10_qhat -->. A temperature fitted on dev (T ≈ 2.84<!-- num:cal_T_mean -->) lowers the dev expected calibration error from 0.341<!-- num:cal_dev_ece_before --> to 0.113<!-- num:cal_dev_ece_loo -->
(leave-one-clip-out), but cannot change the ranking, so it cannot fix the reject option.

## Appendix D. Opus vs GPT-6.2 Sol, reasoning effort and cost

<!-- BEGIN table:report_dev -->
Dev slice: 65 Log and 19 not-Log clips, both models at medium effort; Opus ran 2 option orders, Sol 1. 95 % clip-bootstrap CIs. Source: `docs/stats/dev.json`.

| arm | Opus Log acc | Sol Log acc | Opus not-Log recall | Sol not-Log recall | Opus probe: abstains | Sol probe: abstains |
|---|---|---|---|---|---|---|
| frames only | 0.100 [0.038, 0.169] | 0.185 [0.092, 0.277] | 0.684 | 0.947 | 0.000 | 0.200 |
| + measurement tools | 0.177 [0.100, 0.262] | 0.108 [0.046, 0.185] | 0.684 | 0.789 | 0.000 | 0.508 |
| + tools + specialist | 0.223 [0.131, 0.323] | 0.292 [0.185, 0.400] | 0.816 | 0.947 | 0.000 | 0.154 |
| Specialist, mean of 3 seeds | 0.195 [0.113, 0.287] |  | 0.947 |  | n/a |  |
| Formula baseline (training-free) | 0.062 [0.015, 0.123] |  | 0.000 |  | n/a |  |
<!-- END table:report_dev -->

*Table D1. Both models on the dev slice. Pilot only: 65 Log clips, prompts and tools tuned on this slice, Sol
with one option order.*

<!-- BEGIN table:report_dev_pairs -->
Paired differences in Log accuracy on the same clips; p is the two-sided paired bootstrap p (floored at 1/B), p (Holm) is Holm-Bonferroni adjusted over all 15 tests of the table. Source: `docs/stats/dev.json`.

| a - b | difference [95 % CI] | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| `opus:full - opus:view` | +0.077 [+0.008, +0.154] | 0.0332 | 0.3888 | 9 / 3 |
| `opus:expert - opus:full` | +0.046 [-0.062, +0.154] | 0.4314 | 1.0000 | 12 / 8 |
| `opus:expert - opus:view` | +0.123 [+0.015, +0.238] | 0.0324 | 0.3888 | 15 / 6 |
| `opus:expert - specialist:seeds` | +0.028 [-0.041, +0.100] | 0.4020 | 1.0000 | 9 / 6 |
| `opus:expert - specialist:camera_both` | +0.023 [-0.038, +0.085] | 0.5478 | 1.0000 | 5 / 3 |
| `specialist:seeds - formula:formula` | +0.133 [+0.041, +0.231] | 0.0058 | 0.0812 | 15 / 2 |
| `opus:view - formula:formula` | +0.038 [-0.054, +0.131] | 0.4690 | 1.0000 | 9 / 4 |
| `specialist:seeds - opus:view` | +0.095 [-0.018, +0.205] | 0.0996 | 0.7856 | 15 / 8 |
| `specialist:seeds - opus:full` | +0.018 [-0.100, +0.133] | 0.7822 | 1.0000 | 13 / 12 |
| `sol:full - sol:view` | -0.077 [-0.154, -0.015] | 0.0100 | 0.1300 | 0 / 5 |
| `sol:expert - sol:full` | +0.185 [+0.092, +0.277] | 0.0001 | 0.0015 | 12 / 0 |
| `sol:expert - sol:view` | +0.108 [+0.000, +0.215] | 0.0832 | 0.7488 | 11 / 4 |
| `sol:view - opus:view` | +0.085 [-0.008, +0.185] | 0.0982 | 0.7856 | 10 / 5 |
| `sol:full - opus:full` | -0.069 [-0.177, +0.031] | 0.1942 | 1.0000 | 6 / 11 |
| `sol:expert - opus:expert` | +0.069 [+0.000, +0.146] | 0.0694 | 0.6940 | 8 / 2 |
<!-- END table:report_dev_pairs -->

*Table D2. All paired tests on the dev slice.*

Sol's specialist gain is 12<!-- num:dev_pair_sol_expert_full_better --> clips better and 0<!-- num:dev_pair_sol_expert_full_worse --> worse. With tools Opus improves (+0.077<!-- num:dev_pair_opus_full_view -->, p = 0.033<!-- num:dev_pair_opus_full_view_p -->, Holm
0.39<!-- num:dev_pair_opus_full_view_holm -->) and Sol gets worse (−0.077<!-- num:dev_pair_sol_full_view -->, p = 0.010<!-- num:dev_pair_sol_full_view_p -->, Holm 0.13<!-- num:dev_pair_sol_full_view_holm -->). On identical prompts (option order 0 only), Sol − Opus
with the specialist is +0.077<!-- num:dev_r0_pair_expert --> (p = 0.066<!-- num:dev_r0_pair_expert_p -->). Sol's abstention on dev (Table D1, Section 6.5)
matches the test pattern (Section 7).

<!-- BEGIN table:report_effort -->
Claude Opus 5.5 on the dev slice at two reasoning efforts (same prompt version, same harness; the high-effort queue ran `view` / `measure` / `full`, the medium one `view` / `full` / `expert`). 65 Log and 19 not-Log clips, 2 option orders, 95 % clip-bootstrap CIs. Source: `docs/stats/report_effort.json` (from `runs/agent/dev__opus.jsonl`, `dev__opus_med.jsonl`).

| effort | arm | Log acc | not-Log recall | probe: abstains | median tool calls | median latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|
| high | frames only | 0.115 [0.054, 0.185] | 0.711 | 0.000 | 3 | 17.0 | 0.072 |
| high | + image statistics | 0.123 [0.054, 0.192] | 0.947 | 0.000 | 7 | 36.6 | 0.149 |
| high | + measurement tools | 0.200 [0.115, 0.292] | 0.684 | 0.000 | 9 | 33.2 | 0.176 |
| medium | frames only | 0.100 [0.038, 0.169] | 0.684 | 0.000 | 3 | 15.7 | 0.069 |
| medium | + measurement tools | 0.177 [0.100, 0.262] | 0.684 | 0.000 | 6 | 23.4 | 0.118 |
| medium | + tools + specialist | 0.223 [0.131, 0.323] | 0.816 | 0.000 | 5 | 22.7 | 0.096 |

| a - b (paired, dev) | difference [95 % CI] | p | clips a better / b better |
|---|---|---|---|
| `high:view - medium:view` | +0.015 [-0.023, +0.062] | 0.5846 | 5 / 3 |
| `high:full - medium:full` | +0.023 [-0.031, +0.077] | 0.4768 | 6 / 4 |
<!-- END table:report_effort -->

*Table D3. High vs medium effort for Opus on the dev slice.*

High effort gives +0.015<!-- num:eff_pair_view --> with frames only; with tools it takes 33.2<!-- num:eff_lat_high_full --> s instead of 23.4<!-- num:dev_lat_opus_full --> s (median). The high-effort
`measure` arm (image statistics without the formula tools) barely moves accuracy (0.123<!-- num:eff_high_measure --> vs 0.115<!-- num:eff_high_view --> for frames
only) but raises not-Log recall to 0.947<!-- num:eff_high_measure_notlog -->; the formula tools of the `full` arm are what moves Log accuracy (0.200<!-- num:eff_high_full -->).

<!-- BEGIN table:report_usage -->
Per call on the dev slice (`curve` and `curve_absent`), medians unless noted. Latency is wall-clock and includes CLI start-up; calls that waited on a usage cap or were retried are excluded from it. Token counts are session totals as each CLI reports them (cached prompt tokens are counted differently), so compare orders of magnitude. Cost is the Claude Code CLI's list-price equivalent; both runs used subscriptions. Source: `docs/stats/dev.json` (`usage`).

| system | records | latency (s) | tool calls | input tokens | output tokens | mean cost (USD) |
|---|---|---|---|---|---|---|
| Claude Opus 5.5, frames only | 298 | 15.7 | 3 | 9909 | 976 | 0.069 |
| Claude Opus 5.5, + measurement tools | 298 | 23.4 | 6 | 25320 | 1497 | 0.118 |
| Claude Opus 5.5, + tools + specialist | 298 | 22.7 | 5 | 20836 | 1256 | 0.096 |
| GPT-6.2 Sol, frames only | 149 | 68.6 | 3 | 93240 | 2547 | not reported |
| GPT-6.2 Sol, + measurement tools | 149 | 42.0 | 31 | 120168 | 1178 | not reported |
| GPT-6.2 Sol, + tools + specialist | 149 | 45.5 | 29 | 113749 | 1121 | not reported |
<!-- END table:report_usage -->

*Table D4. Usage per call on the dev slice.*

The Opus specialist arm costs less than the tools arm (0.096<!-- num:dev_cost_opus_expert --> vs 0.118<!-- num:dev_cost_opus_full --> USD; frames only 0.069<!-- num:dev_cost_opus_view -->) and makes fewer
tool calls (median 5<!-- num:dev_tools_opus_expert -->). Sol's tool calls are mostly `decode_region` and `sample_region`; one Sol call made
1100<!-- num:dev_tools_sol_full_max --> tool calls, and the Codex CLI reports no price. We did not benchmark the specialist's latency.

### D.1 Opus vs GPT-6.2 Sol on the test slice

<!-- BEGIN table:report_test_models -->
Claude Opus 5.5 vs GPT-6.2 Sol on the held-out test slice (265 Log clips), both at medium effort. Sol ran one option order (order 0), so the comparison is paired on that order, the identical prompt for both models; the Opus column with 2 orders is the headline number of Table 1. p (Holm) is adjusted over the 15 tests of `docs/stats/test_r0.md`; *same answer* is the share of Log questions where both models chose the same option. Source: `docs/stats/test_r0.json` and `docs/stats/test.json`.

| arm | Opus Log acc (2 orders) | Opus Log acc (order 0) | Sol Log acc (order 0) | Sol − Opus (order 0) | p (Holm) | same answer |
|---|---|---|---|---|---|---|
| frames only | 0.104 [0.072, 0.138] | 0.098 [0.064, 0.136] | 0.238 [0.189, 0.291] | +0.140 [+0.087, +0.196] | 0.0015 | 0.208 |
| + measurement tools | 0.166 [0.128, 0.206] | 0.162 [0.121, 0.208] | 0.151 [0.109, 0.196] | -0.011 [-0.064, +0.042] | 1.0000 | 0.211 |
| + tools + specialist | 0.230 [0.185, 0.279] | 0.211 [0.166, 0.264] | 0.223 [0.174, 0.275] | +0.011 [-0.026, +0.049] | 1.0000 | 0.743 |

Answers on Log clips when the true curve is offered (order 0): share answered `sony_slog3` (its gold share is 0.091) and share answered `undetermined`, with 95 % clip-bootstrap CIs.

| system | answers `sony_slog3` | answers `undetermined` |
|---|---|---|
| Claude Opus 5.5, frames only | 0.389 [0.328, 0.449] | 0.000 [0.000, 0.000] |
| Claude Opus 5.5, + measurement tools | 0.543 [0.483, 0.604] | 0.000 [0.000, 0.000] |
| Claude Opus 5.5, + tools + specialist | 0.075 [0.045, 0.109] | 0.000 [0.000, 0.000] |
| GPT-6.2 Sol, frames only | 0.272 [0.219, 0.325] | 0.260 [0.208, 0.313] |
| GPT-6.2 Sol, + measurement tools | 0.136 [0.098, 0.177] | 0.449 [0.389, 0.509] |
| GPT-6.2 Sol, + tools + specialist | 0.038 [0.015, 0.060] | 0.000 [0.000, 0.000] |
<!-- END table:report_test_models -->

*Table D5. Opus vs GPT-6.2 Sol on the test slice, paired on the option order both models ran.*

## Appendix E. Recall per curve

<!-- BEGIN table:report_curves -->
Recall per gold curve on the test slice (descriptive: several curves have few clips). Rows sorted by number of clips. Last column: the most frequent wrong answer of Opus with tools on that curve, among its eight most frequent confusions. Source: `docs/stats/test.json`.

| gold curve | clips | specialist (3 seeds) | Opus frames | Opus tools | Opus tools + spec. | Sol tools + spec. | Opus tools: top confusion |
|---|---|---|---|---|---|---|---|
| `dji_dlog` | 43 | 0.02 | 0.29 | 0.35 | 0.37 | 0.44 | `dji_dlogm` 36% |
| `red_log3g10` | 42 | 0.40 | 0.06 | 0.02 | 0.37 | 0.36 | `sony_slog3` 49% |
| `fuji_flog2c` | 25 | 0.04 | 0.00 | 0.00 | 0.04 | 0.04 | `sony_slog3` 68% |
| `apple_log2` | 24 | 0.10 | 0.00 | 0.00 | 0.10 | 0.04 | `sony_slog3` 52% |
| `sony_slog3` | 24 | 0.01 | 0.44 | 0.71 | 0.15 | 0.12 | - |
| `arri_logc3` | 20 | 0.28 | 0.07 | 0.05 | 0.33 | 0.20 | `sony_slog3` 85% |
| `arri_logc4` | 18 | 0.15 | 0.00 | 0.03 | 0.03 | 0.00 | `sony_slog3` 69% |
| `canon_clog3` | 17 | 0.47 | 0.00 | 0.26 | 0.47 | 0.41 | - |
| `canon_clog2` | 16 | 0.06 | 0.00 | 0.00 | 0.06 | 0.06 | `sony_slog3` 75% |
| `bmd_film_gen5` | 13 | 0.08 | 0.00 | 0.00 | 0.08 | 0.15 | - |
| `nikon_nlog` | 10 | 0.43 | 0.00 | 0.00 | 0.40 | 0.50 | - |
| `apple_log` | 9 | 0.07 | 0.06 | 0.56 | 0.17 | 0.11 | - |
| `kine_log3` | 4 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| `not_log` | 58 | 0.97 | 0.70 | 0.53 | 0.92 | 0.98 | - |
<!-- END table:report_curves -->

*Table E1. Per-curve recall of every system on the test slice.*

Opus's prediction entropy over Log clips is 2.0<!-- num:entropy_opus_view --> bits with frames only and 2.4<!-- num:entropy_opus_full --> with tools, against 3.75<!-- num:entropy_opus_expert --> with the
specialist.

## Appendix F. Follow-up studies

<!-- BEGIN table:report_generalisation -->
Log accuracy on the benchmark's two other real subsets, with the test slice (Table 1) for reference. `real_chart`: 30 Log clips of colour charts shot in camera; `reencode`: 72 Log and 12 not-Log frames re-encoded from 6 source scenes. Opus ran at medium effort with 2 option orders on a single frame per item (these subsets ship one); the specialist and the formula baseline saw the same frame. 95 % clip-bootstrap CIs. The high-effort row (expert arm only) ran after the medium-effort arms; its two tests per subset (vs medium effort, vs the specialist) are Holm-adjusted as a family of their own, so the planned tests keep their p-values. Its test-slice value is from `docs/stats/effort_test.json`. Source: `docs/stats/generalisation.json`.

| system | test slice (265) | `real_chart` (30) | `reencode` (72) |
|---|---|---|---|
| Formula baseline (training-free) | 0.087 [0.053, 0.121] | 0.067 [0.000, 0.167] | 0.139 [0.069, 0.222] |
| Specialist, mean of 3 seeds | 0.170 [0.133, 0.211] | 0.567 [0.389, 0.733] | 0.218 [0.139, 0.301] |
| Claude Opus 5.5, frames only | 0.104 [0.072, 0.138] | 0.167 [0.083, 0.250] | 0.083 [0.028, 0.153] |
| Claude Opus 5.5, + measurement tools | 0.166 [0.128, 0.206] | 0.700 [0.550, 0.850] | 0.104 [0.042, 0.181] |
| Claude Opus 5.5, + tools + specialist | 0.230 [0.185, 0.279] | 0.700 [0.550, 0.850] | 0.201 [0.125, 0.292] |
| Claude Opus 5.5, + tools + specialist, high effort | 0.234 [0.187, 0.283] | 0.700 [0.550, 0.850] | 0.188 [0.104, 0.278] |
| Always the most frequent gold curve | 0.162 (`dji_dlog`) | 0.500 (`arri_logc4`) | 0.083 (12 curves tied) |

| subset | a - b (paired) | difference [95 % CI] | p (Holm, per subset) | clips a better / b better |
|---|---|---|---|---|
| real_chart | `opus:expert - specialist:seeds` | +0.133 [+0.050, +0.233] | 0.0024 | 7 / 0 |
| real_chart | `opus:expert - opus:full` | +0.000 [-0.083, +0.083] | 1.0000 | 3 / 3 |
| real_chart | `opus:full - opus:view` | +0.533 [+0.350, +0.700] | 0.0006 | 21 / 2 |
| reencode | `opus:expert - specialist:seeds` | -0.016 [-0.090, +0.058] | 1.0000 | 9 / 12 |
| reencode | `opus:expert - opus:full` | +0.097 [+0.007, +0.194] | 0.2280 | 12 / 5 |
| reencode | `opus:full - opus:view` | +0.021 [-0.028, +0.069] | 1.0000 | 3 / 1 |
| real_chart | `opus@high:expert - opus:expert` | +0.000 [-0.050, +0.050] | 1.0000 (own family) | 1 / 1 |
| real_chart | `opus@high:expert - specialist:seeds` | +0.133 [+0.039, +0.244] | 0.0044 (own family) | 6 / 0 |
| reencode | `opus@high:expert - opus:expert` | -0.014 [-0.049, +0.021] | 0.8024 (own family) | 2 / 4 |
| reencode | `opus@high:expert - specialist:seeds` | -0.030 [-0.100, +0.039] | 0.8024 (own family) | 7 / 11 |
<!-- END table:report_generalisation -->

*Table F1. Other real subsets; Holm within each subset.*

<!-- BEGIN table:report_effort_test -->
Claude Opus 5.5 on the held-out test slice at low, medium and high reasoning effort (medium is Table 1), same prompt, tools and harness; 265 Log and 58 not-Log clips, 2 option orders each, 95 % clip-bootstrap CIs. Per call (`curve` and `curve_absent`): median tool calls, thinking tokens and wall-clock latency; mean cost is the Claude Code CLI's list-price equivalent. *answered*: share of questions with a valid answer (the protocol rejects an answer given without viewing a frame; only low:expert has such questions). A question without a valid answer counts as wrong; *on answered questions* pairs only the questions both runs answered, a subset the failing run selected. Usage columns cover answered calls. Source: `docs/stats/effort_test.json`, thinking tokens from `docs/stats/effort_traces.json` (per-call traces).

| effort | arm | Log acc | not-Log recall | probe: abstains | answered | tool calls | thinking tokens | latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|---|---|
| medium | frames only | 0.104 [0.072, 0.138] | 0.698 | 0.000 | 1.000 | 3 | 249 | 15.4 | 0.069 |
| high | frames only | 0.092 [0.062, 0.126] | 0.655 | 0.000 | 1.000 | 3 | 351 | 16.9 | 0.072 |
| medium | + measurement tools | 0.166 [0.128, 0.206] | 0.534 | 0.000 | 1.000 | 6 | 506 | 23.8 | 0.121 |
| high | + measurement tools | 0.183 [0.142, 0.226] | 0.586 | 0.000 | 1.000 | 9 | 1010 | 32.4 | 0.182 |
| low | + tools + specialist | 0.075 [0.049, 0.104] | 0.810 | 0.000 | 0.395 | 4 | 94 | 17.8 | 0.056 |
| medium | + tools + specialist | 0.230 [0.185, 0.279] | 0.922 | 0.000 | 1.000 | 6 | 368 | 23.7 | 0.100 |
| high | + tools + specialist | 0.234 [0.187, 0.283] | 0.897 | 0.000 | 1.000 | 10 | 1020 | 33.0 | 0.177 |

| effort | arm | − medium (paired) | p (Holm, 4 tests) | clips better / medium better | on answered questions | cost ratio | thinking ratio | latency ratio |
|---|---|---|---|---|---|---|---|---|
| high | frames only | -0.011 [-0.038, +0.013] | 0.8432 | 13 / 17 | - | 1.04× | 1.46× | 1.09× |
| high | + measurement tools | +0.017 [-0.009, +0.045] | 0.7602 | 25 / 20 | - | 1.50× | 2.15× | 1.42× |
| low | + tools + specialist | -0.155 [-0.196, -0.115] | 0.0004 | 3 / 56 | -0.008 [-0.041, +0.023] | 0.59× | 0.29× | 0.73× |
| high | + tools + specialist | +0.004 [-0.021, +0.028] | 0.8432 | 16 / 15 | - | 1.77× | 2.87× | 1.44× |
<!-- END table:report_effort_test -->

*Table F2. Low, medium and high effort on the test slice.*

<!-- BEGIN table:report_frames_test -->
Claude Opus 5.5 on the held-out test slice with one frame (the clip's middle frame, `single`) instead of the default three (`k3`), medium effort; 265 Log and 58 not-Log clips, 2 option orders each, 95 % clip-bootstrap CIs. *same answer*: share of Log questions answered identically. Source: `docs/stats/frames_test.json`.

| frames | arm | Log acc | not-Log recall | answers S-Log3 (Log clips) | tool calls | latency (s) | mean cost (USD) |
|---|---|---|---|---|---|---|---|
| single | + tools + specialist | 0.219 [0.172, 0.266] | 0.914 | 0.087 | 4 | 19.9 | 0.080 |
| k3 | + tools + specialist | 0.230 [0.185, 0.279] | 0.922 | 0.058 | 6 | 23.7 | 0.100 |

| a - b (paired) | difference [95 % CI] | p (Holm, 1 test) | clips a better / b better | same answer | cost ratio | tool-call ratio | latency ratio |
|---|---|---|---|---|---|---|---|
| single:expert - k3:expert | -0.011 [-0.042, +0.019] | 0.5416 | 18 / 22 | 0.751 | 0.80× | 0.77× | 0.83× |
<!-- END table:report_frames_test -->

*Table F3. Frame input on the test slice.*
