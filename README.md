<div align="center">

# camlog

**Which Log curve did this camera record? Three frames in, one of 17 answers out, with confidence intervals.**

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Python][badge-python]](pyproject.toml)
[![License][badge-license]](LICENSE)
[![Lint: ruff][badge-ruff]](pyproject.toml)

[**Report (PDF)**](docs/report.pdf) · [**Project page**](docs/site/index.html) ·
[**Demo video**](docs/demo/demo.mp4) · [**Docs**](#documentation) ·
[**Benchmark: CameraLogBench**](https://github.com/MediaStorm-Tech/MediaStormBench)

</div>

Colourists and VFX artists have to know how footage was encoded (Sony S-Log3, ARRI LogC3, Canon C-Log2, ...)
before they can grade it, and that metadata is often lost on the way. camlog identifies the curve from three
frames of a clip, on [CameraLogBench](https://arxiv.org/abs/2611.32172)'s 17 options (15 Log curves, `not_log`,
`undetermined`), in two ways:

| Track | Question |
|---|---|
| [**Specialist**](#what-is-inside) | Can a classifier trained *only* on synthetic renders of the vendors' published formulas recognise real footage? |
| [**Tool-calling LLM agents**](#what-is-inside) | Do measurement tools, and the specialist offered as a tool, make a frontier LLM better at it? |

**Headline** (held-out real test slice, 265<!-- num:test_n_log --> Log clips, 95 % clip-bootstrap CIs): Claude Opus 5.5 reaches
0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> Log-curve accuracy with measurement tools and the specialist as a tool, against
0.104 [0.072, 0.138]<!-- num:acc_opus_view --> from the frames alone. The specialist on its own reaches 0.170 [0.133, 0.211]<!-- num:acc_specialist --> on a CPU in seconds,
twice the training-free formula baseline (0.087 [0.053, 0.121]<!-- num:acc_formula -->). GPT-6.2 Sol with the same tools lands on the same
accuracy (0.223 [0.174, 0.275]<!-- num:acc_sol_expert -->; paired with Opus on identical prompts +0.011 [-0.026, +0.049]<!-- num:r0_pair_sol_opus_expert -->), but it gets there from the frames
alone too (0.238 [0.189, 0.291]<!-- num:acc_sol_view -->), so whether tools help depends on the model. The task is far from solved.

<p align="center">
  <img src="docs/figures/overview.png" alt="camlog overview: three frames of a clip go to the specialist (trained on synthetic renders of the vendor formulas) and to an LLM agent that calls measurement tools through a hermetic MCP server, optionally with the specialist as a tool; both answer one of 17 options, scored by the official scorer with clip-bootstrap CIs" width="100%">
</p>

<sub>Overview, drawn by `scripts/overview_figure.py`. The frames are a CC0 scene rendered by camlog with S-Log3
(`camlog/demo/examples/`), not benchmark data.</sub>

## News

- **2026-12-11** Second batch of follow-up runs: low effort mostly answers without viewing a frame, one frame does
  as well as three, and high effort changes nothing on the colour-chart and re-encoded clips either
  ([docs/findings_effort.md](docs/findings_effort.md), [docs/findings_generalisation.md](docs/findings_generalisation.md)).
- **2026-12-11** Follow-up runs of the frozen Opus agent: high reasoning effort on the test slice buys nothing
  ([docs/findings_effort.md](docs/findings_effort.md)); on the benchmark's colour-chart clips the measurement tools
  finally pay off ([docs/findings_generalisation.md](docs/findings_generalisation.md)).
- **2026-12-11** GPT-6.2 Sol on the held-out test slice, all three arms: with tools no difference from Opus is detected;
  from the frames alone it beats Opus by +0.140<!-- num:r0_pair_sol_opus_view --> on identical prompts, and tools make it worse ([docs/findings_test.md](docs/findings_test.md), findings 9-12).
- **2026-12-02** Technical report as a PDF ([docs/report.pdf](docs/report.pdf)), a static
  [project page](docs/site/index.html) and a [blog post](docs/blog.md).
- **2026-12-02** GPT-6.2 Sol joins the dev-slice comparison ([docs/findings_dev.md](docs/findings_dev.md)), and a
  preregistered specialist v2 ([docs/findings_v2_dev.md](docs/findings_v2_dev.md)): no candidate beat v1, so
  the test slice was not touched again.
- **2026-12-01** Robustness of the specialist to JPEG / H.264, downscaling, noise and exposure changes
  ([docs/findings_robustness.md](docs/findings_robustness.md)), and specialist ablations
  ([docs/findings_ablations.md](docs/findings_ablations.md)).
- **2026-12-01** Held-out test results, the `camlog` CLI, web demo, Docker image, CI and one-command
  reproduction (nothing is tagged or published yet).

## Results

<p align="center">
  <img src="docs/figures/accuracy_ci.png" alt="Accuracy on the 265 Log clips of the held-out real test slice, with 95 % bootstrap CIs" width="70%">
</p>

Held-out real test slice: 265<!-- num:test_n_log --> Log clips and 58<!-- num:test_n_notlog --> graded not-Log clips, run once and never used for tuning.
Brackets are 95 % clip-bootstrap CIs (10 000<!-- num:test_bootstrap --> resamples). The table is copied from
[docs/stats/test.md](docs/stats/test.md), which `python -m camlog.analysis` writes, and `tests/test_readme.py`
checks that the two agree. Bold: the highest point estimate per column (the CIs of the top rows overlap).

| system | Log acc | top-2 | right brand | not-Log recall | Log called not-Log |
|---|---|---|---|---|---|
| Formula baseline (`formula:formula`) | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.177 [0.132, 0.226] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Specialist, 3-seed mean (`specialist:seeds`) | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.225 [0.184, 0.269] | 0.971 [0.925, 1.000] | 0.116 [0.084, 0.148] |
| Opus, frames only (`opus:view`) | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.187 [0.142, 0.232] | 0.698 [0.586, 0.810] | 0.004 [0.000, 0.011] |
| Opus + measurement tools (`opus:full`) | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.264 [0.217, 0.315] | 0.534 [0.414, 0.647] | 0.004 [0.000, 0.009] |
| **Opus + tools + specialist** (`opus:expert`) | 0.230 [0.185, 0.279] | **0.400 [0.345, 0.455]** | **0.338 [0.283, 0.392]** | 0.922 [0.845, 0.983] | 0.009 [0.002, 0.021] |
| Sol, frames only (`sol:view`) | **0.238 [0.189, 0.291]** | 0.351 [0.294, 0.408] | 0.245 [0.192, 0.298] | 0.983 [0.948, 1.000] | 0.000 [0.000, 0.000] |
| Sol + measurement tools (`sol:full`) | 0.151 [0.109, 0.196] | 0.340 [0.283, 0.396] | 0.185 [0.140, 0.234] | 0.948 [0.879, 1.000] | 0.004 [0.000, 0.011] |
| Sol + tools + specialist (`sol:expert`) | 0.223 [0.174, 0.275] | 0.358 [0.302, 0.419] | 0.279 [0.226, 0.336] | 0.983 [0.948, 1.000] | 0.042 [0.019, 0.068] |

For scale: random guessing scores 1/17 over all options, or 1/16 (the dashed line) if `undetermined` is never
chosen; always answering the most frequent curve (`dji_dlog`) scores 16.2 %<!-- num:ref_majority_test --> Log accuracy but only 7.7 %<!-- num:ref_majority_test_macro --> macro recall
([docs/report.md](docs/report.md)). Opus ran at medium effort, once per arm, with 2 option orders per question
(3528 recorded calls). GPT-6.2 Sol ran later at medium effort with 1 option order (the first of Opus's two), all
three arms on all 323<!-- num:test_n_clips --> clips. The outputs without labels are in [results/agent/](results/README.md).

**Opus vs GPT-6.2 Sol, test slice, on identical prompts** (option order 0 only; source
[docs/stats/test_r0.md](docs/stats/test_r0.md)): Sol − Opus is -0.011 [-0.064, +0.042]<!-- num:r0_pair_sol_opus_full --> with tools and
+0.011 [-0.026, +0.049]<!-- num:r0_pair_sol_opus_expert --> with the specialist (Holm p = 1.0<!-- num:r0_pair_sol_opus_expert_holm -->), but +0.140 [+0.087, +0.196]<!-- num:r0_pair_sol_opus_view --> from the frames alone (Holm p = 0.0015<!-- num:r0_pair_sol_opus_view_holm -->).
With the specialist both models mostly follow it and give the same answer on 74 %<!-- num:r0_agree_expert --> of Log questions; with tools
alone they fail differently (Opus answers S-Log3, Sol `undetermined`).

**Opus vs GPT-6.2 Sol, dev slice** (65 Log and 19 not-Log clips; both at medium effort, Opus with 2 option
orders and Sol with 1; source [docs/stats/dev.md](docs/stats/dev.md), write-up
[docs/findings_dev.md](docs/findings_dev.md)). The dev slice was used for tuning, so these numbers are
optimistic; the test-slice comparison above supersedes it.

| arm | Opus Log acc | Sol Log acc | Opus not-Log recall | Sol not-Log recall |
|---|---|---|---|---|
| frames only (`view`) | 0.100 [0.038, 0.169]<!-- num:dev_acc_opus_view --> | 0.185 [0.092, 0.277]<!-- num:dev_acc_sol_view --> | 0.684<!-- num:dev_notlog_recall_opus_view --> | 0.947<!-- num:dev_notlog_recall_sol_view --> |
| + measurement tools (`full`) | 0.177 [0.100, 0.262]<!-- num:dev_acc_opus_full --> | 0.108 [0.046, 0.185]<!-- num:dev_acc_sol_full --> | 0.684<!-- num:dev_notlog_recall_opus_full --> | 0.789<!-- num:dev_notlog_recall_sol_full --> |
| + tools + specialist (`expert`) | 0.223 [0.131, 0.323]<!-- num:dev_acc_opus_expert --> | 0.292 [0.185, 0.400]<!-- num:dev_acc_sol_expert --> | 0.816<!-- num:dev_notlog_recall_opus_expert --> | 0.947<!-- num:dev_notlog_recall_sol_expert --> |

The specialist alone scores 0.195 [0.113, 0.287]<!-- num:dev_acc_specialist --> on the same clips. Sol with the specialist is ahead of Opus with the
specialist by +0.069 [+0.000, +0.146]<!-- num:dev_pair_expert -->, which is not significant after the Holm correction over the 15<!-- num:dev_n_pairs --> dev tests
(p = 0.69<!-- num:dev_pair_expert_holm -->).

**Follow-up runs of the frozen Opus agent** (nothing selected on them; sources
[docs/stats/generalisation.md](docs/stats/generalisation.md), [docs/stats/effort_test.md](docs/stats/effort_test.md) and
[docs/stats/frames_test.md](docs/stats/frames_test.md)).
Log accuracy on the benchmark's two other real subsets, one frame per item: `real_chart` (30<!-- num:gen_chart_n_log --> clips of a colour
chart shot in camera, half of them LogC4) and `reencode` (72<!-- num:gen_reenc_n_log --> Log frames re-encoded from 6<!-- num:gen_reenc_n_scenes --> real scenes):

| system | real_chart | reencode |
|---|---|---|
| Formula baseline | 0.067 [0.000, 0.167]<!-- num:gen_chart_formula --> | 0.139 [0.069, 0.222]<!-- num:gen_reenc_formula --> |
| Specialist, 3-seed mean | 0.567 [0.389, 0.733]<!-- num:gen_chart_spec --> | 0.218 [0.139, 0.301]<!-- num:gen_reenc_spec --> |
| Opus, frames only | 0.167 [0.083, 0.250]<!-- num:gen_chart_view --> | 0.083 [0.028, 0.153]<!-- num:gen_reenc_view --> |
| Opus + measurement tools | 0.700 [0.550, 0.850]<!-- num:gen_chart_full --> | 0.104 [0.042, 0.181]<!-- num:gen_reenc_full --> |
| Opus + tools + specialist | 0.700 [0.550, 0.850]<!-- num:gen_chart_expert --> | 0.201 [0.125, 0.292]<!-- num:gen_reenc_expert --> |
| Opus + tools + specialist, high effort | 0.700 [0.550, 0.850]<!-- num:gen_chart_expert_high --> | 0.188 [0.104, 0.278]<!-- num:gen_reenc_expert_high --> |
| Always the most frequent curve | 0.500<!-- num:gen_chart_majority --> | 0.083<!-- num:gen_reenc_majority --> |

With a chart in frame the measurement tools work; on re-encoded footage the test-slice ordering returns. On the
test slice, with the specialist and paired against the protocol's medium effort and three frames:

| setting | Log accuracy | paired difference | cost per call |
|---|---|---|---|
| high effort | 0.234 [0.187, 0.283]<!-- num:efft_acc_high_expert --> | +0.004 [-0.021, +0.028]<!-- num:efft_pair_expert --> | 1.77<!-- num:efft_ratio_cost_expert -->× |
| low effort (no valid answer counts as wrong) | 0.075 [0.049, 0.104]<!-- num:efft_acc_low_expert --> | −0.155 [−0.196, −0.115]<!-- num:efft_pair_low --> | 0.59<!-- num:efft_ratio_cost_low -->× |
| one frame instead of three | 0.219 [0.172, 0.266]<!-- num:frm_acc_single --> | −0.011 [−0.042, +0.019]<!-- num:frm_pair --> | 0.80<!-- num:frm_ratio_cost -->× |

At low effort Opus answers from the specialist and frame statistics without viewing a frame, which the harness
rejects: only 39.5 %<!-- num:efft_cov_low --> of its questions got a valid answer, and on those it matches medium.

### Findings

Differences are paired on the same clips; p-values are Holm-adjusted over all 15<!-- num:test_n_pairs --> paired tests of the test
slice ([docs/stats/test.md](docs/stats/test.md)).

1. **Measurement tools help an LLM, and the specialist offered as a tool gives the largest gain.** Claude Opus 5.5's Log
   accuracy goes from 0.104<!-- num:acc_opus_view --> with frames only, to 0.166<!-- num:acc_opus_full --> with measurement tools, to 0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> when the
   specialist is one of the tools. The paired gain from frames only to tools + specialist is
   +0.126 [+0.070, +0.181]<!-- num:pair_expert_view --> (Holm p = 0.0015<!-- num:pair_expert_view_holm -->); the step from tools to tools + specialist alone (+0.064<!-- num:pair_expert_full -->) is not significant
   after the correction (Holm p = 0.162<!-- num:pair_expert_full_holm -->), for Sol neither (+0.072<!-- num:pair_sol_expert_full -->, Holm p = 0.107<!-- num:pair_sol_expert_full_holm -->). This holds for Opus,
   not for LLM agents in general: GPT-6.2 Sol is best from the frames alone (0.238<!-- num:acc_sol_view -->), its measurement tools cost it
   −0.087 [−0.125, −0.053]<!-- num:pair_sol_full_view --> (Holm p = 0.0015<!-- num:pair_sol_full_view_holm -->), and the specialist only wins that back.
2. **A classifier trained only on synthetic renders transfers to real footage.** The specialist (mean of 3
   seeds) reaches 0.170 [0.133, 0.211]<!-- num:acc_specialist -->, against 0.087 [0.053, 0.121]<!-- num:acc_formula --> for the training-free formula baseline
   (paired +0.083 [+0.031, +0.135]<!-- num:pair_specialist_formula -->). It finds graded not-Log footage with 0.971<!-- num:notlog_recall_specialist --> recall. Its accuracy equals
   Opus with measurement tools (+0.004 [-0.056, +0.062]<!-- num:pair_specialist_full -->), but it runs on a CPU in seconds and makes no LLM call.
3. **The LLM does better than the tool it is given.** Opus with the specialist beats the exact checkpoint it
   was offered by +0.072 [+0.038, +0.108]<!-- num:pair_expert_seed0 -->. When the two disagree, the LLM is right on 47<!-- num:expert_disagree_llm_right --> calls, the specialist on
   9<!-- num:expert_disagree_specialist_right -->, and both are wrong on 106<!-- num:expert_disagree_both_wrong -->.
4. **Opus never says "I don't know".** When the true curve is removed from the options (the benchmark's
   `curve_absent` probe), no Opus arm answers `undetermined`, in 0 of 530<!-- num:absent_calls_opus_view --> calls per arm. Without the specialist,
   Opus falls back on a prior and answers S-Log3 for 45 %<!-- num:top_share_opus_view --> (frames only) and 51 %<!-- num:top_share_opus_full --> (tools) of Log clips. The
   specialist with a reject option calibrated on dev scores 0.117 [0.083, 0.159]<!-- num:msp80_raw_dual --> on the benchmark's dual metric
   (right on the normal question *and* abstains on its probe twin), where Opus scores 0 by construction. That
   gain is real but small ([docs/findings_selective.md](docs/findings_selective.md)).
5. **A second vendor's model: no detected difference with the specialist, a large one without it.** No
   difference between GPT-6.2 Sol and Opus is detected with tools or with tools + specialist (the CIs allow a gap
   either way), but Sol is far ahead from the frames alone (above). With tools only it rarely falls for S-Log3 (0.136<!-- num:slog3_share_sol_full --> of Log answers, gold share
   0.091<!-- num:test_gold_slog3_share -->) but answers `undetermined` on 0.449 [0.389, 0.509]<!-- num:undet_on_log_sol_full --> of Log clips whose true curve is offered, about as often as on
   the probe (0.434<!-- num:absent_sol_full -->), so its abstentions are not informative.
6. **More reasoning does not help; more evidence may.** High effort makes Opus think 2.87<!-- num:efft_ratio_think_expert -->× as much with the specialist
   and changes about a fifth to a third of its answers, but wins and losses cancel; the same holds on the colour-chart
   and re-encoded clips, and two more frames of the same scene add nothing measurable
   ([docs/findings_effort.md](docs/findings_effort.md)). On the benchmark's colour-chart clips the tools arm instead
   rises from 0.167<!-- num:gen_chart_view --> (frames only) to 0.700<!-- num:gen_chart_full --> ([docs/findings_generalisation.md](docs/findings_generalisation.md)). Our reading, not a
   controlled comparison (different clips, one frame instead of three): the missing piece is evidence in the frame.

The honest bottom line: the best system is right on fewer than a quarter of Log clips. The three specialist
seeds score between 0.158<!-- num:acc_seed0 --> and 0.185<!-- num:acc_seed2 -->, so the README and the docs compare only seed means. Per-curve recall,
the main confusions, selective prediction and conformal sets are in [docs/stats/test.md](docs/stats/test.md) and
[docs/stats/selective_test.md](docs/stats/selective_test.md); more figures:
[paired differences](docs/figures/paired_differences.png), [confusions](docs/figures/confusions.png),
[risk-coverage](docs/figures/risk_coverage.png).

## Quick start

```bash
git clone https://github.com/Poker0423/camlog.git && cd camlog
python3 -m venv .venv && . .venv/bin/activate && make setup     # camlog + extras + cameralogbench (pinned)
camlog predict camlog/demo/examples/pines_display_{1,2,3}.webp --formula-only   # no weights, no data needed
camlog fetch-weights --all      # the 3 trained checkpoints (Apache-2.0, 3 x 47 MB, sha256-checked) into ~/.cache/camlog
camlog predict camlog/demo/examples/piazza_slog3_{1,2,3}.webp    # specialist ranking + formula check
```

`make setup` pulls the default PyTorch wheels (with CUDA, about 6 GB); on a machine without an NVIDIA GPU use
`make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu`. Then:

```bash
make test                       # CPU test suite, no data needed (about 30 s)
camlog curves                   # the 15 curves with their black / 18 % grey / 90 % white code values
camlog predict my_clip.mov --formula-only   # a video works too: the frames at 25 / 50 / 75 % of its length
camlog demo                     # local web app on http://127.0.0.1:7860
docker build -t camlog . && docker run --rm camlog curves   # CPU image, no Python install
```

**The trained weights** (the three specialist seeds) are assets of the GitHub release
[v0.1.0](https://github.com/Poker0423/camlog/releases/tag/v0.1.0), under Apache-2.0. `camlog fetch-weights`
downloads seed 0, `--all` all three; with all three, `predict` and `demo` apply the abstain threshold calibrated
on dev. Without weights, `--formula-only` and `camlog demo` run the formula check alone (it rules curves out but
cannot rank the rest). Every option is in [docs/cli.md](docs/cli.md); file hashes and the training-data statement
in the [model card](docs/MODEL_CARD.md#download); Docker details in [docs/DOCKER.md](docs/DOCKER.md).

## Demo

![camlog demo: upload frames, get the specialist's ranking, the formula check, a waveform and candidate decodes](docs/demo/demo.gif)

<sub>The local web demo (`camlog demo`), recorded automatically by `scripts/record_demo.py`. The clip is a CC0
scene rendered with S-Log3, and the specialist gets it wrong (it answers C-Log2); the demo shows the true curve
so you can see the mistake. The full 2:23 video ([docs/demo/demo.mp4](docs/demo/demo.mp4)) adds two more clips and
then the test-slice results: the specialist, Opus and GPT-6.2 Sol, and a recorded agent transcript, with every
number filled in from `docs/stats/`. In a terminal: [docs/demo/terminal.gif](docs/demo/terminal.gif); shot list
and voice-over: [docs/demo/SCRIPT.md](docs/demo/SCRIPT.md).</sub>

## What is inside

| | Track 1: specialist | Track 2: tool-calling LLM agents |
|---|---|---|
| idea | learn the curves from the published formulas alone, with no real footage | let a frontier model measure the frames instead of eyeballing them |
| training / input | 973 CC0 Poly Haven HDRIs, rendered on the GPU through every vendor formula plus a camera model (exposure and white-balance error, sensor clipping, noise, blur) | the 3 benchmark frames, served one question at a time by a hermetic MCP server |
| model / agent | ResNet-18 image branch + histogram MLP, 3 seeds × 20 000 steps (about 30 min each on one RTX 5090) | Claude Opus 5.5 (Claude Code CLI) and GPT-6.2 Sol (Codex CLI); arms `view` (frames only), `full` (+ measurement tools), `expert` (+ the specialist as a tool) |
| output | `camlog predict`: a probability per curve, a formula check, and abstention below a dev-calibrated threshold | records in the official runner format, scored by the official scorer |
| code | [`camlog/synth/`](camlog/synth/), [`camlog/train.py`](camlog/train.py), [`camlog/model.py`](camlog/model.py), [`camlog/cli.py`](camlog/cli.py) | [`camlog/agent_cli.py`](camlog/agent_cli.py), [`camlog/mcp_server.py`](camlog/mcp_server.py), [`camlog/measure.py`](camlog/measure.py), [`camlog/toolloop.py`](camlog/toolloop.py) |

Both tracks share the measurement code and the evaluation: a seeded dev/test split of the real subset (84 dev
clips for every decision, 323 test clips run once), per-clip bootstrap CIs and paired tests
([`camlog/analysis.py`](camlog/analysis.py)), and selective prediction / conformal sets for the specialist
([`camlog/selective.py`](camlog/selective.py)). The formulas, taxonomy, prompts and scorer come from the
official `cameralogbench` package; camlog reimplements none of them. The design is in
[docs/architecture.md](docs/architecture.md).

## Reproduce

[docs/REPRODUCE.md](docs/REPRODUCE.md) has three levels, with measured times:

- `make reproduce-small`: CPU only, 14 s without a checkpoint and 32 s with one (4 cores). It rebuilds the split
  and checks the formula baseline (and a specialist checkpoint, if you have one) on real_dev against the
  expected numbers in `tests/expected/`.
- `make reproduce`: every number except the paid agent calls. It needs a GPU and takes about 1.5 h, mostly
  training. The recorded agent outputs are restored from `results/agent/` with your own copy of the dataset,
  and the analysis regenerates `docs/stats/` byte for byte.
- `make agent-test AGENT_OK=yes`: reruns the LLM agents. This uses subscription quota and is off by default.

`make help` lists every target. `make data-bench` downloads CameraLogBench (about 3.3 GB) at a pinned revision
and verifies it, which is all `reproduce-small` needs; `make data` adds the training HDRIs and crops.
[docs/repro_audit.md](docs/repro_audit.md) follows these steps from a fresh clone, with timings.

## Repository structure

```text
camlog/
  cli.py, __main__.py     `camlog` command: predict, curves, demo, plus the module CLIs below
  synth/                  Poly Haven HDRIs -> scene-linear crops -> GPU renderer through each vendor formula
  model.py, train.py      the specialist (ResNet-18 + histogram MLP), trained on synthetic renders only
  measure.py              measurement primitives in 10-bit code values (the agents' tools and the formula check)
  mcp_server.py           hermetic MCP server: one question's frames and nothing else
  agent_cli.py            Claude Code / Codex agent harness that writes official runner records
  toolloop.py             function-calling loop for any OpenAI-compatible endpoint
  usage_guard.py          pauses unattended runs before a subscription's usage cap
  split.py                seeded real_dev / real_test split
  analysis.py             clip-bootstrap CIs, paired tests, error analysis
  selective.py            reject option, risk-coverage, conformal prediction sets
  calibration.py          temperature scaling fitted on real_dev, ECE and reliability diagrams
  figures.py              report figures (PNG + SVG)
  results.py              ships agent outputs without benchmark labels (labelled parts encrypted)
  reproduce.py            `make reproduce-small` checks
  summary.py              markdown summary of the dev-slice runs
  demo/                   gradio web app and three CC0 example clips
tests/                    CPU-only pytest suite (no dataset, no GPU by default); expected numbers in tests/expected/
scripts/                  data download, figures, demo recording, release checks; legacy/ = the queues that produced the runs
results/agent/            recorded LLM-agent outputs (labels removed)
docs/                     report, architecture, CLI, Docker, CI, reproduction, findings, stats tables, figures, demo media, project page
Makefile, Dockerfile      one-command setup / reproduction, CPU image
.github/                  CI (ruff, build, pytest on 3.10 and 3.12, Docker smoke test), Pages and release workflows, templates
```

## Documentation

- [Technical report](docs/report.md) ([PDF](docs/report.pdf)): protocol, both methods, main results, analysis,
  limitations and verified references; every other result table with CIs is in the appendices.
- [Project page](docs/site/index.html) (interactive, self-contained HTML + vanilla JS, works offline; every chart
  drawn from `docs/site/data.json`, built by `scripts/build_site.py`, published by the Pages workflow) and [blog post](docs/blog.md) (a ~1200-word write-up for ML engineers).
- [Architecture](docs/architecture.md): system diagram, module map, design decisions, extension points, known
  limitations.
- [CLI](docs/cli.md) · [Docker](docs/DOCKER.md) · [CI/CD](docs/CI.md) · [Reproduction](docs/REPRODUCE.md) ·
  [Model card](docs/MODEL_CARD.md) · [Upstream drafts](docs/upstream/README.md) (OpenCV 5 EXR patch, `tools`
  tier PR; not submitted)
- Findings: [test slice](docs/findings_test.md) · [Opus vs Sol on dev](docs/findings_dev.md) ·
  [selective prediction](docs/findings_selective.md) · [specialist ablations](docs/findings_ablations.md) ·
  [robustness to delivery degradations](docs/findings_robustness.md) ·
  [specialist v2 on dev](docs/findings_v2_dev.md) ([preregistration](docs/preregistration_v2.md),
  [part 2: no config selected, test slice not used](docs/findings_v2.md)) ·
  [error analysis of the agents](docs/error_analysis.md) · [other real subsets](docs/findings_generalisation.md) ·
  [reasoning effort and frame input on test](docs/findings_effort.md) ·
  [5-seed ensemble, preregistered: no demonstrated gain](docs/findings_ensemble.md)
- [Demo script and media](docs/demo/SCRIPT.md) · [Open items](docs/TODO.md) · [Review notes](docs/review_notes.md)
  and [round 2](docs/review_round2.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
  [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Release checklist](docs/RELEASE_CHECKLIST.md)

## Limitations

- The absolute accuracy is low: no system exceeds 0.24 on Log clips (best point estimates: Sol frames only
  0.238<!-- num:acc_sol_view -->, Opus + tools + specialist 0.230<!-- num:acc_opus_expert -->).
- The Claude results ran through the Claude Code CLI (frames passed by an MCP tool), not the paper's raw API
  path, and GPT-6.2 Sol through the Codex CLI. Each arm ran once. Sol ran one option order on test (Opus two), so
  the two are paired on that order. Sol's three arms ran over ten days between quota pauses, Opus's in one pass.
- The follow-up subsets are small: `reencode` has six source scenes, `real_chart` 30 clips, and the specialist was
  evaluated on both during development.
- The dev slice is small (84<!-- num:sel_n_dev --> clips), so dev-calibrated thresholds are noisy. The max-softmax threshold answers
  0.721<!-- num:msp80_test_coverage --> of test questions against an 80 % target.
- The specialist never sees real footage in training. Its per-curve recall ranges from 0.01<!-- num:recall_specialist_slog3 --> (S-Log3) to 0.47<!-- num:recall_specialist_clog3 -->
  (C-Log3).
- More in [docs/architecture.md](docs/architecture.md#known-limitations) and
  [docs/findings_test.md](docs/findings_test.md).

## Citation

If you use camlog, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this
repository" button). Please also cite the benchmark:

```bibtex
@misc{cameralogbench2026,
  title  = {MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?},
  author = {Ma, Ming and Hu, Wenhao and Wang, Qichao and Wang, Yuhao and Zhao, Junpeng and Wang, Qiyi and Zhang, Fangrui and Lai, Zhiqian and Guan, Shanxin and Pei, Haoyi and Chen, Hongan and Gong, Rui},
  year   = {2026},
  eprint = {2611.32172},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Licence

- **Code**: Apache License 2.0 ([LICENSE](LICENSE)).
- **CameraLogBench data**: CC BY-NC 4.0, from its authors. It is **not redistributed** here. `make data`
  downloads it from the Hugging Face Hub at a pinned revision, and the recorded agent outputs in `results/agent/`
  have the label fields removed and the label-revealing parts encrypted ([results/README.md](results/README.md)).
  The one exception is the error gallery ([docs/error_analysis.md](docs/error_analysis.md)), which quotes the clip
  id and gold label of 12<!-- num:eg_gallery_n --> test clips, with attribution and under CC BY-NC 4.0; the
  project page shows 4<!-- num:site_traces_n --> of them.
- **Training HDRIs**: CC0 1.0, from [Poly Haven](https://polyhaven.com), fetched by script. The demo's example
  clips (and the frames in the overview figure) are camlog renders of three of them
  ([licence note](camlog/demo/examples/LICENSE.md)).
- **Trained weights**: Apache-2.0, attached to the GitHub release v0.1.0. They start from random initialisation
  and were trained only on renders of the CC0 Poly Haven panoramas; CameraLogBench was used for evaluation and
  dev-slice choices only ([model card](docs/MODEL_CARD.md#training-data)).

## Acknowledgements

- The CameraLogBench / MediaStormBench authors, for the benchmark, its data, and the official evaluation code
  ([MediaStorm-Tech/MediaStormBench](https://github.com/MediaStorm-Tech/MediaStormBench)), which camlog builds on.
  This README follows the layout of theirs.
- [Poly Haven](https://polyhaven.com), for the CC0 HDRIs that the specialist is trained on.
- The camera vendors, for publishing their Log formulas and white papers.
- Open-source tools: PyTorch, torchvision, NumPy, OpenCV, Gradio, Matplotlib, the MCP Python SDK, pytest, ruff.

[badge-python]: https://img.shields.io/badge/python-3.10%20%7C%203.12-blue
[badge-license]: https://img.shields.io/badge/license-Apache--2.0-blue
[badge-ruff]: https://img.shields.io/badge/lint-ruff-261230
