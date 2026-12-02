# camlog

**Which Log curve did this camera record? camlog answers from three frames, using two approaches: a classifier
trained only on synthetic renders of the vendors' published formulas, and LLM agents that call measurement
tools. Both are evaluated with confidence intervals on CameraLogBench's real footage.**

[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230)](pyproject.toml)
<!-- CI / coverage / image badges: replace OWNER with the GitHub owner and uncomment once the repo is public
     (workflow badges of a private repo render only for people with access; see docs/TODO.md).
[![CI](https://github.com/OWNER/camlog/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OWNER/camlog/actions/workflows/ci.yml)
[![Release](https://github.com/OWNER/camlog/actions/workflows/release.yml/badge.svg)](https://github.com/OWNER/camlog/actions/workflows/release.yml)
[![codecov](https://codecov.io/gh/OWNER/camlog/branch/main/graph/badge.svg)](https://codecov.io/gh/OWNER/camlog)
[![Docker image](https://img.shields.io/badge/ghcr.io-OWNER%2Fcamlog-blue?logo=docker)](https://github.com/OWNER/camlog/pkgs/container/camlog)
-->

Colourists and VFX artists have to know how footage was encoded (Sony S-Log3, ARRI LogC3, Canon C-Log2, ...)
before they can grade or composite it. When the metadata is lost, someone has to guess.
[CameraLogBench](https://arxiv.org/abs/2611.32172) turns that guess into a benchmark: three frames of a clip,
17 options (15 Log curves, `not_log`, `undetermined`).

![camlog demo: upload frames, get the specialist's ranking, the formula check, a waveform and candidate decodes](docs/demo/demo.gif)

<sub>The local web demo (`camlog demo`), recorded automatically by `scripts/record_demo.py`. The clip is a CC0
scene rendered with S-Log3, and the specialist gets it wrong (it answers C-Log2). The demo shows the true curve
so you can see the mistake. Full 82 s video: [docs/demo/demo.mp4](docs/demo/demo.mp4).</sub>

## Headline result

![Accuracy on the 265 Log clips of the held-out real test slice, with 95 % bootstrap CIs](docs/figures/accuracy_ci.png)

Held-out real test slice: 265<!-- num:test_n_log --> Log clips and 58<!-- num:test_n_notlog --> graded not-Log clips. It was never used for tuning. Brackets are
95 % clip-bootstrap CIs (10 000<!-- num:test_bootstrap --> resamples) and differences are paired on the same clips; p-values are
Holm-adjusted over all 9<!-- num:test_n_pairs --> paired tests. Source: [docs/stats/test.md](docs/stats/test.md).

1. **Measurement tools help an LLM, and the specialist offered as a tool gives the largest gain.** Claude Opus 5.5's Log
   accuracy goes from 0.104<!-- num:acc_opus_view --> with frames only, to 0.166<!-- num:acc_opus_full --> with measurement tools, to 0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> when the
   specialist is one of the tools. The paired gain from frames only to tools + specialist is
   +0.126 [+0.070, +0.181]<!-- num:pair_expert_view --> (Holm p = 0.0009<!-- num:pair_expert_view_holm -->); the step from tools to tools + specialist alone (+0.064<!-- num:pair_expert_full -->) is not significant
   after the correction (Holm p = 0.081<!-- num:pair_expert_full_holm -->).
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

The honest bottom line: the task is hard, and the best system is right on fewer than a quarter of Log clips
(chance is 1/16). The three specialist seeds score between 0.158<!-- num:acc_seed0 --> and 0.185<!-- num:acc_seed2 -->, so the README and the docs compare
only seed means.

## Quick start

camlog is not on PyPI yet. Install from a clone. The official benchmark package `cameralogbench` comes from its
GitHub repository at the commit all numbers were computed with:

```bash
git clone https://github.com/OWNER/camlog.git && cd camlog
python3 -m venv .venv && . .venv/bin/activate
make setup                      # camlog with all extras + cameralogbench at the pinned commit
make test                       # CPU test suite, no data needed (about 30 s)
camlog curves                   # the 15 curves with their black / 18 % grey / 90 % white code values
camlog predict camlog/demo/examples/pines_display_{1,2,3}.webp --formula-only   # no weights needed: rules curves out
camlog predict camlog/demo/examples/piazza_slog3_{1,2,3}.webp --ckpt camera_both.pt   # specialist ranking (needs weights)
camlog predict my_clip.mov --formula-only   # a video works too: the frames at 25 / 50 / 75 % of its length
camlog demo                     # local web app on http://127.0.0.1:7860
```

`make setup` pulls the default PyTorch wheels from PyPI (with CUDA, about 6 GB of venv). On a machine without
an NVIDIA GPU, `make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu` installs the CPU build instead, as
CI does. For a lighter install, use `pip install -e '.[model]'` plus the `cameralogbench` line from the
`Makefile`'s `setup` target. **The trained weights are not published yet** (licence to be decided). Until then,
`predict --formula-only` and `camlog demo` run the formula check alone (it rules curves out but cannot rank the
rest), and the specialist ranking needs a checkpoint you trained yourself (`make train`, GPU).
[docs/cli.md](docs/cli.md) has every option and an annotated example run.

Docker (CPU only, no Python install; [docs/DOCKER.md](docs/DOCKER.md)):

```bash
docker build -t camlog .
docker run --rm camlog curves
docker run --rm -v "$PWD:/data:ro" -v /path/to/checkpoints:/models:ro \
    -e CAMLOG_CKPT=/models/camera_both.pt camlog predict *.png
```

![camlog predict in a terminal](docs/demo/terminal.gif)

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
official `cameralogbench` package; camlog reimplements none of them.

## Results

Log-clip accuracy on the real test slice, 95 % clip-bootstrap CIs. The table is copied from
[docs/stats/test.md](docs/stats/test.md), which `python -m camlog.analysis` writes, and
`tests/test_readme.py` checks that the two agree.

| system | Log acc | top-2 | right brand | not-Log recall | Log called not-Log |
|---|---|---|---|---|---|
| Formula baseline (`formula:formula`) | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.177 [0.132, 0.226] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Specialist, 3-seed mean (`specialist:seeds`) | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.225 [0.184, 0.269] | 0.971 [0.925, 1.000] | 0.116 [0.084, 0.148] |
| Opus, frames only (`opus:view`) | 0.104 [0.072, 0.138] | 0.268 [0.219, 0.319] | 0.187 [0.142, 0.232] | 0.698 [0.586, 0.810] | 0.004 [0.000, 0.011] |
| Opus + measurement tools (`opus:full`) | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.264 [0.217, 0.315] | 0.534 [0.414, 0.647] | 0.004 [0.000, 0.009] |
| Opus + tools + specialist (`opus:expert`) | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.338 [0.283, 0.392] | 0.922 [0.845, 0.983] | 0.009 [0.002, 0.021] |

Opus ran at medium effort, once per arm, with 2 option orders per question (3528 recorded calls; the outputs
without labels are in [results/agent/](results/README.md)). The per-seed specialist rows, all paired tests,
per-curve recall, the main confusions and the abstention probe are in [docs/stats/test.md](docs/stats/test.md).
Selective prediction and conformal sets are in [docs/stats/selective_test.md](docs/stats/selective_test.md).
More figures: [paired differences](docs/figures/paired_differences.png),
[confusions](docs/figures/confusions.png), [risk-coverage](docs/figures/risk_coverage.png).

Write-ups: [docs/findings_test.md](docs/findings_test.md) (main findings and caveats),
[docs/findings_dev.md](docs/findings_dev.md) (Claude Opus 5.5 vs GPT-6.2 Sol on the dev slice, with latency and
tool-call statistics), [docs/findings_selective.md](docs/findings_selective.md) (can the specialist know when it does not know?),
[docs/findings_ablations.md](docs/findings_ablations.md) (specialist: 5-seed spread, data scaling, temperature
scaling fitted on dev), [docs/findings_robustness.md](docs/findings_robustness.md) (specialist under JPEG / H.264,
downscaling, noise, exposure and contrast changes; dev and synthetic sets), and [docs/error_analysis.md](docs/error_analysis.md) (how the agents fail: failure-mode
counts, a 12-case gallery from the traces, ideas for fixes).

## Reproduce

[docs/REPRODUCE.md](docs/REPRODUCE.md) has three levels, with measured times:

- `make reproduce-small`: CPU only, 14 s without a checkpoint and 32 s with one (4 cores). It rebuilds the split and checks the formula baseline (and a
  specialist checkpoint, if you have one) on real_dev against the expected numbers in `tests/expected/`.
- `make reproduce`: every number except the paid agent calls. It needs a GPU and takes about 1.5 h, mostly
  training. The recorded agent outputs are restored from `results/agent/` with your own copy of the dataset,
  and the analysis regenerates `docs/stats/` byte for byte.
- `make agent-test AGENT_OK=yes`: reruns the LLM agents. This uses subscription quota and is off by default.

`make help` lists every target. `make data-bench` downloads CameraLogBench (about 3.3 GB) at a pinned revision
and verifies it, which is all `reproduce-small` needs; `make data` adds the training HDRIs and crops.
[docs/repro_audit.md](docs/repro_audit.md) follows these steps from a fresh clone, with timings.

## Project structure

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
scripts/                  data download, demo recording, release checks; legacy/ = the queues that produced the runs
results/agent/            recorded LLM-agent outputs (labels removed)
docs/                     architecture, CLI, Docker, CI, reproduction, findings, stats tables, figures, demo media
Makefile, Dockerfile      one-command setup / reproduction, CPU image
.github/                  CI (ruff, build, pytest on 3.10 and 3.12, Docker smoke test), release workflow, templates
```

## Documentation

- [Technical report](docs/report.md) ([PDF](docs/report.pdf)): the full write-up (protocol, both methods, main
  results, analysis, limitations, verified references; every other result table with CIs in the appendices)
- [Project page](docs/site/index.html) (static HTML, works offline; built by `scripts/build_site.py`) and
  [blog post](docs/blog.md): the project in one page, and a ~1200-word write-up for ML engineers (what worked,
  what did not, lessons on evaluating tool-using agents)
- [Architecture](docs/architecture.md): system diagram, module map, design decisions, extension points, known
  limitations
- [CLI](docs/cli.md) · [Docker](docs/DOCKER.md) · [CI/CD](docs/CI.md) · [Reproduction](docs/REPRODUCE.md)
- [Model card](docs/MODEL_CARD.md) of the specialist · [Upstream drafts](docs/upstream/README.md) (OpenCV 5 EXR
  patch, `tools` tier PR; not submitted)
- Findings: [test slice](docs/findings_test.md) · [Opus vs Sol on dev](docs/findings_dev.md) ·
  [selective prediction](docs/findings_selective.md) ·
  [specialist ablations](docs/findings_ablations.md) · [robustness to delivery degradations](docs/findings_robustness.md) ·
  [specialist v2 data changes on dev](docs/findings_v2_dev.md) ([preregistration](docs/preregistration_v2.md),
  [part 2: no config selected, test slice not used](docs/findings_v2.md))
- [Demo script and media](docs/demo/SCRIPT.md) · [Open items](docs/TODO.md) · [Review notes](docs/review_notes.md)
  (strengths and ranked weaknesses) and [round 2](docs/review_round2.md) (referee, code and new-user passes) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Limitations

- The absolute accuracy is low: 0.230<!-- num:acc_opus_expert --> for the best system on Log clips.
- The Claude results ran through the Claude Code CLI (frames passed by an MCP tool), not the paper's raw API
  path. Each arm ran once. GPT-6.2 Sol is compared with Opus on the 84-clip dev slice only, with one option
  order ([docs/findings_dev.md](docs/findings_dev.md)); its test-slice run is reported separately.
- The dev slice is small (84<!-- num:sel_n_dev --> clips), so dev-calibrated thresholds are noisy. The max-softmax threshold answers
  0.721<!-- num:msp80_test_coverage --> of test questions against an 80 % target.
- The specialist never sees real footage in training. Its per-curve recall ranges from 0.01<!-- num:recall_specialist_slog3 --> (S-Log3) to 0.47<!-- num:recall_specialist_clog3 -->
  (C-Log3).
- More in [docs/architecture.md](docs/architecture.md#known-limitations) and
  [docs/findings_test.md](docs/findings_test.md).

## Licence

- **Code**: Apache License 2.0 ([LICENSE](LICENSE)).
- **CameraLogBench data**: CC BY-NC 4.0, from its authors. It is **not redistributed** here. `make data`
  downloads it from the Hugging Face Hub at a pinned revision, and the recorded agent outputs in `results/agent/`
  have the label fields removed and the label-revealing parts encrypted ([results/README.md](results/README.md)).
- **Training HDRIs**: CC0 1.0, from [Poly Haven](https://polyhaven.com), fetched by script. The demo's example
  clips are camlog renders of three of them ([licence note](camlog/demo/examples/LICENSE.md)).
- **Trained weights**: not published yet; their licence is still to be decided.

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

## Acknowledgements

- The CameraLogBench / MediaStormBench authors, for the benchmark, its data, and the official evaluation code
  ([MediaStorm-Tech/MediaStormBench](https://github.com/MediaStorm-Tech/MediaStormBench)), which camlog builds on.
- [Poly Haven](https://polyhaven.com), for the CC0 HDRIs that the specialist is trained on.
- The camera vendors, for publishing their Log formulas and white papers.
- Open-source tools: PyTorch, torchvision, NumPy, OpenCV, Gradio, Matplotlib, the MCP Python SDK, pytest, ruff.
