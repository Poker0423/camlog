---
# Hugging Face model-card metadata. The weights are assets of the GitHub release v0.1.0 (see "Download").
license: apache-2.0
library_name: pytorch
pipeline_tag: image-classification
tags:
  - camera
  - log-curve
  - color-science
  - video
  - synthetic-data
  - cameralogbench
metrics:
  - accuracy
---

# Model card: camlog specialist (`camera_both`, 3 seeds)

A small image classifier that names the Log encoding (Sony S-Log3, ARRI LogC3, Canon C-Log2, ...) a camera wrote,
from a few frames of a clip. It was trained **only on synthetic renders** of the camera vendors' published Log
formulas applied to CC0 HDR panoramas. It never saw real camera footage, and it never saw CameraLogBench data
during training. It is the specialist of [camlog](../README.md) (track 1). Track 2 offers the seed-0 checkpoint to
an LLM agent as a tool.

| | |
|---|---|
| version | camlog 0.1.0; checkpoints `camera_both` (seed 0), `camera_both_s1` (seed 1), `camera_both_s2` (seed 2); `camera_both_s3` / `_s4` (seeds 3, 4) were trained later with the same config for the seed spread only |
| architecture | two branches: ResNet-18 (torchvision, random initialisation, no ImageNet weights) over the frame, and an MLP over the per-channel 256-bin code-value histograms; concatenated, dropout 0.1, linear head ([`camlog/model.py`](../camlog/model.py)) |
| input | one 8-bit RGB frame, area-averaged to 384 × 216 |
| output | 15 logits: the 14 Log curves of the benchmark's option set that have a published formula, plus `not_log` ([`camlog/synth/render.py`](../camlog/synth/render.py), `CLASSES`) |
| clip decision | mean log-probability over the frames, softmax; a seed ensemble averages the seeds' clip probabilities ([`camlog/cli.py`](../camlog/cli.py)) |
| abstention | `undetermined` when the ensemble's top probability is below a threshold calibrated on real_dev ([selective prediction](findings_selective.md)) |
| weights | `camera_both.pt`, `camera_both_s1.pt`, `camera_both_s2.pt`, assets of the GitHub release v0.1.0 ([Download](#download)) |
| licence | code and weights: Apache-2.0 ([LICENSE](../LICENSE)) |

## Intended use

- **Primary use**: a first guess at the Log curve of footage whose metadata is lost, as a ranked list next to the
  formula check of `camlog predict` / `camlog demo` ([docs/cli.md](cli.md)), for colourists, VFX artists and
  pipeline tools. A human confirms the answer, for example with a chart or the camera's settings.
- **Research use**: a synthetic-only baseline for CameraLogBench, and a tool for LLM agents (`expert` arm of
  [`camlog/mcp_server.py`](../camlog/mcp_server.py)).
- **Out of scope**: any automatic decision without review. It is right on fewer than a fifth of real Log clips
  (below), so do not apply a decode or LUT automatically from its top answer. It does not know DJI D-Log M (no
  published formula), it cannot recognise curves outside its 15 classes, and it was not built for single
  frames that are graded, heavily compressed, or not from a camera.

## Training data

- **Sources**: 973 HDR panoramas from [Poly Haven](https://polyhaven.com), all CC0 1.0, fetched by
  `camlog.synth.sources`. Every 10th asset (by hash of its id) is held out as synthetic validation. Crops are
  normalised to a log-average luminance of 0.18 and stored as scene-linear float16.
- **Rendering** ([`camlog/synth/render.py`](../camlog/synth/render.py)): at every training step, each crop is
  encoded on the GPU with a uniformly drawn class: the vendor's published formula (from the official
  `cameralogbench.curves`) in that curve's native gamut, or a display rendering for `not_log`. The `camera`
  arm used here adds random exposure (about ±3 stops), white-balance error, sensor clipping, noise and blur, then
  quantises to 8 bits as in the benchmark frames. No rendered image is stored or seen twice.
- **What it never saw**: real footage, CameraLogBench frames or labels (the benchmark is used for evaluation
  only), ImageNet or any other pre-training data.

**Training-data statement.** The network starts from random initialisation (no ImageNet or other pre-trained
weights). It was trained only on renders of CC0 1.0 Poly Haven panoramas, encoded through the vendors' published
Log formulas as implemented in the official CameraLogBench code (`cameralogbench.curves`, Apache-2.0).
CameraLogBench's data (CC BY-NC 4.0) was used only to evaluate the model and to make choices on the dev slice
(arm, network, abstain threshold); no benchmark frame or label was ever used for training. This is why the
weights can carry the same Apache-2.0 licence as the code.

## Training procedure

`python -m camlog.train --crops <crops> --arm camera --branches both --steps 20000 --seed {0,1,2}` (seeds 3 and 4 for the spread)
([`camlog/train.py`](../camlog/train.py); the recorded runs: [`scripts/legacy/`](../scripts/legacy/README.md)):
AdamW (learning rate 1e-3, weight decay 1e-4), batch 192, 500 warm-up steps then cosine decay, cross-entropy
with label smoothing 0.05, bfloat16 autocast on one CUDA GPU. The `camera` arm and the two-branch network were
chosen over the `formula` / `exposure` arms and the single-branch variants on real_dev, never on the test slice
([docs/architecture.md](architecture.md#devtest-protocol)). A second training-data round (codec, optics and
graded-negative augmentation) was tried under a preregistered dev rule and did not beat this configuration, so
these weights are unchanged ([findings_v2_dev.md](findings_v2_dev.md)).

## Evaluation

All numbers below are written by [`scripts/model_card.py`](../scripts/model_card.py) from the recorded files
named under each table. `tests/test_release.py` fails if they drift (the per-seed block only where `runs/` is
available; `make check-docs RUNS=...`). The real test slice was evaluated once with the frozen checkpoints.

### CameraLogBench real test slice (held out)

<!-- BEGIN model_card.py:test -->
Real test slice: 265 Log clips and 58 graded not-Log clips, one score per clip (seed rows: mean over the 3 seeds), 95 % clip-bootstrap CIs (10000 resamples). Source: `docs/stats/test.json`.

| system | Log acc | top-2 | right brand | not-Log recall | Log called not-Log |
|---|---|---|---|---|---|
| Specialist, seed 0 (`camera_both`) | 0.158 [0.117, 0.204] | 0.253 [0.200, 0.309] | 0.219 [0.170, 0.272] | 0.948 [0.879, 1.000] | 0.102 [0.068, 0.140] |
| Specialist, seed 1 (`camera_both_s1`) | 0.166 [0.125, 0.211] | 0.275 [0.223, 0.332] | 0.215 [0.166, 0.264] | 0.983 [0.948, 1.000] | 0.158 [0.113, 0.204] |
| Specialist, seed 2 (`camera_both_s2`) | 0.185 [0.140, 0.234] | 0.283 [0.230, 0.340] | 0.242 [0.192, 0.294] | 0.983 [0.948, 1.000] | 0.087 [0.053, 0.121] |
| **Specialist, mean of the 3 seeds** | 0.170 [0.133, 0.211] | 0.270 [0.225, 0.318] | 0.225 [0.184, 0.269] | 0.971 [0.925, 1.000] | 0.116 [0.084, 0.148] |
| Reference: formula baseline (no learning) | 0.087 [0.053, 0.121] | 0.245 [0.192, 0.298] | 0.177 [0.132, 0.226] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Reference: Claude Opus 5.5 + measurement tools | 0.166 [0.128, 0.206] | 0.328 [0.277, 0.381] | 0.264 [0.217, 0.315] | 0.534 [0.414, 0.647] | 0.004 [0.000, 0.009] |
| Reference: Claude Opus 5.5 + tools + this specialist as a tool | 0.230 [0.185, 0.279] | 0.400 [0.345, 0.455] | 0.338 [0.283, 0.392] | 0.922 [0.845, 0.983] | 0.009 [0.002, 0.021] |
| Reference: GPT-6.2 Sol + tools + this specialist as a tool (1 option order) | 0.223 [0.174, 0.275] | 0.358 [0.302, 0.419] | 0.279 [0.226, 0.336] | 0.983 [0.948, 1.000] | 0.042 [0.019, 0.068] |

Paired differences in Log accuracy on the same clips (p (Holm): adjusted over all 15 paired tests of `docs/stats/test.md`):

| a - b | difference | p | p (Holm) | clips a better / b better |
|---|---|---|---|---|
| specialist:seeds - formula:formula | +0.083 [+0.031, +0.135] | 0.0016 | 0.0160 | 60 / 21 |
| specialist:seeds - opus:full | +0.004 [-0.056, +0.062] | 0.9054 | 1.0000 | 63 / 56 |
| opus:expert - specialist:seeds | +0.060 [+0.025, +0.097] | 0.0004 | 0.0044 | 44 / 29 |

Reject option (max softmax of the seed ensemble, threshold set on real_dev for 80 % coverage, `raw` rule; source: `docs/stats/selective_test.json`):

| answered (all test clips) | accuracy when answering (Log) | dual metric (right, and abstains on the probe twin) |
|---|---|---|
| 0.721 [0.625, 0.814] | 0.182 [0.131, 0.246] | 0.117 [0.083, 0.159] |
<!-- END model_card.py:test -->

Chance is 1/16 on Log clips (the specialist's 15 classes plus the D-Log M option it cannot give). The seed mean is
the number to quote; the seeds differ by more than some of the effects above. Over all five seeds (the two later ones
added, nothing re-tuned), real test Log accuracy averages 0.170<!-- num:spread_test_acc_mean --> with sd 0.021<!-- num:spread_test_acc_sd -->, from 0.143<!-- num:spread_test_acc_min --> (seed 3) to 0.196<!-- num:spread_test_acc_max --> (seed 4)
([docs/tables/seed_spread.md](tables/seed_spread.md)); the tables above keep the frozen 3-seed protocol.

The raw softmax is over-confident: on real_dev the mean top-1 confidence is far above the accuracy. A temperature fitted
on real_dev (T ≈ 2.8<!-- num:cal_T_mean -->) lowers the expected calibration error from 0.34<!-- num:cal_dev_ece_before --> to 0.11<!-- num:cal_dev_ece_loo --> (leave-one-clip-out on dev); it is
not shipped with the checkpoints yet ([docs/findings_ablations.md](findings_ablations.md)).

### Other evaluation sets (per seed)

<!-- BEGIN model_card.py:other -->
Log accuracy per seed with Wilson 95 % CIs (items treated as independent). Source: `runs/model/<run>/metrics.json`.

| set | Log items | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|
| real_dev | 65 | 0.200 [0.121, 0.313] | 0.185 [0.109, 0.296] | 0.200 [0.121, 0.313] | 0.185 [0.109, 0.296] | 0.200 [0.121, 0.313] |
| synth_scene | 550 | 0.255 [0.220, 0.293] | 0.238 [0.204, 0.276] | 0.256 [0.222, 0.294] | 0.245 [0.211, 0.283] | 0.276 [0.241, 0.315] |
| real_chart | 30 | 0.600 [0.423, 0.754] | 0.533 [0.361, 0.698] | 0.567 [0.392, 0.726] | 0.567 [0.392, 0.726] | 0.133 [0.053, 0.297] |
| reencode | 66 | 0.227 [0.143, 0.342] | 0.288 [0.193, 0.406] | 0.197 [0.119, 0.308] | 0.242 [0.155, 0.358] | 0.273 [0.180, 0.390] |

- `real_dev`: the dev slice of the real footage; it chose the arm and the network, so it is optimistic.
- `synth_scene`: the benchmark's synthetic natural scenes, scene-linear HDR images encoded with every curve.
- `real_chart`: photographed colour charts. 15 of its 30 Log items are `arri_logc4` (right per seed: 15/15, 14/15, 15/15, 15/15, 2/15); on the other curves the seeds are right on 3/15, 2/15, 2/15, 2/15, 2/15.
- `reencode`: real frames decoded and re-encoded with every curve.

not-Log recall per seed on the sets that have not-Log items:

| set | not-Log items | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|
| real_dev | 19 | 0.947 [0.754, 0.991] | 0.947 [0.754, 0.991] | 0.947 [0.754, 0.991] | 0.947 [0.754, 0.991] | 1.000 [0.832, 1.000] |
| synth_scene | 50 | 0.960 [0.865, 0.989] | 1.000 [0.929, 1.000] | 0.940 [0.838, 0.979] | 0.980 [0.895, 0.996] | 1.000 [0.929, 1.000] |
| reencode | 12 | 0.917 [0.646, 0.985] | 0.917 [0.646, 0.985] | 1.000 [0.758, 1.000] | 0.917 [0.646, 0.985] | 1.000 [0.758, 1.000] |

Synthetic validation (held-out panoramas, `camera` arm, fixed render seed): 0.445 / 0.497 / 0.435 / 0.468 / 0.438 for seeds 0 / 1 / 2 / 3 / 4. `metrics.json` does not record the number of renders, so no CI; the spread over seeds is the uncertainty to read.

Mean, sd and min-max over the 5 seeds on every set, `real_test` included: [docs/tables/seed_spread.md](tables/seed_spread.md) (`scripts/seed_spread.py`).
<!-- END model_card.py:other -->

## Limitations and biases

- **Low absolute accuracy.** The best single number, the 3-seed mean on real test Log clips, is below 0.2. The
  synthetic validation accuracy is much higher than the real one: the renderer's camera model does not cover
  everything real cameras and grading do.
- **Uneven across curves.** Per-curve recall on the test slice ranges from 0.01<!-- num:recall_specialist_slog3 --> (S-Log3) to 0.47<!-- num:recall_specialist_clog3 --> (C-Log3) for
  the seed mean ([docs/stats/test.md](stats/test.md#recall-per-gold-curve)); it confuses F-Log2 C with N-Log and
  D-Log with BMD Film Gen5. Several curves have fewer than 20 test clips, so per-curve numbers are descriptive.
- **Biased towards a few answers.** Its most frequent answers are RED Log3G10, N-Log and `not_log`
  ([prediction bias table](stats/test.md#prediction-bias-and-stability-on-log-clips)).
- **Calls some Log clips not-Log.** It detects graded not-Log footage well, at the cost of calling a share of
  Log clips `not_log` (see the table above).
- **Weak confidence signal.** Its max softmax ranks right answers only a little above wrong ones, and the reject
  threshold calibrated on the 84<!-- num:sel_n_dev --> dev clips answers fewer test clips than its 80 % target
  ([docs/findings_selective.md](findings_selective.md)).
- **Precision matters.** The recorded numbers use bfloat16 autocast; `camlog predict` runs in float32 on the CPU,
  which changes a few answers ([docs/REPRODUCE.md](REPRODUCE.md#numerical-precision-matters-for-the-specialist)).
- **Closed set.** 15 classes only: DJI D-Log M and any curve released after the benchmark are out of scope.

## Download

The three checkpoints (about 47 MB each) are attached to the GitHub release
[v0.1.0](https://github.com/Poker0423/camlog/releases/tag/v0.1.0) under Apache-2.0. The easiest way is the CLI,
which puts them where `camlog predict` and `camlog demo` look and checks each file's sha256:

```bash
camlog fetch-weights          # seed 0 only, into ~/.cache/camlog (or $XDG_CACHE_HOME/camlog)
camlog fetch-weights --all    # all three seeds: needed for the calibrated abstain threshold
```

By hand: download from `https://github.com/Poker0423/camlog/releases/download/v0.1.0/<file>` and compare with
the release's `SHA256SUMS` (`sha256sum -c SHA256SUMS`):

| file | seed | sha256 |
|---|---|---|
| `camera_both.pt` | 0 | `69098e5e67e174f13d218bf8c1d32bef1638e2ce08438f432f39e518b88cfe37` |
| `camera_both_s1.pt` | 1 | `089c9ba38ee0eccf92b2f8ad7547c0f236018e37fd40ea1c48376aaa71706097` |
| `camera_both_s2.pt` | 2 | `8fcd85bd1fd4c24bc6535109d25512c041cc715daf840ef1f3511af2b07fb85c` |

These are the files the recorded evaluations used: the same hashes key
[`tests/expected/specialist_dev.json`](../tests/expected/specialist_dev.json) and are pinned in
[`camlog/cli.py`](../camlog/cli.py) (`WEIGHTS_SHA256`). Seeds 3 and 4 are not published; they only measure the
seed spread.

## How to use

```bash
pip install -e ".[model]"   # plus the official cameralogbench package, see docs/REPRODUCE.md
camlog fetch-weights --all
camlog predict p25.png p50.png p75.png   # the 3-seed ensemble from the cache, with the calibrated abstain threshold
```

The `auto` abstain threshold applies only when exactly these three checkpoints are loaded (compared by sha256,
see [docs/cli.md](cli.md#abstaining)); with seed 0 alone, `predict` never abstains unless you pass
`--abstain-threshold T`.

```python
from camlog.model import load_checkpoint
net, classes = load_checkpoint("camera_both.pt")   # torch.load(weights_only=True): no code runs on load
```

## Citation and licences

Cite camlog with [CITATION.cff](../CITATION.cff) and the benchmark as in the [README](../README.md#citation). The
training HDRIs are CC0 1.0 (Poly Haven). CameraLogBench is CC BY-NC 4.0 and was used for evaluation and dev-slice
choices only; it is not redistributed. The weights are released under Apache-2.0, like the code.
