# Reproducing the results

There are three levels:

| level | command | needs | time (measured) |
|---|---|---|---|
| verify a small slice | `make reproduce-small CKPT=...` | CPU, the dataset (`make data-bench`); for the specialist part a published checkpoint (`camlog fetch-weights`, see below) | 32 s on 4 cores, 64 s on 1 core |
| reproduce every number except the paid agent runs | `make reproduce` | an NVIDIA GPU, about 15 GB of disk for the data, RAM for the 5.3 GB crop array | about 1.5 h of training on an RTX 5090 plus a few minutes for the other steps, plus downloads (step table below) |
| rerun the LLM agents | `make agent-dev` / `make agent-test` with `AGENT_OK=yes` | Claude Code / Codex subscriptions (uses quota) | hours, quota-bound |

`make help` lists every target. Every target takes the variables `DATA_ROOT` (default `data/CameraLogBench`),
`RUNS` (`runs`), `SPLITS` (`splits`), `TRAIN_ROOT` (`data_train`), `DEVICE` (`cuda`), `WORKERS` (`8`) and
`PYTHON` (`python`). Outputs go to `RUNS`. Figures and tables go to `RUNS/figures` and `RUNS/stats`, so the
committed `docs/` are not overwritten. Pass `FIGURES=docs/figures STATS=docs/stats` to update them.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
make setup                    # camlog[model,data,plots,results,demo,dev] + cameralogbench at the pinned commit
make test                     # CPU test suite, no data needed
make data-bench               # CameraLogBench only (3.3 GB), verified: enough for reproduce-small (tables: see below)
make data                     # ... plus Poly Haven HDRIs + training crops (about 11 GB more): needed to train
```

`make setup` installs the official benchmark package from
`github.com/MediaStorm-Tech/MediaStormBench` at commit `baf2ab1` (`BENCH_REF` in the Makefile), the version all
recorded numbers were computed with. It needs Python 3.10+, `git` and network access to PyPI and GitHub. PyPI's
default PyTorch wheels bring the CUDA libraries (the venv is about 6 GB). Without an NVIDIA GPU, use
`make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu` for the much smaller CPU build. That is enough for
everything except `train` / `eval`.

`make data-bench` and `make data` run `scripts/download_data.py`:

- **CameraLogBench** comes from the Hugging Face dataset `mediatech-tech/MediaStormBench` at the pinned revision
  `234a7460` (`--revision` to override). The download is 1997 files, about 3.3 GB; the 276 GB of original videos
  are skipped. The script compares every file's size with the Hugging Face listing of that revision, checks the
  per-folder file counts and that every frame named in the annotations exists, then prints the licence notice.
  CameraLogBench is **CC BY-NC 4.0**: non-commercial use only, with attribution, and it is never committed to
  this repository. `python scripts/download_data.py --data-root DIR --verify-only` checks an existing copy against
  the Hugging Face listing (network needed; set `HF_TOKEN` if the Hub rate-limits you). Add `--offline` to check
  the file counts and annotation references alone, without network.
- **Poly Haven HDRIs** (CC0, `make data` only) are fetched by `camlog.synth.sources`. The 27 assets that the benchmark's synthetic
  scenes were built from are skipped, which left 973 panoramas (5.8 GB) when the recorded runs fetched them.
  The script then cuts them into 10630 training and 1032 validation crops (5.5 GB of float16 arrays).
  The training loader holds `train.npy` in RAM.

## Steps of `make reproduce`

`reproduce` = `data split baseline train eval agent-results analysis figures report-tables followup`. The times are from
the recorded runs on one RTX 5090 (32 GB) with a Xeon Gold 6530, Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2).
`make env-info` prints this stack; its output on the machine of the recorded runs is
`runs/reproduce_env_20261201/env.txt`. It was captured on 2026-12-01, after the recorded runs, on the same
stack on which the retraining check below reproduced the recorded checkpoint bit for bit. Training dominates the
total: 3 × 29.4–29.9 min. These are the `min` values on the last progress line of the recorded training logs
(`logs/train_camera_both{,_s1,_s2}.log`, next to `runs/`; not shipped). The retraining check took 28.5 min,
including its real_dev evaluation (`rc=0 elapsed=1710s` in
`runs/reproduce_train_check_20261201/camera_both/train.log`).

| target | what | hardware | time | outputs |
|---|---|---|---|---|
| `split` | `real` → `real_dev` (84 clips) / `real_test` (323 clips), seeded; checks the sha256 of both files against `tests/expected/split.json` | CPU | seconds | `SPLITS/` |
| `baseline` | formula baseline on every subset and on `real_test` | CPU | about 1 min in total | `RUNS/baseline/`, `RUNS/test/test__formula.jsonl` |
| `train` | specialist, 3 seeds (`camera_both`, `_s1`, `_s2`), 20 000 steps on synthetic renders, evaluated on `real_dev` and the synthetic sets | GPU | 29.4–29.9 min per seed (training logs) | `RUNS/model/<run>/` |
| `eval` | the frozen specialists on `real_test` (the report's one-time test evaluation; never use it for tuning) | GPU | about 2 min per seed | `preds_real_test.jsonl` |
| `agent-results` | restores the recorded agent runs from `results/agent/` (below) | CPU | seconds | `RUNS/test/`, `RUNS/agent/` |
| `analysis` | per-clip bootstrap CIs, paired tests (`camlog.analysis`), selective prediction (`camlog.selective`) | CPU | 18 s for analysis, figures and report-tables | `RUNS/analysis/` |
| `figures` | `docs/figures`-style PNG/SVG | CPU | (included above) | `FIGURES` |
| `report-tables` | official scorer report of the agent arms; copies the analysis tables to `STATS` and says whether they match `docs/stats/` | CPU | (included above) | `STATS` |
| `followup` | follow-up studies of the frozen systems (`camlog.followup`): Opus vs the specialist and the formula baseline on `real_chart` / `reencode`, low vs medium vs high effort and one vs three frames on `real_test`; says whether they match `docs/stats/` | CPU | seconds (+ about 20 s for the per-call traces, if present) | `STATS/{generalisation,effort_test,frames_test,effort_traces}.*`, `FIGURES` |

`ablations` (not part of `reproduce`) retrains the dev-only ablations: `formula_both`, `exposure_both`,
`camera_hist`, `camera_image` and `camera_both_long`. Each takes 30–60 min of GPU time. Likewise, `seeds-extra`
trains seeds 3 and 4 of the frozen config, `scaling` trains it on 25 % and 50 % of the training panoramas (about
30 min each), and `ablation-tables` writes the seed-spread, data-scaling and calibration tables and figures of
[findings_ablations.md](findings_ablations.md) into `docs/` from those runs. The calibration needs the checkpoints
and the dev / synthetic sets, never the test slice. `robustness` (GPU if 12 GB are free, else CPU, about 10 min on
an RTX 5090; needs `ffmpeg` with libx264) runs the five seed checkpoints under delivery degradations on real_dev
and the synthetic sets and writes the table and figure of [findings_robustness.md](findings_robustness.md).

A run directory that already has `ckpt.pt` is not retrained. `agent-results` never overwrites an existing results
file, so your own `agent-test` output is kept.

## `make reproduce-small` (CPU, no GPU, no model quota)

```bash
make data-bench               # once, if you have no copy of CameraLogBench yet (goes to data/CameraLogBench)
make reproduce-small          # split + formula checks
camlog fetch-weights          # the published seed-0 checkpoint, into ~/.cache/camlog (sha256-checked)
make reproduce-small CKPT="$HOME/.cache/camlog/camera_both.pt"   # + specialist ($XDG_CACHE_HOME/camlog if set)
```

**The recorded checkpoints are published** as assets of the GitHub release v0.1.0 (Apache-2.0; file list and
sha256 in the [model card](MODEL_CARD.md#download)). They are not in the repository. `camlog fetch-weights`
downloads seed 0 (`--all` adds seeds 1 and 2; `--dest DIR` puts them elsewhere), so someone with only a CPU
can run all three checks below; pass any of the three files as `CKPT=`. Without a `CKPT` file (the default is
`RUNS/model/camera_both/ckpt.pt`, which only a training run creates), `reproduce-small` runs the split and
formula checks, skips the specialist, and reports it as not checked (`reproduce-small: PASS (not checked:
specialist)`, `not_checked` in `check.json`). A checkpoint you trained yourself (`make train`) is checked only
if its sha256 matches a recorded one, which needs the same GPU and software stack (see Retraining).
On 2026-12-12 this path was run with the release file `camera_both.pt` (fetched through `camlog fetch-weights`
code from a local copy of the assets): PASS, specialist agreement 1.000 over the 84 dev clips
(`runs/reproduce_small_task40/check.json`).

This runs three checks against the expected numbers in `tests/expected/` (`python -m camlog.reproduce`):

1. **split**: rebuilds the split and compares sha256 hashes. This is an exact check.
2. **formula**: the formula baseline on the 84 `real_dev` clips (`cameralogbench.evidence`, CPU) against the
   recorded answers from `runs/baseline/real__formula.jsonl`.
3. **specialist**: CPU inference of `CKPT` on `real_dev` against the recorded GPU evaluation of the same
   checkpoint. The checkpoint is identified by its sha256, so any of the three seeds works.

Tolerance: each metric may differ by at most one clip (0.016 = 1/65 Log clips). At least 98 % (formula) and 97 %
(specialist) of the answers must be identical. The report goes to `SMALL/check.json` (default
`RUNS/reproduce_small/`).

Expected numbers on `real_dev`. They are read from the files named in each JSON's `source` field: the formula
baseline from `runs/baseline/real__formula.jsonl` and the specialists from `runs/model/<run>/preds_real_dev.jsonl`.

| system | Log acc | top-2 | macro acc | not-Log detected | Log clips / not-Log clips |
|---|---|---|---|---|---|
| formula baseline | 0.0615 | 0.1846 | 0.0402 | 0.000 | 65 / 19 |
| specialist `camera_both` (seed 0) | 0.2000 | 0.2769 | 0.2228 | 0.947 | 65 / 19 |
| specialist `camera_both_s1` | 0.1846 | 0.2615 | 0.1805 | 0.947 | 65 / 19 |
| specialist `camera_both_s2` | 0.2000 | 0.3077 | 0.2152 | 0.947 | 65 / 19 |

These are small-sample dev numbers: 13 of 65 Log clips is 0.200. The report's numbers with CIs are on the test
slice (`docs/stats/test.md`).

**Run here (2026-12-01).** The checkpoint and dataset were the recorded ones; the CPU was limited with
`taskset -c 0-3`, with `WORKERS=4`. All three seeds passed every check. Answers were identical to the recorded
ones: agreement 1.000 for the formula baseline and for each seed. Wall time was 32 s per seed, of which about 15 s
was specialist inference and 10 s the formula baseline. On a single core (`taskset -c 0`, `WORKERS=1`) it took
64 s. Reports are in `runs/reproduce_small/20261201_bf16_{4core,1core}_*/check.json`. After the change that
lets `reproduce-small` run without a checkpoint, both modes were run again. With `camera_both` and 4 cores the
check passed again (agreement 1.000, 32 s wall time). Without `CKPT`, the split and formula checks passed in 14 s,
with the specialist reported as not checked. Reports and logs:
`runs/reproduce_small/20261201_fix1_{camera_both,nockpt}{/check.json,.log}`.

On a machine with many cores, PyTorch starts one thread per core, and the specialist inference got slower, not
faster, when a new user ran it unpinned on such a machine (review round 2, [review_round2.md](review_round2.md)).
Pin it as above (`taskset -c 0-3 make reproduce-small ... WORKERS=4`) or set `OMP_NUM_THREADS=4`.

### Numerical precision matters for the specialist

The recorded evaluations ran under bfloat16 autocast on the GPU. `reproduce-small` uses bfloat16 autocast on the
CPU too (`PRECISION=bf16`, the default), and that reproduced every recorded answer. With `PRECISION=fp32`, plain
float32 changes some answers (`runs/reproduce_small/20261201_fp32_4core_*/check.json`):

| checkpoint | answers identical to the recorded run, fp32 | Log acc fp32 vs recorded | bf16 |
|---|---|---|---|
| `camera_both` | 84 / 84 | 0.2000 vs 0.2000 | 84 / 84 |
| `camera_both_s1` | 80 / 84 | 0.1385 vs 0.1846 (fails the check) | 84 / 84 |
| `camera_both_s2` | 82 / 84 | 0.2000 vs 0.2000 | 84 / 84 |

The specialist is therefore sensitive to inference precision on near-tied clips. `camlog predict` currently runs
float32 on the CPU (see `docs/cli.md`), so its answers can differ from the evaluated ones (noted in
`docs/TODO.md`).

### Retraining

Training is deterministic on the same hardware and software. On 2026-12-01, `camera_both` (seed 0, 20 000
steps) was retrained from the recorded crops on the same RTX 5090 and software stack. The run took 28.5 min,
including its real_dev evaluation. Every logged loss / accuracy / val_acc matched the recorded training log.
The new `ckpt.pt` had the **same sha256** as the recorded checkpoint (`69098e5e…`). Its real_dev answers and
synthetic-validation accuracies were identical too. Output: `runs/reproduce_train_check_20261201/camera_both/`
(`check_vs_recorded.json`). Only seed 0 was retrained here.

On other GPUs, other PyTorch/cuDNN versions, or with a different crop set, expect different checkpoints
(different kernels and bf16 rounding). The three-seed spread on test (accuracy 0.158 / 0.166 / 0.185,
`docs/stats/test.md`) gives a sense of how much a different run can move the numbers. The report uses the seed
mean for that reason.

## Rebuilding the docs tables

`docs/stats/` and `docs/figures/` come from four targets, all CPU and about 20 s in total:

```bash
make agent-results analysis figures report-tables    # outputs go to RUNS/analysis, RUNS/figures, RUNS/stats
```

`report-tables` ends by saying whether `test.md`, `test_r0.md` and `selective_test.md` are identical to
`docs/stats/`. Apart
from the shipped agent results (`results/agent/`, restored with your copy of the annotations), the analysis reads
two inputs that are not in the repository:

- `RUNS/test/test__formula.jsonl`, the formula baseline on real_test: `make baseline` (CPU, about 1 min);
- `RUNS/model/<seed>/preds_real_{dev,test}.jsonl` for the three specialist seeds: `make train eval` (GPU).

`make followup` additionally reads `RUNS/baseline/{real_chart,reencode}__formula.jsonl` (`make baseline`) and
`RUNS/model/<seed>/preds_{real_chart,reencode}.jsonl` (written by `make train`). Its thinking-token summary
(`docs/stats/effort_traces.*`) needs the per-call traces of the three effort runs, which are not shipped; without
them that file is left as recorded.

Without them, `analysis` and `figures` stop with the list of missing files. Until the checkpoints are published,
someone without a GPU cannot rebuild the specialist rows (see `docs/TODO.md`). With retrained checkpoints from
another GPU or software stack, expect `differs from docs/stats` (see Retraining).

## Agent results: recorded, not rerun

The LLM-agent numbers (Claude Opus 5.5 with and without tools; GPT-6.2 Sol on the dev slice) came from
the Claude Code and Codex CLIs on paid subscriptions. Rerunning them costs quota, and the answers would differ
anyway (sampling, model updates). `make reproduce` therefore reads the recorded results instead.

- **Shipped in the repo:** `results/agent/` (10 runs, 31.3 MB in total), see
  [results/README.md](../results/README.md). It holds model outputs only (answer, parsed evidence, tool-call
  names, token usage) and no image. CameraLogBench's labels are not redistributed. The fields copied from the
  annotations (gold label, accepted answers, item metadata, and the correctness flags derived from them) are
  removed by `camlog.results export`. Each run is split into two files:
  - `NAME.jsonl`, in plain text: the `curve` questions (every clip, all 17 options), sorted by question and
    without timestamps.
  - `NAME.sealed`, AES-256-GCM encrypted: everything that would reveal a label. The benchmark's `curve_absent`
    probe exists only for Log clips and removes the clip's true curve from the options. Its records, including
    their option lists, `request_hash` and image hashes, would therefore give away which clips are Log and which
    curve each one is, even without the gold fields. So would their position and the call timestamps between
    the plain-text records. The key is the SHA-256 of the gold curves of the run's clips, so anyone with the
    dataset can derive it and nobody without the labels can.

  `make agent-results` decrypts the sealed part with your own copy of the annotations, adds the label fields back,
  and writes the records in their original order (`camlog.results restore`). The tests check that the plain-text file
  stays the same when only the labels change (`tests/test_reproduce.py`).
- **Checked:** for all ten runs (the follow-up runs `test__opus_high`, `chart_reencode__opus_med`,
  `test__opus_low`, `test__opus_med_single` and `chart_reencode__opus_high` on 2026-12-11), the restored records equal the originals in every field except the dropped
  `raw` reply text and nested `usage` parts (`camlog.results verify`: 0 differences). Running `make agent-results
  analysis report-tables` on the restored files, with the recorded specialist predictions and formula baseline,
  reproduced `docs/stats/test.{md,json}` and `docs/stats/selective_test.{md,json}` byte for byte
  (`runs/reproduce_results_check_20261201/`). The official scorer's CSV was identical as well. Its Markdown report
  differed only in the generated-at time and results path of its header. An earlier check of `make figures` gave
  the same PNG figures. The SVGs differ only in matplotlib's embedded date and random clip-path ids. When the
  Sol test run was added (2026-12-11), and again when its last (`view`) arm was merged the same day, `camlog.analysis`
  on the restored `test__opus_med` and `test__sol_med` gave the same `test.{md,json}` and `test_r0.{md,json}` as on
  the original records.
- **Not shipped:** the per-call traces (every tool call with its output; 3.2 GB for the test run alone).
- **Rerunning (paid):** `make agent-test AGENT_OK=yes` (3528 calls: 3 arms × 2 option orders × 588 questions)
  and `make agent-dev AGENT_OK=yes`. They need `CAMLOG_CLAUDE` / `CAMLOG_CODEX` pointing to the CLI binaries.
  Without `AGENT_OK=yes` the targets refuse to run. The recorded test run took 01:23–06:37 wall clock,
  including a 1.6 h pause at the subscription's usage cap (04:34–06:11). These times are the first, last and
  largest gap between the `ts` fields of `runs/test/test__opus_med.jsonl`, also in the restored file. Each record's `cost_usd_equiv` field holds the
  API-equivalent price of that call.

## What is not exactly reproducible

- **Retrained specialists** are bit-identical only on the same GPU and software stack (see Retraining above).
  Elsewhere, use the seed spread as the error bar.
- **Poly Haven grows.** `fetch` downloads the current asset list minus the benchmark's sources, so a later fetch
  can return more panoramas than the 973 used here.
- **SVG figures** embed a timestamp and random ids; the PNGs and every table are deterministic.
