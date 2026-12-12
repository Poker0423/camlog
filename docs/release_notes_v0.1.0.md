# camlog v0.1.0

<!-- Release body for the v0.1.0 tag (docs/RELEASE_CHECKLIST.md). The links are absolute, pinned to the tag,
     so they also work on the release page; they assume the repository is github.com/Poker0423/camlog. -->

The first public version of camlog: it identifies which Log curve a camera recorded (Sony S-Log3, ARRI LogC3,
Canon C-Log2, ...) from three frames of a clip, on [CameraLogBench](https://arxiv.org/abs/2611.32172)'s 17
options (15 Log curves, `not_log`, `undetermined`), with two approaches: a specialist classifier trained only on
synthetic renders of the vendors' published formulas, and tool-calling LLM agents that measure the frames.

## Results (held-out real test slice)

265<!-- num:test_n_log --> Log clips, Log-curve accuracy with 95 % clip-bootstrap confidence intervals
([docs/stats/test.md](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/stats/test.md), written by `python -m camlog.analysis`):

| system | Log-curve accuracy |
|---|---|
| GPT-6.2 Sol, frames only (one option order) | 0.238 [0.189, 0.291]<!-- num:acc_sol_view --> |
| Claude Opus 5.5, measurement tools + the specialist as a tool | 0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> |
| GPT-6.2 Sol, measurement tools + the specialist as a tool | 0.223 [0.174, 0.275]<!-- num:acc_sol_expert --> |
| specialist alone (CPU, seconds per clip) | 0.170 [0.133, 0.211]<!-- num:acc_specialist --> |
| Claude Opus 5.5, frames only | 0.104 [0.072, 0.138]<!-- num:acc_opus_view --> |
| training-free formula baseline | 0.087 [0.053, 0.121]<!-- num:acc_formula --> |

The task is far from solved; the [report](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/report.pdf) and the [findings](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/findings_test.md) discuss what helps,
what does not, and the limitations.

## What is in this release

- **`camlog` command line** without any LLM: `camlog predict` (specialist ranking, formula check, abstention;
  `--formula-only` needs no weights), `camlog fetch-weights` (downloads the attached checkpoints, sha256-checked),
  `camlog curves`, and `camlog demo` (local gradio app with three CC0 example clips).
- **Trained specialist weights**, attached to this release (see below).
- **Specialist track**: training sources from CC0 Poly Haven HDRIs, a GPU renderer through every vendor's
  formula, a ResNet-18 + histogram-MLP classifier, selective prediction, seed / data-scaling / calibration /
  robustness ablations, and a preregistered v2 attempt that did not beat v1 on dev.
- **Agent track**: a harness that runs the official benchmark jobs through the Claude Code and Codex CLIs with a
  hermetic per-question MCP server of measurement tools, plus a function-calling loop for OpenAI-compatible
  endpoints. The recorded agent results ship in `results/agent/` without the benchmark's labels.
- **Evaluation and reproduction**: a seeded dev/test split, clip-bootstrap CIs with Holm-adjusted paired tests,
  `make reproduce-small` (CPU) and `make reproduce`, a fresh-clone audit, and a CPU Docker image.
- **Docs**: README, [technical report](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/report.pdf), [architecture](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/architecture.md), [model card](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/MODEL_CARD.md),
  [error analysis](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/error_analysis.md), a project page and a blog post.

The full list is in [CHANGELOG.md](https://github.com/Poker0423/camlog/blob/v0.1.0/CHANGELOG.md).

## Install

```bash
git clone https://github.com/Poker0423/camlog.git && cd camlog
python3 -m venv .venv && . .venv/bin/activate
make setup          # camlog with all extras + cameralogbench at the pinned commit
camlog predict camlog/demo/examples/pines_display_{1,2,3}.webp --formula-only
camlog fetch-weights --all   # the attached checkpoints, into ~/.cache/camlog
camlog predict camlog/demo/examples/piazza_slog3_{1,2,3}.webp
```

## Specialist weights (attached)

The three seeds of the specialist (`camera_both`, the files the recorded evaluations used), licensed
**Apache-2.0** like the code. `camlog fetch-weights` downloads seed 0 and `camlog fetch-weights --all` all
three, verifying each file's sha256; with all three loaded, `predict` applies the abstain threshold calibrated
on the dev slice. To check a manual download: `sha256sum -c SHA256SUMS`.

| file | seed | sha256 |
|---|---|---|
| `camera_both.pt` | 0 | `69098e5e67e174f13d218bf8c1d32bef1638e2ce08438f432f39e518b88cfe37` |
| `camera_both_s1.pt` | 1 | `089c9ba38ee0eccf92b2f8ad7547c0f236018e37fd40ea1c48376aaa71706097` |
| `camera_both_s2.pt` | 2 | `8fcd85bd1fd4c24bc6535109d25512c041cc715daf840ef1f3511af2b07fb85c` |
| `SHA256SUMS` | | the three lines above, for `sha256sum -c` |

Training data: random initialisation (no ImageNet), trained only on renders of CC0 Poly Haven panoramas through
the vendors' published formulas (the official Apache-2.0 curve code). CameraLogBench (CC BY-NC 4.0) was used only
for evaluation and dev-slice choices, never for training. Details: the
[model card](https://github.com/Poker0423/camlog/blob/v0.1.0/docs/MODEL_CARD.md).

The CPU image built by this release's workflow is `ghcr.io/poker0423/camlog:0.1.0`.

## Known limitations

- The specialist is right on fewer than a fifth of real Log clips (table above); treat its ranking as a hint. The
  `auto` abstain threshold applies only to the 3-seed ensemble it was calibrated on; with seed 0 alone `predict`
  does not abstain unless given `--abstain-threshold`.
- `cameralogbench` is not on PyPI and not declared in `pyproject.toml`, so `pip install camlog` alone does not
  give a working CLI; use `make setup` or the Docker image. Nothing is published to PyPI.
- CameraLogBench data (CC BY-NC 4.0) is not redistributed; `make data` downloads it at pinned revisions.
- Claude ran through the Claude Code CLI with frames fetched by a tool, which approximates but does not equal the
  paper's API setting.
