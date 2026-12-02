# Legacy queue scripts

These are the unattended shell queues that produced the recorded results in `runs/` on the development machine.
They are kept as provenance (which command, which seed, which arm produced which file), not as the way to
reproduce the project. Use the `Makefile` targets instead ([docs/REPRODUCE.md](../../docs/REPRODUCE.md)), which run
the same `python -m camlog...` / `python -m cameralogbench...` commands with configurable paths.

| script | what it ran | outputs |
|---|---|---|
| `train_queue.sh` | specialist ablations (`camera` / `formula` / `exposure` arms, `both` / `image` / `hist` branches), seed 0, 20 000 steps | `runs/model/{camera,formula,exposure}_both`, `camera_hist`, `camera_image` |
| `train_s3.sh` | seed repeats of the chosen arm (seeds 1 and 2) and a 40 000-step run | `runs/model/camera_both_s1`, `_s2`, `_long` |
| `agent_dev.sh` | first agent queue on real_dev, high effort: Opus `view` / `measure` / `full`; its second model (Fable) was stopped early and has no records | `runs/agent/dev__opus.jsonl` and its traces |
| `after_queues.sh` | was to run the `expert` arm on real_dev after the first queues; superseded by `agent_s3.sh` before it produced records | none |
| `agent_s3.sh` | medium-effort agent arms on real_dev (Claude Code and Codex backends) | `runs/agent/dev__opus_med.jsonl`, `dev__sol_med.jsonl` |
| `test_final.sh` | the single run of the frozen system on the held-out test slice | `runs/test/` |
| `gpu_seeds.sh` | two more seeds (3 and 4) of the frozen config, then an eval-only pass on the same sets as `test_final.sh` (fixed config, nothing tuned). It imported the frozen copy of the repo, whose `--eval-only` still overwrote the recorded `args`, so their `metrics.json` show `seed: 0` and `eval_only: true` (as do those of seeds 0-2 after `test_final.sh`); the seed is the one in the run name | `runs/model/camera_both_s3`, `_s4` |
| `train_scale.sh` | data scaling: the frozen config at 25 % / 50 % of the training panoramas (`--crop-fraction`), seed 0, dev and synthetic sets only (task 15) | `runs/model/scale_25`, `scale_50` |
| `v2_train.sh` | specialist v2 part 1: one training-data variant of the frozen config (`--codec-aug`, `--optics-aug`, `--graded-negatives`), seed 0, dev and synthetic sets only (task 22; `make v2-dev` runs the same) | `runs/model/v2_codec`, `v2_optics`, `v2_graded` |

Changes since they ran: they were moved here from `scripts/`, and the machine paths became overridable defaults
(`CAMLOG_ROOT`, `CAMLOG_CLAUDE`, `CAMLOG_CLI_PATH`). The commands themselves are unchanged.

Removed in the same clean-up (still in the git history): `serve_qwen.sh` (a vLLM server for an open-weight model;
no recorded result used it), `codex_probe.sh` (a one-off check of which tools a locked-down Codex session exposes)
and the root `sync.sh` (a personal deploy helper).

Do not rerun `test_final.sh`: the test slice is evaluated once, and its results are already in `runs/test/`.
