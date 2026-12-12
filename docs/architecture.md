# Architecture

camlog identifies which Log encoding a camera wrote from three frames of a clip, out of CameraLogBench's 17
options (15 curves, `not_log`, `undetermined`). Two tracks share the measurement code and the evaluation: a
**specialist** classifier trained only on synthetic renders of the published formulas, and **tool-calling LLM
agents**. Formulas, taxonomy, prompts, record format and scorer come from the official `cameralogbench` package
(pinned by `BENCH_REF` in the `Makefile`); camlog reimplements none of them.

## System overview

```mermaid
flowchart TD
    subgraph T1["Track 1: specialist (no LLM)"]
        HDRI["Poly Haven HDRIs (CC0)"] --> SRC["camlog.synth.sources<br/>scene-linear crops"]
        SRC --> REN["camlog.synth.render.Renderer<br/>GPU, fresh renders every batch"]
        REN --> TRAIN["camlog.train<br/>ResNet-18 + histogram MLP"]
        TRAIN --> CKPT[("ckpt.pt")]
        CKPT --> CLI["camlog predict<br/>camlog.cli"]
    end
    subgraph T2["Track 2: tool-calling agents"]
        BENCH["CameraLogBench frames + annotations"] --> SPLIT["camlog.split<br/>real_dev / real_test"]
        SPLIT --> HARN["camlog.agent_cli<br/>official runner jobs"]
        HARN -->|"claude / codex backend"| MCP["camlog.mcp_server<br/>one hermetic server per question"]
        HARN -->|"openai backend"| LOOP["camlog.toolloop<br/>in-process function calling"]
        MCP --> MEAS["camlog.measure<br/>measurement primitives"]
        LOOP --> MEAS
        HARN --> REC[("records JSONL<br/>official format")]
        REC --> SCORE["cameralogbench.eval.score<br/>official scorer"]
        REC --> AN["camlog.analysis<br/>camlog.selective"]
        AN --> FIG["camlog.figures"]
    end
    CKPT -.->|"expert arm"| MEAS
    TRAIN -.->|"preds_real_*.jsonl"| AN
    BASE["cameralogbench.evidence<br/>formula baseline"] -.-> AN
```

One agent question with the Claude backend (Codex is the same with `codex exec`):

```mermaid
sequenceDiagram
    participant R as agent_cli.run_one
    participant G as usage_guard
    participant C as claude -p in a temp dir
    participant M as mcp_server (stdio)
    participant X as measure
    R->>G: wait_for_budget(backend, model)
    R->>C: prompt + mcp.json with CAMLOG_FRAMES and CAMLOG_ARM
    C->>M: start server, list the arm's tools
    C->>M: view_frame(1), candidate_check(2), ...
    M->>X: frame path (never shown to the model)
    X-->>M: dict in 10-bit code values
    M-->>C: image or JSON, path-free errors
    C-->>R: stream-json transcript and final answer
    R->>R: runner.make_record, request_hash, append to JSONL
```

## Module map

| module | responsibility |
|---|---|
| `camlog/synth/sources.py` | Fetch Poly Haven HDRIs (minus those behind the benchmark's synthetic scenes); cut crops at log-average 0.18; split by panorama. |
| `camlog/synth/render.py` | `Renderer`: linear crops to 8-bit frames per class (14 curves with a formula + `not_log`); realism arms `formula` / `exposure` / `camera`. |
| `camlog/synth/augment.py` | Optional v2 training changes, off by default: codec round trip, lens optics, graded not-Log negatives (`camlog.train --codec-aug / --optics-aug / --graded-negatives`). |
| `camlog/model.py` | `Net` (ResNet-18 + MLP over per-channel histograms), frame loader, `weights_only` checkpoint loader. |
| `camlog/train.py` | Train on online renders; evaluate on synthetic val crops and annotation files (`preds_*.jsonl`, `metrics.json`). |
| `camlog/cli.py` | `camlog predict` (seed ensemble + formula check, optional abstention), `curves`, `demo`, aliases `agent` / `analyse` / `train`. |
| `camlog/demo/` | `camlog demo` (optional `demo` extra): gradio app over `cli.analyse` (`app.py`), UI-free plots, waveform and decode previews (`views.py`), three CC0-derived example clips. |
| `camlog/measure.py` | Measurement primitives over one frame; never sees options or labels. |
| `camlog/mcp_server.py` | stdio MCP server exposing `measure` for the frames of one question, gated by arm. |
| `camlog/agent_cli.py` | Agent harness: official jobs through the `claude`, `codex` or `openai` backend; resumable records. |
| `camlog/toolloop.py` | Function-calling loop over an OpenAI-compatible endpoint, same tool sets. |
| `camlog/usage_guard.py` | Blocks subscription-backend calls while plan usage is above a cap. |
| `camlog/split.py` | Seeded, clip-level, curve-stratified dev/test split of the `real` subset. |
| `camlog/analysis.py` | Per-clip scores, clip-bootstrap CIs, paired differences, confusions, abstention probe. |
| `camlog/followup.py` | Follow-up studies of the frozen systems from recorded outputs: other real subsets (scene-cluster CIs, tool use, other efforts as their own test family), and one-factor comparisons on the test slice (reasoning effort, frame input: paired accuracy, coverage of rejected calls, cost ratios, traces). |
| `camlog/selective.py` | Specialist confidence: risk-coverage, dev-calibrated reject threshold, conformal sets. |
| `camlog/calibration.py` | Temperature scaling of the specialist fitted on real_dev (refuses the test slice), ECE, reliability diagrams. |
| `camlog/ensemble.py` | 5-seed probability-average ensemble vs the seed band from the recorded predictions: dev comparison, and the single preregistered test evaluation (refuses an uncommitted preregistration or a second run). |
| `camlog/degrade.py` | Delivery degradations of an 8-bit frame (JPEG, H.264 via ffmpeg, downscaling, noise, exposure through the gold curve, contrast curve) for `scripts/robustness.py`. |
| `camlog/figures.py` | Report figures from `analysis` JSON. |
| `camlog/results.py` | Ship agent results without labels (plaintext + AES-GCM part keyed by the gold labels); restore them. |
| `camlog/reproduce.py` | CPU check of split, formula baseline and specialist answers against `tests/expected/`. |
| `camlog/summary.py` | Markdown summary of dev-slice runs under `runs/`. |

## Key design decisions

### Hermetic per-question MCP server; paths are hidden

`agent_cli.call_claude` starts every question as a fresh `claude -p` session in a new temporary directory, with
built-in tools disabled (`--tools ""`), no settings (`--setting-sources ""`), no session persistence, and only the
`camlog` server allowed (`--strict-mcp-config --allowedTools mcp__camlog`). `call_codex` does the same with
`--sandbox read-only`, `--ignore-user-config`, web search off and every built-in tool in `CODEX_DISABLE` disabled.
The server reads `CAMLOG_FRAMES` at start-up: one process, one question.

The model addresses frames by number (`mcp_server._path`); paths never appear in tool output, and `_safe` replaces
any non-`ValueError` exception with `measurement failed (<type>)`. Why: a path names the clip
(`frames/real/R002/p50.webp`) and the dataset directory, whose `annotations/` hold the gold labels; a model with a
path and any file access could read the answer. `tests/test_core.py` asserts tool output is path-free.
**Trade-off:** a process start per question, and frames arrive via `view_frame` (PNG, long side capped at 1568 px),
not inline, so the `view` arm approximates the official `zero_shot` tier rather than equalling it.

### Online GPU rendering instead of a stored dataset

`camlog.train` draws a batch of crops, picks a uniformly random class per crop and renders it on the GPU
(`Renderer.__call__`) at every step, so no rendered image is seen twice. The renderer's random exposure, white
balance, clipping, noise and blur come from a seeded `torch.Generator`. **Trade-offs:** storage is the 5.5 GB crop
array, not a dataset growing with steps × classes × arms, and a new curve or arm needs no regeneration. In exchange,
training is only practical on a GPU, and exact reproduction depends on the device's RNG and kernels; the synthetic
val score uses a fixed seed (`eval_synth`, 1234).

### LUT-based encoding and its error bound

The formulas are float64 NumPy code, one curve per call. `Renderer` samples each once at 16385 knots, uniform in
`asinh(1000·x)` over linear [-0.05, 200] (dense near black, where curves bend most); `encode` interpolates linearly
with a per-sample `gather`, so one batch mixes classes on the GPU. `scripts/lut_error.py` measures the error
against `cameralogbench.curves.encode` on a 20 M-point grid (`runs/analysis/lut_error.json`):

- non-negative light: at most **0.07** 10-bit code values (Nikon N-Log, at its segment knee, linear 0.328); every
  other curve stays under 0.005;
- negative light (noise below black): up to **2.07** code values for N-Log near linear -0.0075, where its
  cube-root segment has infinite slope (Kine Log3: 0.08).

Both are below the 8-bit storage step of 4.01 code values (`quantise`). Inputs above linear 200 (about 10 stops over
grey) are clamped; LogC4 and BMD Film Gen5 have not reached code 1.0 there, so extreme highlights in the `formula` /
`exposure` arms land low (the `camera` arm clips at `clip_linear` first).

### Clip-level paired bootstrap

`analysis.clip_scores` reduces every system to one score per clip (mean over the two option-order rotations for
LLM arms, over seeds for the specialist). `boot_ci` resamples clips (default 10 000 resamples, seed 20261201), with
Log and not-Log clips resampled separately. `paired` resamples the per-clip difference on clips both systems
answered and reports a two-sided bootstrap p, floored at 1/B; `holm` adjusts the p-values of all paired tests
of one report for multiple comparisons (Holm-Bonferroni). **Why:** rotations share frames, so calls are not
independent and resampling them would understate uncertainty. **Trade-off:** wider CIs; per-curve recall (Kine Log3
has 4 test clips) is descriptive only.

### Dev/test protocol

The benchmark ships test data only, so `camlog.split` holds out a dev slice: 20 % of clips per gold curve (seed
20261201); a graded not-Log negative follows the clip it was graded from. This gives 84 dev and 323 test clips
(`splits/split_summary.json`). Everything was tuned on `real_dev`; the test slice was run once with
the frozen system (`scripts/legacy/test_final.sh`). `selective.py` calibrates thresholds and conformal quantiles on
dev only, re-calibrating per bootstrap resample. `reproduce check` verifies a rebuilt split is byte-identical.

### Usage guard for subscription backends

Claude Code and Codex run on subscription logins, not API keys. Before every attempt, `run_one` calls
`usage_guard.wait_for_budget`: it reads plan usage through an external reader (`CAMLOG_USAGE_PY`), caches it across
workers under a file lock (`CAMLOG_USAGE_TTL`, default 180 s), and sleeps while a cap is reached (defaults: Claude
72 % session / 50 % weekly, Codex 98 %; env-overridable). Unreadable usage, including no reader configured, makes
Claude wait (fail-safe) and lets Codex proceed; pauses are logged to `CAMLOG_STATUS` (stderr if unset). No reader
ships with camlog. `--no-guard` disables the guard; `openai` never uses it.
**Trade-off:** unattended queues cannot exhaust a plan, but depend on an outside script and may stall for hours.

### The `tools` tier as an OpenAI-compatible loop

The official prompts reserve a `tools` tier and raise `NotImplementedError`: it "needs a function-calling loop
that exposes measurement tools". `toolloop.call_openai` is that loop: frames inline as in `zero_shot`, the `view`
arm sends exactly the official prompt, other arms prepend a tool hint, and `measure` runs in-process with a round cap
(`CAMLOG_MAX_TOOL_ROUNDS`, default 12; then `tool_choice` is `none`). The OpenAI wire format (plain `urllib`, no SDK)
lets one loop serve vLLM-hosted open-weight models and compatible providers. **Trade-off:** no process isolation,
acceptable because the model has no file tools and errors stay path-free. No recorded result uses this backend yet
(no `os_` tier in `runs/agent/`).

## Extension points

**Add a curve.** The curve must exist upstream in `cameralogbench.curves` and
`taxonomy.OPTION_SET_CURVE_EXT2`. `render.LOG_CLASSES` and `measure.CURVE_IDS` derive from that list automatically.
A curve without a published formula must be excluded in `render.LOG_CLASSES`, as `dji_dlogm` is. The renderer needs
`curves.encode`, `curve_gamut` and `expected_table_row(...)["clip_linear"]`. Add a label in `figures.SHORT`, rerun
`scripts/lut_error.py` and `tests/test_core.py::test_renderer_lut_matches_formula`, and retrain, because the
checkpoint's class list changes.

**Add a tool.** Write the primitive in `measure.py` (takes a path, returns a JSON-able dict in 10-bit code
values, never sees labels). Register it in `mcp_server.py` under the right `LEVEL` gate. Add its schema and level to `toolloop.TOOLS`,
its dispatch to `run_tool`, and its mention to `agent_cli._ACCESS` / `toolloop._HINT`. Extend the path-free test.
Two caveats: `mcp_server._safe` passes `ValueError` messages through, so never put a path in one. And
`agent_cli.key_of` does not hash the tool list, so bump its `"cc1"` salt or use a new arm name. Otherwise a resumed
run mixes tool sets.

**Add a backend.** Write `call_x(prompt, frames, arm, model, effort, timeout, trace_path)` returning
`dict(raw, usage, error, finish_reason, tools, turns, cost)`. Set `error` (and `raw=None`) for infrastructure faults: the call
is retried, rerun on resume, and no answer is parsed from it. Add it to `--backend`, `run_one`'s dispatch, the transport map and the tier-prefix map. Hook
`usage_guard` if it spends a subscription. Note that `analysis.load_agent` names systems `model:arm` and drops the
tier prefix, so the same model and arm on two backends would merge.

## Known limitations

- `cameralogbench` is not declared in `pyproject.toml` (`make setup` installs it from git).
- Claude runs go through the Claude Code CLI with frames behind `view_frame`, not the paper's API path.
- Claude-backend hermeticity rests on CLI flags; only Codex has an OS sandbox. The MCP server can read the disk.
- `usage_guard` needs an external usage reader (`CAMLOG_USAGE_PY`); none ships with camlog.
- `camlog predict` shows the formula check beside the ranking without combining them, and runs in float32 while
  recorded evaluations used bf16 autocast (`docs/REPRODUCE.md`). Without weights (`camlog fetch-weights`
  downloads the published ones), `predict --formula-only` runs the formula check alone, which rules curves out
  but cannot rank the rest.
- The LUT is coarsest at N-Log's knee and cube-root segment (up to 0.07 code values within about 1e-3 of the
  knee); the tests exclude the published knee regions and bound the error there separately
  (`tests/test_render.py::test_lut_error_at_a_segment_knee_is_bounded_by_the_formulas_own_jump`).
- Few test clips per curve; specialist seed variance is large relative to some effects (`docs/findings_test.md`).
  The paired tests are Holm-adjusted over the 15 comparisons of `docs/stats/test.md`; tools → tools + specialist
  is not significant after the adjustment, for Opus or for GPT-6.2 Sol. Sol ran one option order on test; Opus vs
  Sol is paired on that order in `docs/stats/test_r0.md`. (`camlog.analysis --exclude` drops an unfinished arm;
  no recorded run needs it now.)
- `camlog.summary` defaults its `--root` to the development machine's directory when it exists.

Usage: `docs/cli.md`, `docs/REPRODUCE.md`, `docs/CI.md`, `docs/DOCKER.md`. Open items: `docs/TODO.md`.
