# Changelog

All notable changes to camlog are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

The first version.

### Added

- **Trained specialist weights** (`camera_both` seeds 0, 1, 2) under Apache-2.0, as assets of the GitHub release
  v0.1.0 with a `SHA256SUMS` file. They are the files the recorded evaluations used (same sha256 as
  `tests/expected/specialist_dev.json`); the model card gives the download, the hashes and the training-data
  statement (random initialisation, CC0 renders only; CameraLogBench used for evaluation and dev choices only).
- `camlog fetch-weights [--all] [--dest DIR]`: downloads the release assets with the standard library into
  `~/.cache/camlog`, writes to a temporary file, checks the sha256 pinned in `camlog/cli.py` (deletes the file on
  a mismatch), skips files already present with the right hash, and explains what to do when offline. `predict`
  and `demo` use the cached 3-seed ensemble when all three files are there, else seed 0.
- `camlog/weights.json` (shipped in the package): the dev-calibrated abstain threshold together with the sha256
  set of the 3-seed ensemble it was calibrated on.

- **Specialist track.** Training sources from CC0 Poly Haven HDRIs (`camlog.synth.sources`), a GPU renderer
  through every vendor's published formula with three realism arms (`camlog.synth.render`), and a ResNet-18 +
  histogram-MLP classifier trained only on synthetic renders (`camlog.model`, `camlog.train`).
- **Agent track.** A Claude Code / Codex harness that writes records in the official runner format
  (`camlog.agent_cli`), a hermetic per-question MCP server with measurement tools (`camlog.mcp_server`,
  `camlog.measure`), a function-calling loop for OpenAI-compatible endpoints (`camlog.toolloop`), and a
  subscription-usage guard for unattended runs (`camlog.usage_guard`).
- **Evaluation.** A seeded real_dev / real_test split (`camlog.split`), clip-bootstrap CIs and paired tests
  (`camlog.analysis`), report figures (`camlog.figures`), and the statistics tables of the held-out test slice
  (`docs/stats/`).
- **Selective prediction** for the specialist: reject option calibrated on dev, risk-coverage, the
  `curve_absent` probe, and split conformal sets (`camlog.selective`, `docs/findings_selective.md`).
- **Preregistered 5-seed ensemble** of the specialist (`camlog.ensemble`, `docs/preregistration_ensemble.md`,
  `docs/findings_ensemble.md`): dev comparison with the seed band, then one re-analysis of the recorded test
  predictions. The criterion was not met, so the headline stays the 3-seed mean.
- **Specialist ablations** (`docs/findings_ablations.md`, `make ablation-tables`): the spread over five training
  seeds (`scripts/seed_spread.py`), data scaling at 25 % / 50 % of the training panoramas on the dev slice
  (`camlog.train --crop-fraction`, `scripts/data_scaling.py`), and temperature scaling fitted on real_dev with
  ECE and reliability diagrams (`camlog.calibration`). None of them evaluates anything new on the test slice.
- **Technical report** (`docs/report.md`, `make report`): arXiv-style write-up whose tables are generated from
  `docs/stats/` by `scripts/make_report_tables.py` (`docs/tables/report_*.md`) and whose references come from
  the verified `docs/references.bib`; adds the majority-curve baseline, the specialist's design ablations and the
  high- vs medium-effort comparison for Opus on dev.
- **Report PDF** (`docs/report.pdf`, `make report-pdf`): the report restructured into a short main text (one
  results table, three figures) with appendices, printed without TeX by `scripts/build_report_pdf.py`
  (markdown-it-py to standalone HTML with `docs/report.css`, then Playwright's headless Chromium); the build fails
  if a table or figure is wider than the page.
- **Robustness to delivery degradations** (`docs/findings_robustness.md`, `make robustness`): the five seed
  checkpoints under JPEG / H.264 re-encoding, downscaling, noise, exposure shifts and a display contrast curve,
  one knob at a time, on real_dev and the synthetic sets (`camlog.degrade`, `scripts/robustness.py`).
- **Specialist v2, part 1** (`docs/findings_v2_dev.md`, `docs/preregistration_v2.md`, `make v2-dev`): three
  optional training-data changes (`camlog.synth.augment`: codec round trip, lens optics, graded not-Log
  negatives), each trained once and compared with the five v1 seeds on dev only, under a selection rule fixed
  before training. None beat v1, so v1 stays the specialist and no v2 test evaluation is preregistered.
- **`camlog` command line** without any LLM: `predict` (specialist ranking, formula check, abstention), `curves`,
  `demo`, plus the module CLIs (`docs/cli.md`).
- **Web demo** (`camlog demo`, gradio) with three CC0 example clips, and automatically recorded demo media
  (`docs/demo/`).
- **Error analysis of the agents** (`scripts/error_gallery.py`, `docs/error_analysis.md`): failure-mode
  taxonomy with script-computed counts over the whole test slice (dev as replication), a seeded, stratified
  12-case gallery from the traces (text only, no frames), and fix ideas.
- **GPT-6.2 Sol on the test slice** (`docs/findings_test.md` findings 9-12, `docs/stats/test_r0.md`, report
  Table D5): all three arms, Opus-Sol answer agreement matched on option order, the S-Log3 and `undetermined`
  shares on Log clips, and the complete recorded run in `results/agent/test__sol_med.*`. The `view` arm finished
  last and was merged separately (`camlog.analysis --exclude` kept it out while it ran): from frames alone Sol
  beats Opus and its tools make it worse. The test family of paired tests grew from 9 to 15, which raised every
  Holm-adjusted p that was below 1 (those already at 1.0, among them the matched Sol − Opus comparisons with tools
  and with the specialist, stayed there); no verdict changed.
- **Follow-up studies of the frozen Opus agent** (`camlog.followup`, `make followup`; no LLM call, no GPU):
  generalisation to the benchmark's `real_chart` and `reencode` subsets against the specialist seeds and the
  formula baseline, with scene-cluster CIs for `reencode` and per-subset tool use
  (`docs/findings_generalisation.md`, `docs/stats/generalisation.*`), and medium vs high reasoning effort on the
  test slice, paired on clips and option orders, with cost / latency / tool-call ratios and thinking tokens from
  the per-call traces (`docs/findings_effort.md`, `docs/stats/effort_{test,traces}.*`). Report Section 6.6 and
  Appendix F, README, project page; the two runs ship in `results/agent/` (`test__opus_high`,
  `chart_reencode__opus_med`). `camlog.analysis.analyse` now accepts a clip set without not-Log clips, and
  `load_specialist` reads `preds_<subset>.jsonl`.
- **Second batch of follow-up runs** (`make followup`; no new LLM call): low reasoning effort on the test slice
  (expert arm), with coverage of the questions that got a valid answer, a paired test on the questions both runs
  answered, and the rejected sessions' traces summarised apart (`camlog.followup effort` / `traces --records`);
  one frame instead of three (`camlog.followup frames`, `docs/stats/frames_test.*`, report Table F3); and the
  expert arm at high effort on `real_chart` / `reencode` as a separate family of tests per subset (`other_efforts`
  in `docs/stats/generalisation.json`). The effort family of paired tests grew from 3 to 4; the Holm-adjusted p of
  the high-effort tests did not change at the precision quoted. Three more runs ship in `results/agent/`
  (`test__opus_low`, `test__opus_med_single`, `chart_reencode__opus_high`).
- **Opus vs Sol on the dev slice** (`docs/findings_dev.md`, `make analysis-dev`): `camlog.analysis --usage`
  adds coverage (missing / failed / retried calls), latency, tool-call and token tables; `--rotation N` gives an
  order-matched comparison; `camlog.figures --prefix/--split` and a usage figure (`docs/figures/dev_*`).
- **Recorded agent results** without the benchmark's labels; the label-revealing parts are encrypted
  (`camlog.results`, `results/agent/`).
- **Reproduction**: `make reproduce-small` (CPU check against `tests/expected/`), `make reproduce` (everything
  except paid agent calls), and a verified data download at pinned revisions (`docs/REPRODUCE.md`). A
  fresh-clone audit (`docs/repro_audit.md`) added `make data-bench` (benchmark only), `make setup TORCH_INDEX=...`
  (CPU PyTorch) and clear errors for missing analysis inputs.
- **CPU Docker image** with a non-root user (`Dockerfile`, `docs/DOCKER.md`).
- **CI/CD**: ruff, package build, pytest with coverage on Python 3.10 and 3.12, a Docker smoke test, a release
  workflow (GitHub Release + GHCR image; PyPI off), and Dependabot (`docs/CI.md`).
- **Tests**: a CPU-only default suite with no dataset, GPU or network, plus `data` / `gpu` markers.
- **Docs**: README, architecture document, contributing guide, this changelog, and `CITATION.cff`.
- **Release polish**: a Hugging Face-style model card for the specialist whose tables are generated from the
  recorded statistics (`docs/MODEL_CARD.md`, `scripts/model_card.py`), `camlog.__version__` and
  `camlog --version`, and release checks for dead markdown links and for machine paths, e-mail addresses and
  credentials (`scripts/check_links.py`, `scripts/check_hygiene.py`, `make check-docs`, `tests/test_release.py`).
- **Upstream drafts** (not submitted): a patch and issue text for the OpenCV 5 EXR test failure of the benchmark
  code, and a PR description for its reserved `tools` tier (`docs/upstream/`).

- **Hiring-manager review** (`docs/review_notes.md`): first impression, strengths and the ten most important
  weaknesses, with the fixes below and the rest in `docs/TODO.md`.
- `camlog predict --formula-only`: the formula check without a checkpoint or PyTorch, so the command works
  before the weights are published.
- Holm-Bonferroni adjusted p-values for every paired test (`camlog.analysis.holm`, a `p (Holm)` column in
  `docs/stats/test.md` and the model card). All other numbers are unchanged.
- Drift guard for prose numbers: every number quoted in the README, the model card and the findings carries a
  `<!-- num:key -->` marker, `docs/numbers.yml` maps the key to its value in `docs/stats/*.json`, and
  `tests/test_docs_numbers.py` fails when they disagree. The markdown link check is also a named step of the CI
  `lint` job.
- **Project page and blog post.** A static page without framework, CDN or JavaScript (`docs/site/`), generated
  by `scripts/build_site.py` from `docs/stats/` (through `docs/numbers.yml`), `docs/tables/report_main.md`,
  `docs/figures/accuracy_ci.svg`, `CITATION.cff` and `docs/references.bib` (`make site`; `tests/test_site.py`
  checks that the committed page equals a fresh build). A manual-only GitHub Pages workflow
  (`.github/workflows/pages.yml`) for when the repository is public, `scripts/screenshot_site.py` (Playwright
  screenshots at desktop and mobile widths with overflow and broken-media checks), and a technical blog post
  (`docs/blog.md`) whose numbers are checked like the other prose docs.
- **Interactive project page.** `docs/site/` becomes a self-contained interactive page (vanilla JS + inline SVG,
  no library, no network request; works from `file://` and GitHub Pages; light/dark; keyboard and table views):
  hero numbers with CIs, Log transfer curves sampled from the official formulas, an approach diagram, a results
  explorer (slice / metric / model / arm; CI bars, paired differences, per-curve recall heatmap, confusion matrix),
  selective prediction and agent abstention, robustness and ablations, and a viewer for four recorded agent
  transcripts (text only). Every chart reads `docs/site/data.json` (and `data.js`, the same JSON for `file://`),
  written by `scripts/build_site.py` from `docs/stats/`; `scripts/site_extras.py` writes the curve samples and the
  trace excerpts it needs (`docs/stats/site_{curves,traces}.json`). `tests/test_site.py` checks data.json against
  `docs/stats`; `scripts/screenshot_site.py` now shoots 1440 / 390 px in light and dark and fails on console
  errors.
- **Review round 2** (`docs/review_round2.md`): a sign-flip permutation check of the test report's paired
  p-values (`camlog.analysis.sign_flip`, `scripts/permutation_check.py`, `make permutation-check`,
  `docs/stats/permutation_test.{json,md}`; same verdicts as the bootstrap), and the torch-free class list
  `camlog/classes.py`.
- **Public-release preparation** (nothing published): `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1),
  `SECURITY.md`, a question issue template, the GitHub handle as `CITATION.cff` author (name fields for the
  maintainer to fill in), a generated social preview image (`scripts/social_preview.py`, `make social-preview`),
  release notes for v0.1.0 (`docs/release_notes_v0.1.0.md`) and the maintainer's step-by-step
  `docs/RELEASE_CHECKLIST.md`, which also lists the findings of the git-history scan.
  `scripts/check_hygiene.py` now also flags internal names, committed benchmark data, media outside the figure
  and demo directories and files above 50 MB (warning above 5 MB), and `--history` scans every blob and commit
  message of the git history.
- **Pre-publication audit** (`docs/PUBLISH_READINESS.md`, task 39): verdict and checklist for making the
  repository public, from `scripts/publish_audit.py`, a report-only scan of the tree and of every blob and commit
  message in the history for credentials, e-mail addresses, IP addresses, ssh ports and aliases, host names,
  machine paths and run-time names (other directories on a shared machine), also inside binary files.
- **Handoff notes** (`docs/HANDOFF.md`): final state of the results, the task list of
  the development week, the decisions left to the maintainer and the short publish path. Its numbers are checked
  by `tests/test_docs_numbers.py` like the other prose docs.

### Changed

- `--abstain-threshold auto` applies the dev-calibrated threshold only when the loaded checkpoints are exactly
  the three published seeds (compared by sha256), and otherwise never abstains and says why (review round 2
  #10). It reads the threshold from `camlog/weights.json` instead of `docs/stats/`, so an installed wheel
  behaves like a repo checkout, and the Docker image no longer copies `docs/stats/selective_test.*`.
- `camlog.followup.coverage` orders tied tool shares by name: they followed the per-process string-hash order,
  so `docs/stats/effort_test.*` could come out with two tools swapped from one run to the next (task 39; no value
  changed).
- The `git clone` lines of the README and CONTRIBUTING name `Poker0423/camlog` instead of `OWNER`, and the
  README's licence section states that the error gallery quotes the gold labels of 12 test clips.
- Final integration (task 34): every statistic, figure, report table, the PDF and the project-page data were
  regenerated from the recorded runs and came out unchanged. The report abstract now says that Sol with tools
  abstains about as often whether the true curve is offered or not, and the demo voice-over follows the order of
  the recorded trace (Opus measures the frame before asking the specialist).
- The project page's effort chart shows the paired test-slice comparison (with mean cost per call) instead of the
  dev pilot, and `docs/site/data.json` keeps 6 decimals instead of 4: rounding to 4 and then to the 3 shown
  decimals displayed some values one unit off (0.14151 as 0.141).
- The unattended queue scripts that produced the recorded runs moved to `scripts/legacy/` (with a note on what
  each produced); their machine paths became overridable defaults.
- The findings and the README now state that the tools → tools + specialist step for Opus (+0.064) is not
  significant after the Holm adjustment; the frames-only → tools + specialist gain (+0.126) is.
- `camlog.train --eval-only` loads the checkpoint with `weights_only=True` and its own branch layout, and keeps
  the training `args`, the loss `curve` and the evaluation sets it does not re-run in `metrics.json` (this pass's
  arguments go to `eval_args`).
- Review round 2 fixes: `camlog.analysis` scores only the latest record per question (a resumed retry no longer
  counts twice) and pools a system across several `--agent` files; same-named specialist runs are refused; the
  probe's renormalisation no longer yields NaN; `camlog.train` logs the true mean over a partial window; the CLI,
  `camlog.results` and `scripts/download_data.py` report bad input, missing extras and Hub errors as one-line
  errors. No recorded number changed (every `docs/stats/` file regenerates byte for byte).
- `camlog.usage_guard` no longer defaults to the development machine's paths: the usage reader
  (`CAMLOG_USAGE_PY`), status log (`CAMLOG_STATUS`) and caps file (`CAMLOG_CAPS_FILE`) are unset unless
  configured (Claude calls wait while no reader is set, as for an unreadable one; pauses go to stderr), and the
  cache defaults to `~/.cache/camlog/`. `python -m camlog.summary --root` defaults to `$CAMLOG_ROOT` or the
  current directory. Development-process notes moved from `docs/TODO.md` to `docs/dev/README.md`.

### Removed

- `scripts/serve_qwen.sh` (no recorded result used the open-weight server), `scripts/codex_probe.sh` (a one-off
  probe) and the personal deploy helper `sync.sh`. All three remain in the git history.
