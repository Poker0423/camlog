# TODO

Out-of-scope findings noted by task sessions (fix in a dedicated task).

- [x] Follow-up Opus runs not merged by task 31 (`queues/opus_extra2.sh`): E5 low effort, E6 single frame and E7
  high effort on `real_chart` / `reencode`. (Done in task 32: all three runs are complete; E5 has valid answers
  for 464 of 1176 questions because low effort mostly answered without viewing a frame, which `agent_cli`
  rejects. Failed questions count as wrong, answered ones are paired apart; E7 is an `other_efforts` block.)
- [ ] The rejected low-effort sessions (`runs/test/traces_opus_low`, the last session of the 712 unanswered
  questions) hold the answer the model gave without viewing a frame. Parsing those answers would show whether
  low effort just copies the specialist (every one of them called `specialist_model`); they must stay out of the
  protocol score. Task 32.
- [ ] Low effort and the single frame ran only the expert arm, the high-effort generalisation run only the expert
  arm too. The tools arm with one frame on the test slice would make the chart comparison (one frame each) a
  controlled one; it needs new paid calls. Task 32.
- [ ] The queue scripts of the follow-up Opus runs (`opus_extra.sh`, `opus_extra2.sh` next to the runs, not in the
  repo) are not under `scripts/legacy/` like the earlier queues; ship them with their machine paths made
  overridable. Task 31.
- [x] `CHANGELOG.md` (Sol on the test slice) points at "report Table 2"; the Opus vs Sol table is Table D5 and
  Table 2 does not exist (the follow-up tables are F1 / F2 / F3). Found in task 31. (Fixed in task 34.)
- [ ] `reencode` has six source scenes; `camlog.followup` reports a scene-cluster percentile CI next to the clip
  CI, but with six clusters that interval is rough (it can even be narrower than the clip CI). A permutation or
  exact test over scenes would be the better second opinion. Task 31.
- [ ] Binaries in git history (review of task 26, task 34): each re-recording of `docs/demo/` adds about 13 MB
  (`demo.mp4` already has an 8.7 MB and a superseded 6.6 MB version in history). Before more re-recordings, move
  the media to Git LFS or to release assets, or squash the public history (docs/RELEASE_CHECKLIST.md, section 3).
  Task 37 re-recorded once more (the shipped video filmed a stale Sol state), adding another ~13 MB version.
- [ ] Dockerfile builder stage (found by `scripts/ci_local.sh`, task 20): the two `pip install` calls resolve
  separately, like `make setup` did before it was merged into one call. `cameralogbench` first pulls OpenCV 5.x,
  and `pip install -e .[...]` then replaces it with the 4.x that camlog pins (`<5`). That wastes about 64 MB of
  download per uncached build; the final image is correct. Install `cameralogbench` and camlog in one `pip` call
  (after the `COPY`s), or constrain OpenCV in the first call.
- [ ] `scripts/ci_local.sh` (task 20) cannot replay the real image: OS packages, base-image libraries, file
  ownership and uid (see docs/CI.md). The first docker job on GitHub after a change to an image input is still the
  only full check.
- [ ] Renderer LUT at segment knees (task 04 made the test deterministic and quantified the error): Nikon
  N-Log's formula jumps by 0.23 code values at linear 0.328, and the lookup table interpolates across that jump
  over one table cell, so the rendered code is off by up to 0.07 code values within about 1e-3 of the knee
  (`tests/test_render.py::test_lut_error_at_a_segment_knee_is_bounded_by_the_formulas_own_jump`). That is
  below 0.02 of an 8-bit step, but a dense LUT knot on each side of every breakpoint in
  `camlog/synth/render.py` would remove it.
- [ ] `camlog.agent_cli.key_of` (the resume key) does not hash the arm's tool list or the access text. Changing an
  arm's tools and resuming the same output file therefore mixes tool sets silently. Hash the tool names of the arm
  (or bump the `"cc1"` salt when tools change). Found in task 08.
- [ ] `camlog.analysis.load_agent` names systems `model:arm` and drops the backend prefix of `tier`
  (`cc_` / `cx_` / `os_`). Records of one model and arm from two backends would be pooled into one system. Found in
  task 08.
- [ ] `docs/architecture.md` (task 08): the two mermaid diagrams use only basic `flowchart TD` / `sequenceDiagram`
  syntax but were not rendered here (no mermaid CLI). Check that they render on GitHub after the first push.
- [ ] `cameralogbench` is imported everywhere (measure, synth, the CLI) but is not declared in `pyproject.toml`
  (it is not on PyPI; declare it as a git/path dependency or vendor the formulas), so `pip install camlog`
  alone does not yet give a working CLI. Task 03 declared `torch`/`torchvision` as the optional `model` group;
  the tests still need them, so the `dev` group (or CI) should pull in `model` too. Since task 05, `make setup` installs
  `cameralogbench` from git at the pinned commit, but `pyproject.toml` still does not declare it.
- [x] `matplotlib` is imported by `camlog.figures` and by the figure step of `camlog.selective` (lazy import, so
  the tests do not need it) but is not declared in `pyproject.toml`; add an optional `plots` group. (Done in task
  05: `plots` and `data` groups.)
- [ ] Selective prediction (task 01): the specialist has only 3 seeds, so vote entropy takes three values and the
  80 % / 90 % reject thresholds collapse to the same level. More seeds would give a usable disagreement score.
  The dev-calibrated max-softmax threshold under-covers on test (0.72 vs 0.80 target, see
  `docs/findings_selective.md`); a larger calibration split would tighten it.
- [x] CLI (task 03): when the weights are published, set `WEIGHTS_URL` in `camlog/cli.py` and ship the
  calibrated abstain threshold with them (e.g. in the checkpoint dict). An installed wheel has no `docs/`, so
  `--abstain-threshold auto` currently never abstains outside a repo checkout. (Done in task 40: `WEIGHTS_URL`
  and the sha256 pins are set, and the threshold ships in the package as `camlog/weights.json`.)
- [ ] CLI (task 03): `predict` reports the formula check next to the specialist ranking but does not combine them
  (e.g. by zeroing ruled-out curves and renormalising). Whether that helps should be measured on real_dev first.
- [x] `camlog.train --eval-only` still loads its checkpoint with `torch.load(weights_only=False)`; since task 03,
  `camlog.model.load_checkpoint` uses `weights_only=True`, and the train path could do the same. (Done in task 14:
  it uses `load_checkpoint`, so the branches also come from the checkpoint.)
- [ ] Test coverage gaps after task 04 (default CPU suite at 90 % line coverage): `camlog.synth.sources` `fetch`
  (network download) and `crops` (multiprocessing pool over a directory of HDRIs) are untested, only their
  pure helpers `_view` / `_crops_one` are; `camlog/__main__.py` is untested.
- [ ] Reproduction (task 05): `camlog predict` runs the specialist in float32 on the CPU, but the evaluated
  numbers come from bfloat16 autocast. On real_dev, float32 changes 4 of 84 answers of `camera_both_s1` (Log acc
  0.138 vs 0.185), while CPU bf16 autocast reproduces all recorded answers (`docs/REPRODUCE.md`). Consider bf16
  autocast in `cli.specialist`, but measure the CLI tests and speed first.
- [x] `camlog.train --eval-only` rewrites `metrics.json` from scratch: `args` then shows the eval-only defaults
  (e.g. `seed: 0` for `camera_both_s1` / `_s2`) and the training `curve` is emptied. Keep the training args and
  curve when re-evaluating. The real seeds (0, 1, 2) are in `scripts/legacy/train_queue.sh` / `train_s3.sh` and the Makefile.
  (Done in task 14 for future passes: an existing `metrics.json` is merged and the pass's args go to `eval_args`.
  The recorded `camera_both_s1` / `_s2` files were written before the fix and still show `seed: 0`.)
- [ ] `camlog.summary` defaults its `--root` to the development machine's data directory (task 13: the `--root`
  flag exists, falling back to the cwd elsewhere); add it to `make report-tables` (dev-slice tables).
- [ ] SVG figures are not byte-reproducible (matplotlib writes `dc:date` and random clip-path ids). Set
  `svg.hashsalt` and `metadata={"Date": None}` in `camlog.figures` / `camlog.selective`.
- [ ] Poly Haven's asset list grows, so `camlog.synth.sources fetch` returns a different training set later.
  Ship the 973 asset ids used (`data_train/hdri/sources.jsonl`, CC0 metadata) and add `fetch --assets-from`.
- [ ] Docker (task 06): the image has never been built here (no Docker daemon). Since task 07, the `docker` job of
  `.github/workflows/ci.yml` builds it and runs `--help` and `curves`. Check the first run on GitHub and tick
  this off once it is green. `tests/test_docker.py` checks only the static consistency (COPY paths,
  `.dockerignore`, pins, extras, `BENCH_REF`).
- [x] Docker (task 06 → task 10): once the demo exists, build with `CAMLOG_EXTRAS=model,demo` (make it the
  `Dockerfile` default), `EXPOSE` the demo port, and add the `docker run -p` line to `docs/DOCKER.md`. (Done in
  task 10, plus a CI step that imports `camlog.demo.app` in the image. Not built here: no Docker daemon, so the
  image size with gradio is unmeasured.)
- [x] Docker: once the weights are published, consider a `camlog fetch-weights`-style download (or a documented
  volume at `/home/camlog/.cache/camlog`) so `docker run` needs no `CAMLOG_CKPT` mount. (Done in task 40: both,
  in `docs/DOCKER.md`; not run in a container here, no Docker daemon.)
- [x] Reproduction (task 05): publish the three recorded specialist checkpoints (`camera_both`, `_s1`, `_s2`;
  their sha256 values are in `tests/expected/specialist_dev.json`) as a release asset. Then set `WEIGHTS_URL` in
  `camlog/cli.py` and document the download in `docs/REPRODUCE.md`. Until then, an outsider's `make
  reproduce-small` checks only the split and the formula baseline. (Done in task 40, apart from the upload,
  which the author does when creating the v0.1.0 release; `reproduce-small` passed with the release file.)
- [ ] CI (task 07): the workflows were checked with actionlint 1.7.12 + shellcheck and `tests/test_ci.py`, but
  have never run on GitHub (no runner here). After the first push, check: the `test` matrix installs (CPU PyTorch
  2.14.1 on 3.10, 2.15.0 on 3.12), `make setup` reaches github.com for `cameralogbench`, the `docker` job is
  skipped on a docs-only push, and the run summary shows the coverage table.
- [ ] CI (task 07): switch `twine check` to `--strict` in `ci.yml` and `release.yml` once `pyproject.toml` has
  `readme = "README.md"` (today twine warns about the missing long_description).
- [ ] CI (task 07): no coverage badge yet. Codecov and similar services need a token for a private repo; once the
  repo is public, upload `coverage.xml` from the 3.12 job, or generate a badge from the run summary.
- [ ] README badges (task 07 → README task). Replace `OWNER` with the GitHub owner. Workflow badges of a private
  repo render only for people with access, so add them when the repo goes public:

  ```markdown
  [![CI](https://github.com/OWNER/camlog/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OWNER/camlog/actions/workflows/ci.yml)
  [![Release](https://github.com/OWNER/camlog/actions/workflows/release.yml/badge.svg)](https://github.com/OWNER/camlog/actions/workflows/release.yml)
  [![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)](pyproject.toml)
  [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
  [![Docker image](https://img.shields.io/badge/ghcr.io-OWNER%2Fcamlog-blue?logo=docker)](https://github.com/OWNER/camlog/pkgs/container/camlog)
  ```

  Task 11: the Python and licence badges are live in `README.md`. The CI, Release, coverage (Codecov) and Docker
  badges are in an HTML comment under them, with `OWNER`. Uncomment them and replace `OWNER` when the repo is
  public; the Codecov badge also needs the coverage upload from the CI item above. (The `git clone` lines of
  `README.md` and `CONTRIBUTING.md` name `Poker0423` since task 39.)
  Task 28 (README v2): the CI badge is now live without an owner, as a GitHub-relative route
  (`../../actions/workflows/ci.yml/badge.svg`; `scripts/check_links.py` accepts it only if the workflow file
  exists). After the first push, check on GitHub that it renders; if not, replace it with the absolute URL above.
  The Release, coverage and Docker badges were dropped from the README until they are true; use the block above.
- [ ] README (task 11): `docs/report.md` and `docs/tables/` (task 09) did not exist yet, so the README links the
  findings documents and copies its results table from `docs/stats/test.md`. Once the report exists, add a
  "Technical report" link at the top and under Documentation. If `docs/tables/` replaces `docs/stats/` as the
  source, point `tests/test_readme.py` at it.
- [ ] README (task 11): `CITATION.cff` lists the authors as `camlog contributors` (validated with
  `cffconvert --validate`, schema 1.2.0). Replace it with the author's name (and ORCID, if wanted) before the repo
  goes public, and add `repository-code` once the GitHub URL is final.
- [ ] README (task 11): `pyproject.toml` still has no `readme = "README.md"`. Adding it is not enough on its own:
  the Docker build runs `pip install -e /app` with only `pyproject.toml`, `LICENSE` and `camlog/` copied, and
  `.dockerignore` excludes `README.md`. Setuptools would then fail on the missing readme. Add `README.md` to the
  Dockerfile `COPY` and the `.dockerignore` allowlist in the same change. PyPI also does not resolve the
  README's relative image links, so use absolute raw URLs for the PyPI long description (or keep them as they
  are and accept missing images there).
- [ ] Demo (task 10): `scripts/record_demo.py` needs Playwright's Chromium. The task card asked for a
  matplotlib-rendered walkthrough as a fallback if the browser download failed; it did not fail here, so no
  fallback was written (it would have been untested code). Add one only if a target machine cannot run Chromium.
- [ ] Demo (task 10): the terminal GIF is a Pillow rendering of real `camlog predict` output
  (`scripts/record_terminal.py`), because asciinema's `agg` renderer is not on PyPI (the PyPI package named `agg`
  is unrelated). Switch to asciinema + agg if a pip-installable agg appears.
- [ ] Demo (task 10): the specialist answers 2 of the 3 shipped example clips wrongly (S-Log3 -> C-Log2, LogC3 ->
  D-Log; `docs/demo/demo_manifest.json`), both above the abstain threshold. This matches its low per-class
  accuracy on synthetic validation crops for those curves (`runs/model/camera_both/metrics.json`,
  `synth_val.camera.per_class`: S-Log3 0.18, LogC3 0.29, against 0.44 over all classes),
  and the demo says so. A better specialist would change the story of `docs/demo/SCRIPT.md`; re-record with
  `make demo-media` and re-read the script against the new manifest.
- [ ] Demo (task 10): the demo and `predict` report the formula check and the specialist side by side; the
  decision does not use the formula check (see the CLI item above about combining them).
- [ ] Demo (task 10): `camlog.measure` caches per-frame evidence by file path (`lru_cache`), so a long-running
  demo that is sent a *changed* file under the *same* path would reuse stale evidence. Gradio uploads get fresh
  paths and the demo writes video frames into a fresh temporary directory per request, so this does not happen
  in normal use; a content hash as cache key would make it impossible.
- [ ] Demo (task 10): `camlog/demo/app.py::_example_truth` matches shipped examples by file name only, so an
  upload that happens to reuse an example's file names is labelled with that example's true curve. Match on a
  content hash (stored next to the examples) instead.
- [ ] Demo (task 10): in formula-only mode (no checkpoint) the decoded previews are the least-ruled-out Log
  curves and never include `not_log`; add the inverse Rec.709 preview there as well.
- [x] Demo (task 10): `docs/demo/demo_manifest.json` records each example's decision and ruled-out count but not
  the specialist's top-3; record them in `scripts/record_demo.py` on the next re-record so the voice-over can
  name the runner-up. (Done in task 26: `examples.<name>.top3`.)

- [x] Repro audit (task 12): `sync.sh` at the repository root is a personal deploy helper (it pipes the tree to
  an SSH wrapper in the home directory and unpacks it at a fixed host path). A newcomer cannot use it and it
  hard-codes a machine path. Move it out of the repository, or into `scripts/` with the target as an argument.
  (Done in task 13: deleted; it is in the git history if the development machine still needs it.)
- [x] Repro audit (task 12): `camlog predict` without a checkpoint stops with an error, while `camlog demo`
  falls back to the formula check alone. Until the weights are published, a newcomer's `predict` therefore does
  nothing; the same fallback (or a `--formula-only` flag) would give them a working command. (Done in task 14:
  `predict --formula-only`; the error message without a checkpoint points to it. It stays an explicit flag rather
  than a silent fallback, so a script never gets a formula-only answer when it expected the specialist.)
- [ ] Repro audit (task 12): rebuilding `docs/stats/` needs the specialist predictions `preds_real_{dev,test}.jsonl`
  of the three seeds, which only `make train eval` (GPU) produces. Shipping them without label fields, as
  `camlog.results export` does for the agent runs, would let a CPU-only newcomer rebuild every table. Check first
  which fields reveal a label: besides `gold` / `accept`, each record has a `source_class` (e.g. `R-main`); the
  `probs` (one record per clip, 15 classes) carry none.

- [x] Release polish (task 13): `docs/MODEL_CARD.md` has `license: other` / `license_name: to-be-decided` as a
  placeholder. When the weights are published, set the licence, add the Hugging Face `model-index` (generated by
  `scripts/model_card.py`, not by hand) and the download line, and replace the sha256 pointer with the URL.
  (Done in task 40: `license: apache-2.0`, a Download section with URL and hashes. The `model-index` is left
  open below.)
- [ ] Model card (task 40): the weights are on GitHub, not the Hugging Face Hub, so the card has no
  `model-index` metadata. If they are ever mirrored to the Hub, generate it from `docs/stats/test.json` in
  `scripts/model_card.py` (never by hand).
- [ ] Release polish (task 13): the `other` block of the model card comes from `runs/model/*/metrics.json`, which
  is not in the repository, so CI cannot check it (`tests/test_release.py` skips it without `CAMLOG_RUNS`). Run
  `make check-docs RUNS=<runs>` after any re-evaluation of the seeds.
- [ ] Release polish (task 13): `scripts/check_links.py --external` was run once here (9 web links, all reachable)
  but is not in CI, as it needs the network. A scheduled CI job could run it weekly.
- [ ] Upstream (task 13): `docs/upstream/` holds an OpenCV 5 EXR patch + issue text and a `tools`-tier PR
  description for MediaStormBench, none submitted. Before filing, check whether a newer opencv-python-headless
  wheel ships OpenEXR again (5.0.0 and 5.1.0 do not) and rebase the patch on the then-current upstream commit.
- [ ] Legacy scripts (task 13): `scripts/legacy/*.sh` still set `HOME=/root` and source the development machine's
  venv; they are provenance, not supported entry points. Drop them once the Makefile has reproduced every run
  they made.
- [x] Hygiene allowlist (task 13): `camlog/usage_guard.py` and `camlog/summary.py` keep development-machine paths as
  overridable defaults (allowed by `scripts/check_hygiene.py`). Defaults relative to a `CAMLOG_ROOT` variable
  would remove them from the package. (Done in task 30: `summary --root` defaults to `$CAMLOG_ROOT` or the cwd;
  the usage guard has no reader, status log or caps file unless their variables are set.)

- [ ] Hiring review (task 14, `docs/review_notes.md`): the Holm adjustment covers every paired test in one
  report, so adding the Sol pairs (task 17: 6 more tests in `DEFAULT_PAIRS`) will raise every adjusted p of the
  test report. Re-read the "significant" wording in the README, `docs/findings_test.md` and the report after
  regenerating; prose must follow the `p (Holm)` column. Decide whether Opus and Sol form one family or two (one
  is the conservative default the code implements). (Done in task 17: one family of 12 in `test.json`; every
  Opus p_Holm rose, no verdict changed at 5 %; README, findings, blog, report, model card and site updated.)
- [ ] Hiring review (task 14): `camlog/cli.py` (543 lines) mixes frame I/O, inference, the formula check and
  text rendering. Move `read_inputs` / `specialist` / `analyse*` into a `camlog/predict.py` library module, leave
  argument parsing and rendering in `cli.py`, and keep `camlog.demo` importing the library part. The existing
  `tests/test_cli.py` covers the behaviour, so this is a pure refactor.
- [ ] Hiring review (task 14): no run-to-run variance for the agents (one run per arm on test). A second Opus
  run of the `expert` and `full` arms on real_dev only (84 clips x 2 orders x 2 arms, about 336 calls) would show
  whether the +0.064 tools -> expert step is larger than the run-to-run noise. It needs LLM quota, so it is the
  author's call.
- [ ] Hiring review (task 14): the sim-to-real gap (synthetic val 0.44-0.50, real test 0.17) is shown but not
  dissected. The arm ablations (`formula_both`, `exposure_both`, `camera_both`) and branch ablations
  (`camera_hist`, `camera_image`) in `runs/model/` have real_dev and synth numbers in their `metrics.json`. A
  script-generated dev-only table (tasks 09 / 15) would show which realism step closed how much of the gap.
- [ ] Hiring review (task 14): the README is 233 lines. Once `docs/report.md` exists (task 09), move "What is
  inside" and "Project structure" below the fold or into the report, so the first screen stays result, figure and
  quick start.
- [ ] Error analysis (task 16): `docs/error_analysis.md` quotes the clip id and gold label of its 12 gallery clips
  (with CC BY-NC attribution). The recorded results in `results/agent/` otherwise keep the labels out of the repo,
  so the author should decide whether quoting 12 held-out test labels is acceptable. If not, draw the gallery from
  real_dev (`--test-records agent/dev__opus_med.jsonl` plus that slice's traces) or mask the gold column.
- [ ] Error analysis (task 16): the gallery's tool arguments and the `candidate_check` funnel count come from the
  per-call traces (about 5 GB, not shipped). The other counts and the case selection come from `results/agent/`
  alone. `tests/test_error_gallery.py::test_committed_doc_matches_the_recorded_runs` skips without traces.
- [x] Sol dev run finished (447 records, 3 arms, 1 option order). `results/agent/dev__sol_med.*` re-exported
  (verify: 0 differences), README table updated, comparison in `docs/findings_dev.md` (task 02).
- [ ] Error analysis (task 16): add Sol to the error analysis (`scripts/error_gallery.py --dev-records`, whose
  help text still calls dev__sol_med partial). Sol with tools answers "undetermined" on 29 of 65 Log curve calls,
  unlike Opus (`docs/findings_dev.md`).
- [ ] Opus vs Sol (task 02): the dev comparison has one Sol option order; a second Sol order on dev (paid, Codex
  quota) would remove the order-noise caveat. Merge the Sol test-slice run (task 17) into `camlog.analysis` the
  same way (`--usage`), and quote it in `docs/findings_dev.md` / `findings_test.md`. (Merged in task 17, without
  `--usage`: the test-slice usage tables would need the nested token fields that `results/agent/` drops.)
- [ ] Agent records (task 02): `latency_s` is timed around the usage guard and the retry back-off
  (`camlog.agent_cli.run_one`), so a call that waited for a usage cap records hours. `camlog.analysis --usage`
  excludes those, but recording model time and wait time separately in the runner would be cleaner.
- [ ] Makefile (task 02): `make analysis-dev` was written but not executed in this session (`make` was not
  permitted); its two analysis commands and the figure command were run by hand with identical arguments.
- [ ] Error analysis (task 16): two fix ideas can be scored on the recorded outputs without new LLM runs (abstain
  when the answer hedges; specialist not-Log veto). Calibrate both on real_dev, then report them once on test in
  `camlog.selective` style. Ideas 3 and 5 (a not-Log candidate in `candidate_check`, a prompt with an abstention
  criterion) need new agent runs.
- [ ] Prose-number guard (task 18): `tests/test_docs_numbers.py` checks the 129 `<!-- num:key -->` markers (91
  keys) in the README, model card and findings against `docs/stats/*.json`. A few derived numbers stay unmarked
  because no stats file holds them directly, and were checked by hand once: the S-Log3 gold share (9 %), Opus +
  tools calling graded footage D-Log M (43 %), the per-curve clip counts (Kine Log3 n = 4, N-Log n = 10), the 3528
  recorded calls, the seed CI half-widths and the ranges `0.2–1.5 %` / `0.33–0.45` / `0.50–0.51`. Writing per-curve
  counts and call totals to `test.json` would let them be marked too. `docs/report.md` and `docs/tables/` (named in
  the task card) do not exist yet; the test picks up `docs/report.md` automatically when it appears (it then needs
  at least 3 markers). `docs/error_analysis.md` is generated by `scripts/error_gallery.py` and was left out. The
  new CI link-check step was not run through actionlint here (not installed).
- [ ] Calibration (task 15): one temperature (T ≈ 2.8, fitted on real_dev) fixes most of the over-confidence, but
  it is shared by all classes, so not-Log clips end up under-confident (dev: accuracy 0.96, mean confidence 0.35
  after scaling) while Log clips stay slightly over-confident (`docs/tables/calibration.md`). Worth trying on
  real_dev: vector / class-wise scaling, or a separate temperature for the not-Log logit. T is not yet stored in
  the checkpoints or used by `camlog predict`; if it is, the reject threshold of `camlog.selective` (max softmax)
  must be re-fitted on the scaled probabilities, since one T can reorder the max softmax across clips.
- [ ] Seed metadata (task 15): the `metrics.json` of all five seed runs say `seed: 0, eval_only: true`, because the
  eval-only passes of `test_final.sh` / `gpu_seeds.sh` ran the frozen copy of the repo, which overwrote the
  recorded args (fixed since task 14). The seed of each run is known only from its name and the queue scripts in
  `scripts/legacy/`. A one-off provenance file (`runs/model/<run>/provenance.json`) would make that explicit.
- [x] Seed ensemble (task 15): the headline numbers and `camlog predict` use seeds 0-2. Seeds 3 and 4 exist now;
  whether a 5-seed ensemble (or vote entropy over 5 seeds for selective prediction, see the task-01 item above)
  helps should be decided on real_dev only, and the test numbers would then need a fresh, documented re-analysis
  of the recorded test predictions (no new test evaluation is needed: `preds_real_test.jsonl` exists for all five).
  Done in task 38 for the probability-average ensemble: preregistered, one test re-analysis, criterion not met
  (docs/findings_ensemble.md); seeds 0-2 stay the headline. Vote entropy over 5 seeds for selective prediction
  is still open.
- [ ] Calibration reproduction (task 15): recomputing the clip logits on the GPU (bf16) reproduces the recorded
  answers exactly on real_dev, reencode and real_chart except 1 real_chart clip of seed 2, and differs on 0-2 of
  the 600 synth_scene clips per seed (near-ties under bf16). The calibration uses the recomputed logits, so this
  does not affect it, but it bounds how exactly a GPU re-evaluation reproduces `preds_*.jsonl`.
- [ ] Codec augmentation (task 21): every JPEG / H.264 level costs the specialist accuracy on real_dev and
  synth_scene (`docs/findings_robustness.md`), and the renderer has no codec. Train a variant with random JPEG /
  H.264 round trips of the renders (dev-only evaluation, e.g. a `codec` realism arm) and rerun
  `scripts/robustness.py`. First isolate which part of the codec matters (4:4:4 vs 4:2:0 chroma, full vs limited
  range, quality), which is a CPU-cheap sweep with `camlog.degrade`.
- [ ] Robustness follow-ups (task 21): combined degradations (grade + resize + re-encode), noise in scene light
  before the curve instead of in code values, and the same sweep for the formula baseline and the branch ablations
  (`camera_hist`, `camera_image`) to see which branch makes the specialist codec-sensitive. Seeds 1 and 3 are the
  most fragile under noise and compression; worth checking if that persists in a 5-seed ensemble.
- [ ] Robustness reproduction (task 21): the clean condition of `scripts/robustness.py evaluate` reproduces 3836 of
  3840 recorded clip answers; the 4 differences are synth_scene near-ties under bf16, like the calibration item
  above.
- [x] Report (task 09): `docs/report.pdf` was not built (no pandoc, no TeX). Done in task 24 without either:
  `make report-pdf` (markdown-it-py + Playwright's Chromium, `scripts/build_report_pdf.py`).
- [ ] Report PDF (task 24): the PDF is not byte-reproducible (Chromium writes creation dates and its own font
  subsets) and its look depends on the installed serif fonts: the committed file used DejaVu Serif, the only serif
  font on the build machine; `docs/report.css` prefers Latin Modern / TeX Gyre Termes / Times when present. Neither
  CI nor the Docker image builds it (no Chromium there); a CI check that the PDF is not older than report.md would
  need one. Rebuild with `make report-pdf` after any change to `docs/report.md`.
- [ ] Report (task 24): the main text is about 4700 words (Table 1 included), below the card's ~6000 target; the
  detail sits in Appendices A-E. If a reviewer wants more in the main text, the paired-test table (Table A1) is
  the first candidate to move back.
- [ ] Report (task 09): GPT-6.2 Sol's test-slice run (`runs/test/test__sol_med.jsonl`) was still in progress, so the
  report compares Opus and Sol on dev only. Once it is complete and analysed, add a test-slice Sol row
  (`make analysis` + `make report`) and update Sections 5, 6.6 and 8. (Done in task 17 for `full` / `expert`;
  Table 1 rows, Section 6.5, Appendix D.1 / Table D5.)
- [ ] Report (task 09): the specialist's CPU inference latency is not benchmarked (the report says so). A small
  timing script over `camlog predict` on the demo examples would give a number for the cost comparison.
- [ ] Specialist v2 (task 22, see `docs/findings_v2_dev.md`): each variant is one seed, and real_dev cannot
  separate a training change from seed noise. Untried follow-ups: the codec change at the delivery's own scale
  (render at full resolution, encode, then area-resize, instead of encoding at 384x216), a lower codec
  probability (0.1-0.25), each change with 2-3 seeds, and evaluating a variant as a 5-seed ensemble, which is how
  the CLI ships v1.
- [ ] `scripts/robustness.py evaluate` (task 22): clean v2 runs reproduce their recorded `preds_*.jsonl` on all but
  0-1 clips per set (bf16 near-ties, the same effect as the robustness and calibration items above).
- [x] Specialist v2 part 2 (task 23, see `docs/findings_v2.md`): the preregistration selected no config, so no v2
  seeds were trained and no test evaluation ran. The task card limited part 2 to recording that, so
  `docs/report.md` (ablation/results section) and `docs/MODEL_CARD.md` do not yet mention the v2 round; a one-line
  note there ("a v2 data round was tried and did not beat v1 on dev", linking `findings_v2_dev.md`) would close it.
  The report now has it (Appendix B.1, task 24); the model card still does not. (Done in task 27: one sentence
  under "Training procedure" in `docs/MODEL_CARD.md`.)

- [ ] Project page (task 25): `.github/workflows/pages.yml` passes actionlint 1.7.12 and `tests/test_ci.py` /
  `tests/test_site.py`, and its assembly step was replayed locally (copy of `docs/`, `--repo-url` rebuild,
  screenshots without broken links), but it has never run on GitHub. When the repo is public: Settings -> Pages ->
  Source "GitHub Actions", run the workflow, and check the page URL. Its Markdown links use `blob/main`; change
  `links()` in `scripts/build_site.py` if the default branch is renamed.
- [ ] Project page (task 25): the committed page links "Code" to `../../README.md` and its camlog BibTeX entry has
  no `url` (only the Pages build, with `--repo-url`, adds both). The author is `camlog contributors` from
  `CITATION.cff` (see the README item above); the page follows once `CITATION.cff` is updated and rebuilt.
- [ ] Project page (task 25): `scripts/build_site.py` imports `resolve` from `tests/test_docs_numbers.py` (one
  resolver for the prose docs and the page), so the Pages workflow installs pytest as well as PyYAML. Move
  `resolve` into a small shared module if another script needs it.
- [x] Project page (task 25): at 390 px the headline figure (`docs/figures/accuracy_ci.svg`, made for the report)
  has small text; it opens full size on tap. A narrow variant would need a change in `camlog.figures`. (Done in
  task 29: the page draws its own responsive charts from `data.json` and no longer embeds the figure.)

- [x] Review round 2 (task 27, `docs/review_round2.md` #10): the CLI's `auto` abstain threshold belongs to the
  3-seed ensemble (`docs/stats/selective_test.json` `runs`); the output now says so, but a single `--ckpt` still
  abstains less often than the 80 % target. When the weights are published, store per-ensemble thresholds with
  them (checkpoint sha256 list + threshold, e.g. in a small `thresholds.json` next to the weights) and apply
  `auto` only when the loaded checkpoints match; otherwise fall back to "never abstain" with a note. (Done in
  task 40: `camlog/weights.json` holds the threshold and the sorted sha256 list; tests cover both paths.)
- [ ] Review round 2 (#24): the majority reference row of Table 1 picks the most frequent curve from the *test*
  labels (D-Log); on dev the same rule picks RED Log3G10. Add a dev-chosen reference row (always the dev
  majority curve, scored on test) in `scripts/make_report_tables.py` (`majority_baseline`), or state the choice in
  the table caption. It only makes the reference harder to beat, so no claim changes.
- [ ] Review round 2 (#25): not-Log recall (58 test clips, 19 dev clips) uses a percentile bootstrap whose upper
  bound sits at 1.000. Report a Wilson interval for proportions near 0 or 1 in `camlog.analysis.render` (the model
  card already has `wilson()` in `scripts/model_card.py`; move it into `camlog.analysis` and reuse it).
- [ ] Review round 2 (#26): the tables targets read `RUNS/test/test__formula.jsonl` and
  `RUNS/model/<seed>/preds_real_*.jsonl` from the same `RUNS` they write to. Add input variables
  (`FORMULA_TEST=`, `SPECIALIST_RUNS=`) to `analysis` / `figures` so recorded inputs can stay read-only elsewhere.
- [ ] Review round 2 (#27): `camlog train --help` prints `usage: camlog ...` (pass `prog="camlog train"` from the
  alias, or `prog` into each module `main`); `camlog demo` lets gradio print its `share=True` hint, which
  contradicts docs/cli.md (pass `quiet=True` and print the local URL ourselves, or document it);
  `scripts/model_card.py` raises `FileNotFoundError` when `RUNS/model/<seed>/` exists without `metrics.json` (skip
  the per-seed block with a message, as when `RUNS/model` is absent).
- [ ] Review round 2 (#28): `camlog.calibration.check_not_test` refuses a set by name only; `real=.../real.jsonl`
  (all real clips, test included) passes and gets an ECE in `report`. Refuse any annotations file that shares a
  clip id with `splits/real_test.jsonl`. Also `analysis.pred_bias` / `expert_vs_specialist` divide by zero when a
  restricted run has no Log calls (`--only-clips` with negatives only); return None there.
- [ ] Review round 2: README's `git clone` line had an `OWNER` placeholder (filled in with `Poker0423` in task 39;
  it works once the repository is public). `scripts/record_demo.py` still shows
  `pip install 'camlog[model,demo]'` on screen in the recorded video; change the text on the next re-record
  (`make demo-media`), now that the docs say `pip install -e '.[model,demo]'`. (The video part is done in
  task 26: the end card shows `pip install -e '.[model,demo]'`.)
- [ ] README v2 (task 28): `camlog.figures` draws the chance line at 1/16 ("chance (1/16)"), while
  `docs/tables/report_main.md` lists a uniform guess over the 17 options (0.059). The README now names both; pick
  one definition and use it in the figure, the report table and the docs.
- [ ] README v2 (task 28): the README's Opus vs Sol table is the dev slice only. When Sol's test-slice run
  (`runs/test/test__sol_med.jsonl`) is analysed (see the report item above), add its rows to the README results
  table (rows named like `opus:expert` in backticks are already checked against `docs/stats/test.md` by
  `tests/test_readme.py`) and drop the "not analysed yet" notes in the README. (Done in task 17.)
- [ ] README v2 (task 28): the project-page link points at `docs/site/index.html`, which GitHub shows as source.
  Once the Pages URL exists, link the published page in the README's link bar instead.
- [ ] Interactive page (task 29): `tests/test_site.py::test_page_links_resolve_and_load_nothing_from_the_network`
  rejects every absolute URL, plain outbound `<a href>` links included, so the page cannot link the CameraLogBench
  paper on arXiv (it points to its own BibTeX block instead). If outbound links are wanted, restrict that test to
  resources that load (`src`, stylesheets) and keep it strict for those.
- [ ] Interactive page (task 29): the GPT-6.2 Sol rows exist only for the dev slice; once
  `runs/test/test__sol_med.jsonl` is analysed into `docs/stats/test.json` (see the README v2 item), rerunning
  `python scripts/build_site.py` adds Sol to the test view with no page change (the explorer already handles it).
  (Done in task 17; the template's intro sentence and a fifth finding were updated as well.)
- [ ] Interactive page (task 29): the trace excerpts (`docs/stats/site_traces.json`) can be regenerated only where
  the recorded traces are (`runs/test/traces_opus_med`, not shipped); elsewhere `scripts/site_extras.py` keeps the
  committed file. Only `site_curves.json` has a `--check`. The risk-coverage curves of the margin, seed-agreement
  and mutual-information scores have no bootstrap band in `docs/stats/selective_test.json` (only max softmax
  does), so the page draws those without one.
- [ ] Public release (task 30): the repository is prepared but nothing is published. The maintainer's steps
  (placeholders in `CODE_OF_CONDUCT.md` / `CITATION.cff` / `OWNER`, review list, the history-scan findings, Pages,
  tag, release notes, settings) are in `docs/RELEASE_CHECKLIST.md`. Machine-specific agent runs from this checkout
  now need `CAMLOG_USAGE_PY` etc. set (`docs/dev/README.md`).
- [x] Sol on test (task 17 -> task 37): the `view` arm finished on 2026-12-11 and is scored; the 15-test family,
  `results/agent/test__sol_med.*` (re-exported, round trip verified) and the prose are updated (task 37).
- [x] Demo media (task 37): `docs/demo/demo.mp4` / `demo.gif` filmed the project page as it was before Sol's
  `view` arm was merged (no Sol frames-only row, "only `full` and `expert` finished"). Re-recorded with
  `make demo-media` after `make site` (task 37, fix round 1). The closing caption no longer calls Opus + specialist
  "the best system" (Sol frames-only has the higher point estimate); shot times are unchanged, so
  `docs/demo/SCRIPT.md` keeps its times.
- [ ] Sol on test (task 17): the error analysis (`scripts/error_gallery.py`, `docs/error_analysis.md`) and the
  selective-prediction comparison (`camlog.selective --agent`) still read the Opus test records only; Sol's
  test traces are in `runs/test/traces_sol_med/`. Sol's unselective `undetermined` with tools (0.449 of Log clips)
  is the obvious case to dissect.
- [x] Demo refresh (task 26): the video now quotes test-slice numbers (`docs/demo/demo_manifest.json`, `numbers`
  per shot), and `tests/test_demo_media.py` fails when they drift from `docs/stats/`. When Sol's `view` arm is
  analysed (item above), the Holm p-values move but the quoted accuracies should not; if any quoted value
  changes, rebuild the site, then `make demo-media`, and update the times in `docs/demo/SCRIPT.md` from the new
  manifest. (Done in task 37: the quoted accuracies did not move; the media were re-recorded for the page.)
- [ ] Demo refresh (task 26): the project page's charts show some CIs 0.001 off the tables (bars: Sol `expert`
  [0.174, 0.276] against 0.275 in `docs/stats/test.json` and the table; pairs: Opus expert - seed 0 upper bound
  +0.107 against +0.108). Double rounding: `data.json` stores 4 decimals (0.27547 -> 0.2755, 0.10755 ->
  0.1075) and `app.js` then applies `toFixed(3)`. The video's captions quote the stats directly, but the page
  should round once (store full precision, or 3 decimals).
- [ ] Demo refresh (task 26): the paired chart on the page shows Sol expert - Opus expert = -0.007 (Opus with both
  option orders), while the README, the video and SCRIPT.md quote the identical-prompt comparison +0.011
  (`docs/stats/test_r0.json`). Both are correct; label the chart row so viewers do not read them as a
  contradiction.
- [ ] Ensemble log paths (task 38): `python -m camlog.ensemble test` records its command line verbatim, so an
  absolute `--runs` path lands in `docs/stats/ensemble_test.json`. The repository copy was shortened by hand to
  `runs` (noted in its `log.command_note`). A future preregistered command should log paths relative to the
  repository or the runs directory.
- [ ] Publish audit (task 39): the decisions left to the author are in `docs/PUBLISH_READINESS.md` (section 4):
  the Code of Conduct contact (must, before going public), the CITATION name, the weights (licence, release
  asset, `WEIGHTS_URL`), the history, Pages, open Dependabot PRs (not checked: no GitHub access in the loop) and
  v0.1.0. (Update, task 40: the contact and the weights are decided and done in the repository; uploading the
  four asset files to the release is the author's step, `docs/HANDOFF.md`.)
- [ ] Publish audit (task 39): `scripts/check_hygiene.py` spells out the internal names it looks for (one of them
  is another local project's name), so the gate itself names them. Reading the list from an environment variable
  or a file outside the repository would avoid that, at the cost of a weaker default check in CI.
- [ ] Weights (task 40): `docs/demo/demo_manifest.json` and the recorded demo media show the threshold source
  text of the old CLI ("docs/stats/selective_test.json: ..."); the threshold value is the same, and the
  recording used the 3-seed ensemble, so it would still abstain the same way. Re-record (`make demo-media`)
  only if the media are refreshed for another reason.
- [ ] Weights (task 40): `camlog fetch-weights` has no resume or progress bar (three 47 MB files); an
  interrupted download starts over. Add a progress line on a TTY if users ask for it.
