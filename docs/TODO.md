# TODO

Out-of-scope findings noted by task sessions (fix in a dedicated task).

- [ ] `tests/test_core.py::test_renderer_lut_matches_formula` is flaky (about 1 % of runs): it draws
  `torch.rand` without a seed, and samples landing on Nikon N-Log's segment knee (linear ≈ 0.328) exceed the
  0.01 code-value tolerance (worst seen: 0.051 in 200 seeds). Same rate before and after task 00_lint_baseline.
  Options: seed the test and add a dense LUT knot at each curve's breakpoint (`camlog/synth/render.py`), or
  quantify the knee error explicitly. Do not just loosen the tolerance. Task 08 quantified it with
  `scripts/lut_error.py` (`runs/analysis/lut_error.json`, 20 M-point grid). The worst error is 0.070 code values
  at the N-Log knee and 2.07 at N-Log's cube-root point (linear ≈ -0.0075, reached only by noise below black). Both
  are under the 4.01-code-value 8-bit step.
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
- [ ] CLI (task 03): when the weights are published, set `WEIGHTS_URL` in `camlog/cli.py` and ship the
  calibrated abstain threshold with them (e.g. in the checkpoint dict). An installed wheel has no `docs/`, so
  `--abstain-threshold auto` currently never abstains outside a repo checkout.
- [ ] CLI (task 03): `predict` reports the formula check next to the specialist ranking but does not combine them
  (e.g. by zeroing ruled-out curves and renormalising). Whether that helps should be measured on real_dev first.
- [ ] `camlog.train --eval-only` still loads its checkpoint with `torch.load(weights_only=False)`; since task 03,
  `camlog.model.load_checkpoint` uses `weights_only=True`, and the train path could do the same.
- [ ] Reproduction (task 05): `camlog predict` runs the specialist in float32 on the CPU, but the evaluated
  numbers come from bfloat16 autocast. On real_dev, float32 changes 4 of 84 answers of `camera_both_s1` (Log acc
  0.138 vs 0.185), while CPU bf16 autocast reproduces all recorded answers (`docs/REPRODUCE.md`). Consider bf16
  autocast in `cli.specialist`, but measure the CLI tests and speed first.
- [ ] `camlog.train --eval-only` rewrites `metrics.json` from scratch: `args` then shows the eval-only defaults
  (e.g. `seed: 0` for `camera_both_s1` / `_s2`) and the training `curve` is emptied. Keep the training args and
  curve when re-evaluating. The real seeds (0, 1, 2) are in `scripts/train_s3.sh` and the Makefile.
- [ ] `camlog.summary` hard-codes `/mnt/qiankun/camlog` as its root; give it `--root` and add it to
  `make report-tables` (dev-slice tables).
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
- [ ] Docker: once the weights are published, consider a `camlog fetch-weights`-style download (or a documented
  volume at `/home/camlog/.cache/camlog`) so `docker run` needs no `CAMLOG_CKPT` mount.
- [ ] Reproduction (task 05): publish the three recorded specialist checkpoints (`camera_both`, `_s1`, `_s2`;
  their sha256 values are in `tests/expected/specialist_dev.json`) as a release asset. Then set `WEIGHTS_URL` in
  `camlog/cli.py` and document the download in `docs/REPRODUCE.md`. Until then, an outsider's `make
  reproduce-small` checks only the split and the formula baseline.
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
- [ ] Demo (task 10): `docs/demo/demo_manifest.json` records each example's decision and ruled-out count but not
  the specialist's top-3; record them in `scripts/record_demo.py` on the next re-record so the voice-over can
  name the runner-up.

