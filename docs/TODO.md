# TODO

Out-of-scope findings noted by task sessions (fix in a dedicated task).

- [ ] `tests/test_core.py::test_renderer_lut_matches_formula` is flaky (about 1 % of runs): it draws
  `torch.rand` without a seed, and samples landing on Nikon N-Log's segment knee (linear ≈ 0.328) exceed the
  0.01 code-value tolerance (worst seen: 0.051 in 200 seeds). Same rate before and after task 00_lint_baseline.
  Options: seed the test and add a dense LUT knot at each curve's breakpoint (`camlog/synth/render.py`), or
  quantify the knee error explicitly. Do not just loosen the tolerance.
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
- [ ] Docker (task 06): the image has never been built here (no Docker daemon); task 07's CI must build it and
  run `docker run --rm camlog --help` and `camlog curves`. `tests/test_docker.py` checks only the static
  consistency (COPY paths, `.dockerignore`, pins, extras, `BENCH_REF`).
- [ ] Docker (task 06 → task 10): once the demo exists, build with `CAMLOG_EXTRAS=model,demo` (make it the
  `Dockerfile` default), `EXPOSE` the demo port, and add the `docker run -p` line to `docs/DOCKER.md`.
- [ ] Docker: once the weights are published, consider a `camlog fetch-weights`-style download (or a documented
  volume at `/home/camlog/.cache/camlog`) so `docker run` needs no `CAMLOG_CKPT` mount.
- [ ] Reproduction (task 05): publish the three recorded specialist checkpoints (`camera_both`, `_s1`, `_s2`;
  their sha256 values are in `tests/expected/specialist_dev.json`) as a release asset. Then set `WEIGHTS_URL` in
  `camlog/cli.py` and document the download in `docs/REPRODUCE.md`. Until then, an outsider's `make
  reproduce-small` checks only the split and the formula baseline.
