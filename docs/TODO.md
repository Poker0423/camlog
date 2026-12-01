# TODO

Out-of-scope findings noted by task sessions (fix in a dedicated task).

- [ ] Renderer LUT at segment knees (task 04 made the test deterministic and quantified the error): Nikon
  N-Log's formula jumps by 0.23 code values at linear 0.328, and the lookup table interpolates across that jump
  over one table cell, so the rendered code is off by up to 0.07 code values within about 1e-3 of the knee
  (`tests/test_render.py::test_lut_error_at_a_segment_knee_is_bounded_by_the_formulas_own_jump`). That is
  below 0.02 of an 8-bit step, but a dense LUT knot on each side of every breakpoint in
  `camlog/synth/render.py` would remove it.
- [ ] `cameralogbench` is imported everywhere (measure, synth, the CLI) but is not declared in `pyproject.toml`
  (it is not on PyPI; declare it as a git/path dependency or vendor the formulas), so `pip install camlog`
  alone does not yet give a working CLI. Task 03 declared `torch`/`torchvision` as the optional `model` group;
  the tests still need them, so the `dev` group (or CI) should pull in `model` too.
- [ ] `matplotlib` is imported by `camlog.figures` and by the figure step of `camlog.selective` (lazy import, so
  the tests do not need it) but is not declared in `pyproject.toml`; add an optional `plots` group.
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
- [ ] `camlog.train` hard-codes `torch.autocast("cuda", ...)` in `eval_synth`, `predict_items` and the training
  step. Since task 04 a `--device` flag selects the device (the tests run two steps on the CPU), but on a machine
  without CUDA autocast only warns and disables itself; derive the autocast device type from `device` instead.
- [ ] Test coverage gaps after task 04 (default CPU suite at 90 % line coverage): `camlog.synth.sources` `fetch`
  (network download) and `crops` (multiprocessing pool over a directory of HDRIs) are untested, only their
  pure helpers `_view` / `_crops_one` are; `camlog/__main__.py` is untested.
- [ ] Dev loop (outside this repo): the task-card front-matter parser does `v.strip().strip('"')`, which also
  removes the closing quote of a `check:` command ending in `"` (task 04's `... -m "not data and not gpu"`), so
  the gate ran an unterminated string and `/bin/sh` failed before pytest started. The intended command passes on
  the task-04 branch (228 passed, 90.05 % coverage, fail-under 70). Fix in the loop: strip quotes only when they
  wrap the whole value, or write the card's marker filter in single quotes. Since `addopts` already applies
  `-m 'not data and not gpu'`, the filter can also just be left out.
  Done in the task-04 fix round 2 as a workaround: the `check:` lines of `devloop/tasks/04_tests.md` and
  `07_ci.md` (07 also ended in `"`) now use single quotes for the outer quoting. The commands are unchanged
  otherwise, and both pass through `parse_card` + `/bin/sh` (04: 228 passed, 90.05 %; 07: `ok`). The running
  loop parsed card 04 when the task started, so this run's gate rounds still see the broken string. The parser
  itself (`devloop.py`, not edited) still needs the real fix.
