# TODO

Out-of-scope findings noted by task sessions (fix in a dedicated task).

- [ ] `tests/test_core.py::test_renderer_lut_matches_formula` is flaky (about 1 % of runs): it draws
  `torch.rand` without a seed, and samples landing on Nikon N-Log's segment knee (linear ≈ 0.328) exceed the
  0.01 code-value tolerance (worst seen: 0.051 in 200 seeds). Same rate before and after task 00_lint_baseline.
  Options: seed the test and add a dense LUT knot at each curve's breakpoint (`camlog/synth/render.py`), or
  quantify the knee error explicitly. Do not just loosen the tolerance.
- [ ] `torch` (and `cameralogbench`) are imported by `camlog.synth`, `camlog.train` and the tests but are not
  declared in `pyproject.toml` dependencies.
- [ ] `matplotlib` is imported by `camlog.figures` and by the figure step of `camlog.selective` (lazy import, so
  the tests do not need it) but is not declared in `pyproject.toml`; add an optional `plots` group.
- [ ] Selective prediction (task 01): the specialist has only 3 seeds, so vote entropy takes three values and the
  80 % / 90 % reject thresholds collapse to the same level. More seeds would give a usable disagreement score.
  The dev-calibrated max-softmax threshold under-covers on test (0.72 vs 0.80 target, see
  `docs/findings_selective.md`); a larger calibration split would tighten it.
