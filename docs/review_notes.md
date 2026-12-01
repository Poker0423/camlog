# Hiring-manager review (task 14)

The whole repository read twice on 2026-12-01: once as a hiring manager for an **ML research** role (is the
science sound and honestly reported?), once as one for an **ML engineering** role (could I run, trust and
maintain this?). The fixes made in this session are marked **fixed**. Items that a queued task already covers
name that task, and the rest are in [TODO.md](TODO.md) with next steps.

## First impression in 30 seconds

- **Research reader.** The README says what the problem is, who has it, and the answer, with CIs, in the first
  screen. "Best system right on fewer than a quarter of Log clips" in plain words reads as honest, not weak. The
  first doubt: four headline claims rest on nine paired tests on the same 265 clips, and before this session
  none of them was corrected for multiple comparisons. One claim (the specialist helps on top of the measurement
  tools, p = 0.027) did not survive the correction.
- **Engineering reader.** There is a Makefile, Docker, CI, a model card, a demo GIF and a three-line quick start.
  Then the quick start's main command, `camlog predict ... --ckpt camera_both.pt`, cannot work for an outsider:
  the weights are not published. Before this session it stopped with an error, so the first thing a visitor ran
  would have failed.

## Five strengths

1. **Evaluation discipline.** Real footage is split into dev (84 clips) and test (323 clips) slices with a seed.
   Every choice was made on dev, and test was run once. Statistics are clip-level paired bootstraps, because
   option-order rotations share frames (`camlog/analysis.py`, [architecture](architecture.md#clip-level-paired-bootstrap)).
2. **Negative results are reported plainly.** Opus never abstains (0 of 530 probe calls per arm). The
   specialist's reject option barely beats chance on the probe with renormalisation. The dev-calibrated
   threshold under-covers on test. The demo shows the specialist getting its own example wrong.
3. **The numbers are reproducible and tied to code.** Rerunning `python -m camlog.analysis` on the recorded runs
   rebuilt `docs/stats/test.{md,json}` byte for byte (checked in this session, before the Holm column was added).
   The README and model-card numbers are checked against those files by `tests/test_readme.py` and
   `tests/test_release.py`. `make reproduce-small` checks a fresh split and the baseline against
   `tests/expected/`.
4. **A careful agent harness.** Each question gets its own MCP server. Tool outputs carry no paths (a path would
   name the clip and lead to the labels). The shipped agent results have the labels removed and the
   label-revealing parts encrypted. The official runner, prompts and scorer are reused, not reimplemented.
5. **Engineering hygiene at a small size.** A CPU-only default suite with no data (now 315 passing tests in about 20-30 s,
   90.3 % line coverage), ruff, CI on 3.10 and 3.12, a non-root Docker image, a generated model card, a
   no-LLM CLI and a demo.

## The ten most important weaknesses, ranked by impact / effort

Impact: H = changes a reader's verdict, M = noticed by a careful reader, L = polish. Effort: S = hours,
M = a session, L = needs new runs, money or an author decision.

| # | weakness | who notices | impact | effort | status |
|---|---|---|---|---|---|
| 1 | No multiple-comparison correction over the 9 paired tests; "the specialist as a tool helps most" leaned on p = 0.027 | research | H | S | **fixed** |
| 2 | `camlog predict` was unusable without the unpublished weights (error, no fallback), though it is the quick start's main command | engineering | H | S | **fixed** (`--formula-only`); publishing is for the author |
| 3 | Stale or inconsistent statements: a p-value quoted as 0.001 for 0.0016, the architecture doc calling a deterministic test "flaky" and still listing fixed items | both | M | S | **fixed**; a test that guards it is task 18 |
| 4 | `train --eval-only` overwrote the training provenance in `metrics.json` (args, loss curve), loaded the checkpoint with `weights_only=False`, and built the net from `--branches` instead of the checkpoint | engineering | M | S | **fixed** |
| 5 | No single technical report: the story is spread over the README, two findings files and the stats tables, and there is no related-work section | research | H | M | task 09 |
| 6 | The sim-to-real gap is shown but not dissected: synthetic val 0.44-0.50 against real 0.17, and the arm and branch ablations sit in `runs/model/` without a table | research | H | M | tasks 09 and 15 |
| 7 | Seed variance is close to the effect sizes (seeds 0.158 / 0.166 / 0.185) and there are only 3 seeds | research | M | M | task 15 (5 seeds) |
| 8 | Only one LLM on test, one run per arm, one effort level; no cross-vendor or run-to-run variance | research | H | L | task 17 (Sol on test); repeats need LLM budget |
| 9 | `pip install` alone is not a working install: `cameralogbench` is undeclared, the weights are unpublished, and CI and Docker have never run on GitHub | engineering | H | L | author decision ([TODO](TODO.md)) |
| 10 | No qualitative error analysis: what the agent measured before it answered S-Log3, and why it overrode a correct specialist | research | M | M | task 16 |

Not in the top ten, but noted: `camlog/cli.py` (543 lines) mixes frame I/O, inference and text rendering
and could be split into `camlog/predict.py` plus a thin CLI. `predict` shows the formula check beside the
specialist without combining them, and runs in float32 where the evaluations used bf16. The README is long
(about 230 lines), but its first screen is right. All three are in [TODO.md](TODO.md).

## What changed in this session

- **Holm-Bonferroni adjustment** (weakness 1). `camlog.analysis.holm` adjusts the p-values of every paired test
  in a report, and `docs/stats/test.md` gained a `p (Holm)` column. It was regenerated from the recorded runs,
  and every other number is unchanged (the JSON matches the previous file once `p_holm` is removed). The
  paired-difference figure now marks significance by the adjusted p, and the model card shows it too. Two raw-p
  "significant" results do not survive the adjustment: tools → tools + specialist (+0.064, p = 0.027,
  p_Holm = 0.081) and specialist seeds − Opus frames-only (+0.066, p = 0.020, p_Holm = 0.079). The README
  headline, [findings_test.md](findings_test.md) and the architecture doc now say so. The other headline
  differences hold (for example frames-only → tools + specialist +0.126, p_Holm = 0.0009).
- **`camlog predict --formula-only`** (weakness 2). It runs the formula check with no checkpoint and no PyTorch,
  and always answers `undetermined` together with the curves that are ruled out and those that are not
  excluded. Without a checkpoint, the error message now points to it. The README quick start and
  [cli.md](cli.md) were updated, and three tests were added (schema, partition of the curves, flag conflicts).
- **Stale numbers and statements** (weakness 3) in [findings_test.md](findings_test.md) and
  [architecture.md](architecture.md).
- **`train --eval-only`** (weakness 4). It now uses `load_checkpoint` (`weights_only=True`, branches from the
  checkpoint) and merges into an existing `metrics.json`, recording its own arguments under `eval_args`. A test
  covers the merge and the `--branches` mismatch.

## Verification

- `ruff check camlog tests scripts` is clean. `pytest -q` (default CPU suite) passes.
- `docs/stats/test.{md,json}` were regenerated with
  `python -m camlog.analysis --split test --agent runs/test/test__opus_med.jsonl --formula runs/test/test__formula.jsonl --specialist runs/model/camera_both{,_s1,_s2}`.
  No test-slice model or agent was rerun; only recorded predictions were read. `scripts/model_card.py --check`
  and `scripts/check_links.py` pass.
