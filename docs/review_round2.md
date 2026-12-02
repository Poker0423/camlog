# Independent review, round 2 (task 27)

Three outside readers, none of whom had seen the repository, on 2026-12-02: (1) a workshop referee reading
[report.md](report.md), (2) a senior ML engineer reviewing the code, (3) a new user following the README and
[REPRODUCE.md](REPRODUCE.md) word for word in a scratch clone (fresh venv, CPU PyTorch, no dataset; then the
small-data path with a local copy of CameraLogBench). This round does not repeat [review_notes.md](review_notes.md)
(round 1, task 14). Items already listed there or in [TODO.md](TODO.md) come up only where this round found
something new.

Severity: **H** = changes a reader's verdict, silently gives wrong numbers, or breaks a documented command.
**M** = a careful reader notices. **L** = polish. Status: **fixed** in this session, or **TODO** (next steps in
[TODO.md](TODO.md)).

## Verdict in one paragraph

The science holds up. Re-running every statistic from the recorded predictions with the fixed code reproduces
`docs/stats/{test,dev,dev_r0,selective_test}.{md,json}` byte for byte. An independent sign-flip permutation test
reaches the same verdict as the reported bootstrap on all nine test-slice comparisons, before and after Holm. What
this round found is mostly in how things are worded and how robust the tooling is, not in the numbers:

- one protocol sentence was not true (seeds 3 and 4 *were* run on the test slice);
- two threats to validity were missing;
- two analysis-code paths would have scored a resumed or split run wrongly (the recorded runs are not affected);
- the first two Quick start lines failed when copied literally.

## Ranked findings

| # | pass | finding | sev. | status |
|---|---|---|---|---|
| 1 | code | `camlog.analysis` scored every record, so a resumed run that retried a failed call counted the question twice (once as wrong) | H | **fixed** |
| 2 | code | `camlog.analysis --agent a.jsonl b.jsonl`: a system that appears in both files kept only the last file's calls (`dict.update`) | H | **fixed** |
| 3 | referee | Section 3 said all later studies use dev and synthetic sets only, but seeds 3 and 4 were evaluated on the test slice when trained (17 h after the headline; nothing selected on them) | H | **fixed** |
| 4 | new user | Quick start: `python -m venv` fails where only `python3` exists; `git clone .../OWNER/...` is a placeholder | H | **fixed** (venv) / TODO (OWNER, at publication) |
| 5 | referee | "Holm correction over all reported comparisons": the two effort tests of Table D3 are reported unadjusted | M | **fixed** |
| 6 | referee | "The specialist as a tool helps most" (contributions, conclusion, headline, blog) reads as a ranking over tools alone, which is not significant after Holm; the blog had no qualifier | M | **fixed** |
| 7 | referee | The paired p-values come from inverting a bootstrap CI, an approximation, and two raw p sit near 0.02-0.03 | M | **fixed** (sign-flip check) |
| 8 | referee | Missing threat: the split is by clip, not by shoot or body, so dev-tuned choices may transfer to test more easily than to new footage | M | **fixed** (Section 8) |
| 9 | referee | Missing threat: served closed models (weights can change, possible contamination with the public benchmark) | M | **fixed** (Section 8) |
| 10 | code | `camlog predict`'s `auto` abstain threshold was calibrated on the 3-seed ensemble but is applied to whatever is passed (one checkpoint by default), and the output did not say so | M | **fixed** (output and docs name the ensemble) / TODO (ship per-ensemble threshold) |
| 11 | code | `remove_class` divides 0/0 when a seed stored all its rounded mass on the removed class: NaN confidence never abstains, and argmax can return the removed class | M | **fixed** |
| 12 | code | `--specialist v1/camera_both v2/camera_both`: runs keyed by base name, so both "seeds" read v2 | M | **fixed** (refused) |
| 13 | new user | `download_data.py --verify-only` needs the network; a Hub 429 ended in a 40-line traceback; `--offline` was undocumented | M | **fixed** |
| 14 | new user | REPRODUCE said `make data-bench` is enough "for reproduce-small and the tables"; the tables also need `make baseline` and the specialist predictions | M | **fixed** |
| 15 | new user | `cli.md` and error messages said `pip install 'camlog[model]'`; camlog is not on PyPI (and the name could be squatted) | M | **fixed** (`pip install -e '.[...]'`) |
| 16 | new user | The Quick start's `--formula-only` example (an S-Log3 clip) rules nothing out, so it looks like it does nothing | M | **fixed** (graded example) |
| 17 | new user | Stated times were stale or inconsistent: `make test` "about 15 s" (now about 25-30 s), reproduce-small "< 15 min" in the Makefile vs 32 s in the docs, and slower unpinned on many-core machines | M | **fixed** |
| 18 | code | Frames smaller than 32 px crashed `predict` with an `IndexError` traceback; a directory was reported as "no such file" | L | **fixed** |
| 19 | code | Module aliases (`camlog train`) and `python -m camlog.calibration report` crashed with `ModuleNotFoundError` without PyTorch; the calibration report is numpy-only by design | L | **fixed** (`camlog/classes.py`, `CLIError`) |
| 20 | code | `camlog.train` divided the logged loss by 500 even for a final partial window | L | **fixed** |
| 21 | code | `camlog.results restore` with the wrong annotations printed a traceback instead of its own message | L | **fixed** |
| 22 | new user | `make split` / `report-tables` printed "reproduce-small: PASS (not checked: formula, specialist)" although reproduce-small never ran | L | **fixed** |
| 23 | referee | Related work had only classical single-image CRF estimation, no learned one | L | **fixed** (Liu et al., CVPR 2020, checked on CVF Open Access) |
| 24 | referee | Majority reference row picks the most frequent curve using test labels (D-Log); on dev the same rule picks RED Log3G10 (`docs/stats/report_reference.json`). This only makes the reference harder to beat, but a dev-chosen reference is cleaner | L | TODO |
| 25 | referee | Not-Log recall CIs on 58 clips use a percentile bootstrap that touches 1.000; a Wilson interval would be more accurate near the boundary | L | TODO |
| 26 | new user | Tables inputs must sit under `RUNS` (read and write share one variable) | L | TODO |
| 27 | new user | `camlog train --help` shows `usage: camlog`; gradio prints a `share=True` hint that contradicts "never creates a share link"; `make check-docs` crashes on a partial `RUNS/model` | L | TODO |
| 28 | code | `calibration.check_not_test` matches by set name only (`real=.../real.jsonl` contains the test clips and passes); small edge cases (`pred_bias` with no Log calls) | L | TODO |

## Pass 1: workshop referee (report.md)

**Claims vs evidence.** Every claim in the abstract and Section 6 matches a row of `docs/stats/`, and the number
markers make drift testable. Three statements went further than the evidence (findings 3, 5, 6). The report,
`findings_ablations.md`, the README, the blog and the project page were reworded. One more sentence was softened:
"training twice as long does not help" now reads "did not help on dev", because it rests on one seed and 65 clips.

**Statistics.** The clip-level paired bootstrap is the right unit, because the option orders share frames, and
the Holm adjustment is correctly implemented and tested. As a second opinion on the CI-inversion p-values,
`camlog.analysis.sign_flip` (new, tested against the exact null distribution) and `scripts/permutation_check.py`
(`make permutation-check`) rebuild the test report's clip scores from the recorded predictions. The script first
checks that the rebuilt differences equal those in `docs/stats/test.json`, then runs 100 000 random sign flips per
pair. Results are in [stats/permutation_test.md](stats/permutation_test.md):

- the borderline step tools → tools + specialist has p = 0.0270 by bootstrap and 0.0317 by sign flip (Holm
  0.0810 and 0.0952);
- every pair is on the same side of 0.05 under both tests, before and after Holm.

The engineering reviewer also simulated the bootstrap test under the null, with type-I error close to 0.05 at
n = 20, 65 and 265. That run was not kept in the repository, so it is mentioned here only as agreement, not as a
result.

**Threats to validity.** Added: the split is not grouped by shoot (finding 8), and the models are closed and
served (finding 9); the latter says plainly that the annotations, gold labels included, are public on the Hub.
Already covered and not repeated: one run per arm, a small dev split, CLI rather than API, synthetic-only training,
per-curve imbalance.

**Baselines and related work.** The uniform, majority and training-free formula baselines are the right floor
(see finding 24 for the majority row). The `camera_hist` ablation stands in for a pure histogram classifier. One
verified reference was added (finding 23): Liu, Lai, Chen, Kao, Yang, Chuang and Huang, "Single-Image HDR
Reconstruction by Learning to Reverse the Camera Pipeline", CVPR 2020, pp. 1651-1660, as given on the CVF Open
Access page. Two web listings give 1648-1657; the CVF page was taken as authoritative.

## Pass 2: senior ML engineer (code)

Done well: the statistics (`paired`, `holm`, conformal quantile, temperature fit) are correct and unit-tested.
Selective prediction calibrates on dev only and re-calibrates inside each bootstrap. The results sealing leaks no
label through plaintext fields. Checkpoints load with `weights_only=True`. Tool outputs carry no paths.

Fixes (findings 1, 2, 10-12, 18-21):

- `camlog.analysis.latest_records` keeps the last record per (system, task, clip, option order), as
  `camlog.summary` already did. `main` pools all `--agent` files before splitting by system, and `--usage`
  still sees, and reports, the duplicates.
- `load_specialist` refuses duplicate run names, and `paired` refuses two systems with no shared clip.
- `selective.remove_class` leaves an all-zero row, which always abstains, instead of NaN.
- The specialist's class list moved to the torch-free `camlog/classes.py`. `camlog.synth.render` re-exports it,
  so its API is unchanged.
- The CLI turns missing extras, tiny frames and directories into `camlog: error: ...` messages.
- `camlog.train` logs the true window mean, and `camlog.results` returns 2 with a one-line error.

Every fix has a regression test. None of the recorded runs contains a duplicate or an error record (checked on
all four agent files), and every committed stats file regenerates byte for byte with the fixed code.

## Pass 3: new user (scratch clone)

Run in a scratch clone of the branch, with a fresh venv, `make setup TORCH_INDEX=.../cpu` and no Docker
daemon (the Docker lines were skipped). What worked as documented:

- `make setup`, `make test`, `camlog curves`, `predict --formula-only` (images, a video, `--json`) and the clean
  error messages for missing or non-image files;
- `camlog demo` (HTTP 200, formula-only mode);
- `predict` with the recorded `camera_both` checkpoint, whose table matched `cli.md` exactly;
- `reproduce-small` with and without `CKPT` (PASS, agreement 1.000);
- `make agent-results`;
- the tables rebuild, with the recorded inputs symlinked under `RUNS`, came out byte-identical to `docs/stats/`.

What failed or misled is findings 4, 13-17, 22, 26 and 27. One open point a newcomer still hits:
`git clone https://github.com/OWNER/camlog.git` stays a placeholder until the repository URL exists. That is
tracked in TODO.md (README badges item) and is the author's step at publication.

## Verification

- `ruff check camlog tests scripts`: clean. `pytest -q`: 532 passed, 2 skipped (default CPU suite, about 27 s).
- `python -m camlog.analysis` (test; dev and dev_r0 with `--usage`) and `python -m camlog.selective` on the
  recorded runs: byte-identical to `docs/stats/`.
- `scripts/permutation_check.py --check`, `scripts/make_report_tables.py build --check`,
  `scripts/build_site.py --check`, `scripts/model_card.py --check`, `scripts/check_links.py` and
  `scripts/check_hygiene.py` all pass. `docs/report.pdf` was rebuilt with `make report-pdf`.
- No LLM call, no new model or test-slice evaluation. The sign-flip check reads the recorded test predictions
  only.
