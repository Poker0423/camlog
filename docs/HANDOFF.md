# Handoff: the offline week (2026-12-01 to 2026-12-11)

Written by task 34 (final integration) on 2026-12-11 for the author, brought up to date by task 39 (the
pre-publication audit) the same day, and by task 40 (publishing the weights) on 2026-12-12. In short: the repository is consistent and ready to publish, apart from the
placeholders and decisions listed below. The verdict and the full checklist are in
[PUBLISH_READINESS.md](PUBLISH_READINESS.md). Nothing has been made public, tagged, released or uploaded; the weights are prepared as release assets, and
you upload them. The
development loop pushed `main` of the private repository after each task, and only `main` is on the remote.

## What changed since task 34

- **Task 37 (Sol `view` arm):** Sol's frames-only arm finished and was scored. The test slice's Holm family grew
  to 15<!-- num:test_n_pairs --> tests, every generated document and the shipped Sol record were refreshed, and
  the demo media were re-recorded. Details in the state section below.
- **Task 38 (5-seed ensemble):** preregistered (`dafc83c`) before its one evaluation on the recorded test
  predictions. The criterion was not met, so the headline stays the 3-seed mean and `camlog predict` is unchanged
  ([findings_ensemble.md](findings_ensemble.md)).
- **Task 39 (this audit):**
  - [PUBLISH_READINESS.md](PUBLISH_READINESS.md) gives the verdict. `scripts/publish_audit.py` is the wider
    history scan behind it.
  - Fixed a reproducibility bug: tied tool shares in `docs/stats/effort_test.*` were ordered by string hash.
    Values are unchanged; only the order of two tools changed.
  - Filled the `OWNER` placeholder in the clone lines.
  - Added a sentence to the README licence section about the 12<!-- num:eg_gallery_n --> gold labels quoted by
    the error gallery.
  - Regenerated the test, dev, selective and follow-up statistics, the report tables, the permutation check, the
    PDF, the page and the model card from `runs/`, and compared them with the committed files. All were
    byte-identical except `effort_test.*` (the bug above) and the PDF (its timestamp only), so the committed PDF
    was kept. The ablation, robustness, ensemble and error-gallery statistics were not re-run (GPU, or a single
    preregistered evaluation).

- **Task 40 (weights, decision 4 taken on 2026-12-12):** the three specialist checkpoints are published under
  Apache-2.0 as assets of the GitHub release v0.1.0, which you create and upload by hand (below).
  - `camlog/cli.py` pins `WEIGHTS_URL` and the three sha256 values; `camlog fetch-weights [--all]` downloads
    and verifies them (tests mock the download).
  - `--abstain-threshold auto` now applies the dev threshold only to exactly the 3-seed ensemble it was
    calibrated on (sha256 set in `camlog/weights.json`, review round 2 #10); any other set never abstains.
  - Model card: `license: apache-2.0`, a Download section and the training-data statement. README, REPRODUCE,
    DOCKER, the release notes (with the sha256 table), the checklist and the CHANGELOG (dated 2026-12-12)
    follow.

## State at 2026-12-11

- **Results merged:** every complete experiment arm in `runs/` is merged into `docs/stats/`, the report, the
  README, the project page and the model card. Both agent queues are done: the Opus follow-ups on 12-06, the Sol
  test run on 12-11 (below).
- **Sol on test, complete (update by task 37):** GPT-6.2 Sol's queue logged `DONE Sol test queue` at 12-11
  17:41; all three arms answered every question on all 323<!-- num:test_n_clips --> clips. Task 37 scored the frames-only (`view`) arm,
  regenerated the statistics, figures, tables, page and model card, and re-exported `results/agent/test__sol_med`.
  The Holm family of the test slice is now the 15<!-- num:test_n_pairs --> tests fixed in `camlog.analysis.DEFAULT_PAIRS` on 12-01; the
  larger family raised every adjusted p that was below 1 (those at 1.0, such as the matched Sol − Opus `expert`
  comparison, stayed at 1.0) but changed no verdict at the 5 % level.
- **Opus follow-ups:** all complete (high effort on the test slice; low effort; one frame; chart and re-encode
  subsets at medium and high effort). One caveat: low effort gave a valid answer to only
  39.5 %<!-- num:efft_cov_low --> of its questions, because it mostly answered without viewing a frame. The protocol counts
  those questions as wrong (`docs/findings_effort.md`).
- **Regenerated and checked in this task:** test, dev, selective, effort, frames, generalisation and trace
  statistics; the permutation check; every PNG figure; the report tables and PDF; `docs/site/data.json`; the model
  card. Each came out byte-identical to the committed files. The exceptions are the SVGs, which differ only by
  matplotlib's date and random IDs, and the PDF, which differs only by its timestamp. The full CI replay
  (`scripts/ci_local.sh`), `make check-docs`, the hygiene scans (tree and history) and the link check all pass.
- **Usage:** the Claude weekly cap (93 %) paused the Opus queue from 12-05 to 12-06. Codex hit its weekly cap
  from 12-04 to 12-10 and has hit its 5-hour cap every few hours since (STATUS.md).
- **Loop stall:** the development loop stalled from 12-03 11:32 to 12-11 08:42, because it could not read the
  usage file. It was restarted by hand. Task 19 (final pass) and task 35 (morning refresh) were skipped as
  superseded by this task.

## Headline results (held-out test slice, run once)

The test slice has 265<!-- num:test_n_log --> Log clips and 58<!-- num:test_n_notlog --> graded not-Log clips. Brackets are 95 % clip-bootstrap CIs.
Sources: `docs/stats/test.md`, `test_r0.md`, `effort_test.md`, `frames_test.md` and `generalisation.md`.

| system | Log accuracy |
|---|---|
| Formula baseline (no training) | 0.087 [0.053, 0.121]<!-- num:acc_formula --> |
| Specialist, 3-seed mean (synthetic training only, CPU) | 0.170 [0.133, 0.211]<!-- num:acc_specialist --> |
| Opus 5.5, frames only | 0.104 [0.072, 0.138]<!-- num:acc_opus_view --> |
| Opus 5.5 + measurement tools | 0.166 [0.128, 0.206]<!-- num:acc_opus_full --> |
| **Opus 5.5 + tools + specialist** | **0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->** |
| GPT-6.2 Sol, frames only | 0.238 [0.189, 0.291]<!-- num:acc_sol_view --> |
| GPT-6.2 Sol + tools | 0.151 [0.109, 0.196]<!-- num:acc_sol_full --> |
| GPT-6.2 Sol + tools + specialist | 0.223 [0.174, 0.275]<!-- num:acc_sol_expert --> |
| Always the most frequent curve | 0.162<!-- num:ref_majority_test --> |

- Opus gains +0.126 [+0.070, +0.181]<!-- num:pair_expert_view --> from frames only to tools + specialist (Holm p = 0.0015<!-- num:pair_expert_view_holm -->).
  The step from tools to tools + specialist is not significant after correction (Holm p = 0.162<!-- num:pair_expert_full_holm -->).
- No difference between Sol and Opus is detected on identical prompts with tools: Sol − Opus is +0.011 [-0.026, +0.049]<!-- num:r0_pair_sol_opus_expert --> with the specialist and
  -0.011 [-0.064, +0.042]<!-- num:r0_pair_sol_opus_full --> with tools only. Both intervals allow a difference either way, so this is
  not evidence of equal accuracy.
- From the frames alone Sol is far ahead of Opus: +0.140 [+0.087, +0.196]<!-- num:r0_pair_sol_opus_view --> on identical prompts (Holm p = 0.0015<!-- num:r0_pair_sol_opus_view_holm -->).
  Tools make Sol worse, −0.087 [−0.125, −0.053]<!-- num:pair_sol_full_view -->, and the specialist only wins that back, so "tools help" holds for
  Opus only (`docs/findings_test.md`, finding 10).
- The specialist detects graded not-Log footage with 0.971<!-- num:notlog_recall_specialist --> recall.
- Abstention fails for both models. Opus never answers `undetermined` when the true curve is removed (0 of
  530<!-- num:absent_calls_opus_view --> calls per arm). Sol with tools abstains on 0.434<!-- num:absent_sol_full --> of those calls, but also on
  0.449 [0.389, 0.509]<!-- num:undet_on_log_sol_full --> of Log clips whose true curve is offered.
- Follow-ups of the frozen Opus agent:
  - High effort changes nothing: +0.004 [-0.021, +0.028]<!-- num:efft_pair_expert --> at 1.77<!-- num:efft_ratio_cost_expert -->× the cost.
  - One frame does as well as three: −0.011 [−0.042, +0.019]<!-- num:frm_pair -->.
  - On the colour-chart clips the tools arm rises from 0.167<!-- num:gen_chart_view --> (frames only) to 0.700<!-- num:gen_chart_full -->. This is a
    different subset with one frame per clip, so it is not a controlled comparison.

The honest bottom line: the best system is right on fewer than a quarter of Log clips.

## What was done (task list, from the development loop's log)

All tasks were merged into `main` unless noted. Each task's detail is in its commit and in `CHANGELOG.md`.

| task | one line |
|---|---|
| 00_lint_baseline | ruff/pytest config in `pyproject.toml`, the 39 ruff findings fixed, `data`/`gpu` markers. |
| 01_abstention | Selective prediction for the specialist: a dev-calibrated reject option, risk-coverage curves, conformal sets (`camlog.selective`). |
| 02_sol_merge | GPT-6.2 Sol on the dev slice added to the analysis (`docs/findings_dev.md`, `docs/stats/dev*.md`). |
| 03_cli | `camlog predict` / `curves` / `demo` CLI with no LLM: specialist ranking, formula check, abstention. |
| 04_tests | Test suite to portfolio standard. The first run failed the gate; a rerun the same day passed and was merged. |
| 05_reproduce | One-command reproduction (`make reproduce`, `reproduce-small`) and label-free shipped agent records (`results/agent/`). |
| 06_docker | Small CPU Docker image (`Dockerfile`, `docs/DOCKER.md`). |
| 07_ci | GitHub Actions CI (lint, tests on Python 3.10/3.12, Docker build, release workflow), Dependabot, templates. |
| 08_architecture | `docs/architecture.md`: module map, design decisions, extension points; `scripts/lut_error.py`. |
| 09_report | Technical report `docs/report.md` with generated tables and verified references. |
| 10_demo | Gradio demo app with CC0 example clips and automatically recorded demo media. |
| 11_readme | README with a test that checks it against `docs/stats/`; `CITATION.cff`. |
| 12_repro_audit | Fresh-clone reproducibility audit (`docs/repro_audit.md`) and the fixes it found. |
| 13_polish | Release polish: removed machine-specific scripts, path defaults, upstream issue drafts (`docs/upstream/`). |
| 14_hiring_review | Hiring-manager review (`docs/review_notes.md`) and its top fixes (`--formula-only`, safe checkpoint loading). |
| 15_specialist_ablations | 5-seed spread, data scaling, temperature calibration (dev only, GPU). |
| 16_error_gallery | Error analysis of the agent traces: failure taxonomy and a seeded 12-case gallery (`docs/error_analysis.md`). |
| 17_sol_test_merge | Sol on the test slice merged (`full` and `expert`; `view` was still running), 12-test Holm family, Table D5. |
| 18_number_consistency | Number markers in the prose, mapped to `docs/stats` by `docs/numbers.yml` and checked by `tests/test_docs_numbers.py`. |
| 19_final_pass | Skipped: superseded by task 34 after the loop stalled. |
| 20_ci_local | `scripts/ci_local.sh`: replays the GitHub workflows locally (no Docker daemon). |
| 21_robustness | Specialist robustness to JPEG/H.264, downscaling, noise and exposure (`docs/findings_robustness.md`). |
| 22_specialist_v2_dev | Preregistered specialist v2 candidates on dev: none beat v1. |
| 23_specialist_v2_test | No v2 config was selected, so no test evaluation ran (`docs/findings_v2.md`). |
| 24_report_pdf | Report tightened to a 6 000-word main text plus appendices, printed to `docs/report.pdf` without TeX. |
| 25_project_page | Static project page (`docs/site/`), blog post (`docs/blog.md`), manual Pages workflow. |
| 26_demo_refresh | Demo video re-recorded with the final numbers; `tests/test_demo_media.py` checks every quoted number. |
| 27_independent_review | Independent review round (`docs/review_round2.md`): scoring bugs in resumed runs fixed, new-user pass. |
| 28_readme_v2 | README restyled after the benchmark's own README. |
| 29_showcase_site | Interactive project page (charts from `data.json`, trace excerpts) with a value-by-value site test. |
| 30_release_ready | Public-release preparation: hygiene scanner (tree and history), `docs/RELEASE_CHECKLIST.md`. |
| 31_opus_extra_merge | Follow-ups merged: generalisation to `real_chart`/`reencode`, high vs medium effort (report 6.6, Appendix F). |
| 32_opus_extra2_merge | Second follow-up batch: low effort, one frame, high effort on chart/re-encode (Table F3). |
| 34_release_final | This task: everything regenerated and checked, abstract wording and demo script fixed, checklist refreshed, this handoff. |
| 37_sol_view_merge | Sol's finished `view` arm scored on test (15-test Holm family), all generated docs and the shipped Sol record refreshed. |
| 38_seed_ensemble | Preregistered 5-seed ensemble of the specialist, one evaluation on the recorded test predictions: criterion not met, headline unchanged. |
| 39_publish_audit | Pre-publication audit (`docs/PUBLISH_READINESS.md`, `scripts/publish_audit.py`), tie-order fix in `camlog.followup`, `OWNER` filled in. |
| 40_publish_weights | Weights as v0.1.0 release assets (Apache-2.0): `camlog fetch-weights`, pinned sha256, hash-keyed `auto` threshold, model card and docs. |

No further task was queued when this was written.

## Open issues that need your decision

1. **Git history:** publish as is, squash, or rewrite with `git filter-repo`. The recommendation, with pros and
   cons, is in [PUBLISH_READINESS.md](PUBLISH_READINESS.md#4-author-decisions). The history holds no secrets,
   only workstation directory names and tool names in old revisions and commit messages. The three versions of
   the demo video take about 24 MB of history.
2. **Placeholders only you can fill:**
   - your name in `CITATION.cff` (optional; then run `make site`);
   - the contact method in `CODE_OF_CONDUCT.md` (done);
   - the release date in `CHANGELOG.md` (set to 2026-12-12 by task 40; change it if you tag later).
3. **Recorded agent outputs and transcript excerpts** (`results/agent/`, `docs/site/data.json`,
   `docs/error_analysis.md`): they ship without labels, but they discuss benchmark clips. Confirm that publishing
   them fits CameraLogBench's CC BY-NC 4.0 terms.
4. **Trained weights: decided (2026-12-12).** Apache-2.0, as assets of the GitHub release v0.1.0; the repository
   side is done (task 40). What remains is the upload: after the tag has created the release, attach
   `camera_both.pt`, `camera_both_s1.pt`, `camera_both_s2.pt` and `SHA256SUMS` (step 5 below). Until then
   `camlog fetch-weights` fails with HTTP 404 and explains how to get the files by hand.
5. **Keep or delete** `scripts/legacy/*.sh` (provenance of every recorded run, with machine defaults) and
   `docs/dev/README.md` (notes on how the repo was built).
6. **Paid follow-ups**, if you want them (each costs subscription quota; see `docs/TODO.md`):
   - a second Sol option order on dev;
   - a repeat of the Opus `expert`/`full` arms for run-to-run variance;
   - the tools arm with one frame on the test slice, to make the chart comparison controlled.

The other open items, all non-blocking, are in `docs/TODO.md`.

**Your remaining manual steps** (as of task 40; details below and in `docs/RELEASE_CHECKLIST.md`):

1. Optional: your name in `CITATION.cff`, then `make site`.
2. Open Dependabot PRs: merge each grouped PR only if CI is green, otherwise close it (decision 5).
3. Switch to public, then Pages: Source *GitHub Actions*, run the `Pages` workflow.
4. Tag the merge commit of task 40 as `v0.1.0`; the workflow creates the release. Upload the four asset files
   (`camera_both.pt`, `camera_both_s1.pt`, `camera_both_s2.pt`, `SHA256SUMS`) and paste
   `docs/release_notes_v0.1.0.md` as the release body.

## Exact publish steps

The full checklist with every checkbox is `docs/RELEASE_CHECKLIST.md`. This is the short path. Do not start
until the loop has finished: it still pushes `main`.

```bash
git switch main && git pull
# 1. Fill in the placeholders (open issue 2), then
make site                                         # regenerates the BibTeX block from CITATION.cff
ruff check camlog tests scripts && pytest -q      # gate
make check-docs                                   # links, hygiene, model card, report, site
python scripts/check_hygiene.py --history         # 0 failures expected
scripts/ci_local.sh                               # full CI replay (optional; ~7 min, warm caches)
git commit -am "Fill in release placeholders" && git push
```

2. On GitHub, in Settings:
   - set the description, the website and the topics (text in the checklist, section 4);
   - upload `docs/figures/social_preview.png` as the social preview;
   - turn on private vulnerability reporting, Dependabot alerts and secret scanning;
   - add the ruleset that protects `main`.
3. Change the visibility to Public. Then open the repository logged out: the README, the CI badge, the mermaid
   diagrams and *Cite this repository* should all render. Run the CI workflow once.
4. Pages: set Source to *GitHub Actions*, run the `Pages` workflow, and open
   `https://poker0423.github.io/camlog/site/`.
5. Tag and release:

   ```bash
   git tag -a v0.1.0 -m "camlog 0.1.0" && git push origin v0.1.0     # starts release.yml (dists + GHCR image)
   gh release edit v0.1.0 --notes-file docs/release_notes_v0.1.0.md    # paste the release body
   gh release upload v0.1.0 camera_both.pt camera_both_s1.pt camera_both_s2.pt SHA256SUMS
   ```

   Tag the merge commit of task 40. Let the workflow create the release (do not create it by hand first). The
   four files are `runs/model/camera_both{,_s1,_s2}/ckpt.pt` renamed plus `SHA256SUMS`; their hashes must match
   the table in `docs/release_notes_v0.1.0.md` (recipe in `docs/RELEASE_CHECKLIST.md`, step 7). Then check
   that `camlog fetch-weights --all` works in a fresh environment.

   Then make the `ghcr.io/poker0423/camlog` package public and add `## [Unreleased]` to `CHANGELOG.md`.
