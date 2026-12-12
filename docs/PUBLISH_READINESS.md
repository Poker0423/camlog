# Publish readiness: can `Poker0423/camlog` be made public?

Pre-publication audit by task 39 on 2026-12-11. The tree was audited on top of commit `fbf6eac` plus this task's
changes, and the history at `fbf6eac` (85 commits). Nothing was published, tagged or released, and visibility is
unchanged. The step-by-step procedure is [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md); this page gives the
verdict and the evidence behind it.

Update 2026-12-12 (task 40): decision 4 is taken. The weights go out under Apache-2.0 as assets of the v0.1.0
release, and the repository side (`camlog fetch-weights`, pinned hashes, model-card licence, docs, dated
CHANGELOG) is done. The placeholder table and the decision table below are marked accordingly.

## Verdict: GO after the listed edits

Nothing in the tree or in any revision of the history blocks publication. None of these appears anywhere:
credentials, private keys, personal e-mail addresses, IP addresses (other than the loopback and bind-all
defaults), ssh ports or aliases, internal host names, colleagues' names, benchmark frames or annotation files. All checks pass: the tests, lint, links, numbers and hygiene, and the full
local replay of the GitHub CI. The statistics, report, PDF, page and model card match a fresh rebuild from
`runs/`.

**Must do before switching to public (one edit):**

- [x] `CODE_OF_CONDUCT.md` line 41: the enforcement contact is still the placeholder
  `[CONTACT: to be filled in by the maintainer before the repository is made public]`. A public Code of Conduct
  with a placeholder contact looks unfinished. Also delete the maintainer comment on line 3.

**Should do (recommended, not blocking):**

- [x] `CITATION.cff` lines 11 to 15: uncomment `given-names` / `family-names` and add your name (keep `alias`).
  Then run `make site`, which regenerates the BibTeX block of `docs/site/index.html`. Until then the citation
  shows only the handle.
- [x] `CHANGELOG.md`: dated `## [0.1.0] - 2026-12-12` and the "Nothing has been tagged" line removed (task 40).
- [ ] Upload the weights (decision 4, taken): after the tag has created the release, attach `camera_both.pt`,
  `camera_both_s1.pt`, `camera_both_s2.pt` and `SHA256SUMS`, and paste `docs/release_notes_v0.1.0.md` as the
  release body (RELEASE_CHECKLIST.md §7).
- [ ] Decide on the history (section 4). The recommendation is to keep it.

Everything below this line is evidence. A box is ticked if the check was run in this task and passed.

## 1. Git history

Command: `python scripts/publish_audit.py --names-dir /mnt --names-dir <author's directory> --names-dir /home
--name "$(hostname)" --name <e-mail user name> --name <ssh alias of the remote> --out <runs>/analysis/publish_audit/audit.json`.
It reads each of the 739 blobs reachable from any ref once, including binaries (PDF streams inflated), plus all
85 commit messages and author/committer identities. The task branches add no commits that are not on
`origin/main` (`git rev-list --all --not origin/main` is empty), so the scan covers exactly what a clone
receives. `python scripts/check_hygiene.py --history` agrees: 739 blobs, 0 failures.
Sources: `runs/analysis/publish_audit/{audit.json,check_hygiene_history.txt,git_identities.txt,coauthor_trailers.txt}`.

| pattern | history matches | where (examples) | verdict |
|---|---|---|---|
| credentials: provider API keys, GitHub/HF/AWS/Google/Slack tokens, private-key blocks, `key = "literal"`, `Authorization:` headers | 0 | none | clean |
| e-mail addresses, other than noreply/placeholders | 0 in text | 1 chance match in the H.264 stream of an old `docs/demo/demo.mp4` (random bytes with an `@` between letters) | clean |
| commit identities | 85 of 85 commits | author and committer are `144522332+Poker0423@users.noreply.github.com`; 48 `Co-Authored-By` trailers use `noreply@anthropic.com` | clean |
| IPv4 addresses | 0 real | 5 matches of 3 four-part `opencv-python` version numbers in `docs/upstream/opencv5_exr_issue.md`; 78 matches of `127.0.0.1` / `0.0.0.0` (demo server bind defaults) in 48 blobs, e.g. `camlog/cli.py`, `docs/DOCKER.md` | clean |
| ssh ports, ssh aliases (scp-style remotes, ssh config entries), host names in private DNS zones | 0 | none (the remote's ssh alias lives in `.git/config`, which is never committed) | clean |
| machine paths (`/mnt`, `/media`, `/root`, `/home`, `/Users`, home dotfiles) | 138 matches in 92 blobs, 4 distinct | the workstation's project root under `/mnt` (old revisions of `camlog/usage_guard.py`, `camlog/summary.py`, `.gitignore`, `docs/TODO.md`, the removed `sync.sh`, `scripts/codex_probe.sh`, `scripts/serve_qwen.sh` and the queue scripts before they moved to `scripts/legacy/`); `/root` (container `HOME`); `~/.cache`; one personal ssh wrapper script in the home directory, named in the removed `sync.sh` (its content was never committed) | informational |
| internal tool names (`check_hygiene.INTERNAL`) | 101 matches: 41 blobs, 31 commit messages | the commit messages of the loop end in "Task NN_name (... builder)" with the loop's name; old revisions of `camlog/usage_guard.py`, `docs/TODO.md`, `tests/test_release.py` and the scripts above | informational |
| 170 run-time names: every directory under the shared machine's `/mnt`, the author's directory and `/home`, plus the host name, the e-mail user name and the remote's ssh alias | host name, e-mail user name, ssh alias: 0 | the author's directory name: 69 matches in 39 blobs, all inside the machine paths above. Another local project's name: 23 matches in 18 blobs, inside those paths and the internal names. The other names match only as ordinary words (`test`, `tmp`, `models`, `prompt`, `inputs`, `workspace`, ...), a public project (`vllm`), the CI runner image (`ubuntu`), a cited author's first name in `docs/references.bib`, and as 3-letter chance matches inside compressed images and video | no colleague or other user named |
| benchmark data (split files, frames, annotations) | 0 paths | none | clean |
| large blobs | none above 50 MB; 5 above 5 MB | three versions of `docs/demo/demo.mp4` (8.7, 8.7, 6.6 MB), `results/agent/test__opus_high.jsonl` (6.5 MB), `results/agent/test__opus_med.jsonl` (6.0 MB) | fine; a clone of `main` transfers about 47 MB (`runs/analysis/publish_audit/clone_pack_bytes.txt`) |

The history was not rewritten. Section 4 gives the options.

## 2. Working tree

- [x] `python scripts/check_hygiene.py`: 0 findings. This covers machine paths outside documented defaults,
  e-mail addresses, credentials, internal names outside provenance files, benchmark data, stray media and files
  above 50 MB. `scripts/publish_audit.py` on the tree finds no credential, no non-noreply e-mail address in a text
  file, no real IP address, no ssh port or alias and no private host name. Source:
  `runs/analysis/publish_audit/{audit.json,check_hygiene_tree.txt}`.
- [x] **Machine paths left in the tree, all overridable defaults:**
  - the workstation's root under `/mnt`, in `scripts/ci_local.sh` (`CAMLOG_CI_DIR`, its scratch directory),
    `scripts/make_demo_examples.py` (`CAMLOG_HDRI_ROOT` / `--hdri-root`) and `scripts/legacy/*.sh` (provenance of
    the recorded runs);
  - `HOME=/root` in the legacy scripts and in the container emulation of `scripts/ci_local.sh`.

  The root's directory name is the author's own user name on the workstation, and the legacy scripts also name
  the directory of another local project that holds the CLI install. Harmless, but see decision 7 if you prefer
  generic defaults.
- [x] **Large files** (warnings, intended): `docs/demo/demo.mp4` (8.7 MB), `results/agent/test__opus_high.jsonl`
  (6.5 MB), `results/agent/test__opus_med.jsonl` (6.0 MB). Nothing else is above 5 MB.
- [x] **Licence statements:**
  - Code: Apache-2.0 (`LICENSE`, `pyproject.toml` `license = "Apache-2.0"`, README badge and section). The
    official benchmark code camlog builds on is also Apache-2.0.
  - CameraLogBench data: CC BY-NC 4.0, not redistributed. `make data` downloads it at a pinned revision. The README
    licence section now also states the one excerpt: the error gallery quotes the clip id and gold label of 12
    test clips, with attribution, and the project page shows 4 of them. The README's number markers check both
    counts against `docs/stats/`.
  - Recorded agent outputs (`results/agent/`): the label fields are removed and the label-revealing
    `curve_absent` records are sealed (AES-256-GCM, key derived from the labels; `results/README.md`). A check of
    all 9179 lines of the 10 plain `.jsonl` files found none of the removed label keys (`gold`, `accept_ids`,
    `twin_of`, `item_meta`, `correct`, `top2_hit`; `runs/analysis/publish_audit/agent_record_keys.txt`). Image
    references are relative benchmark paths, not images.
  - CC0 renders: `camlog/demo/examples/LICENSE.md` (three Poly Haven panoramas, rendered by camlog, CC0 1.0).
    The demo video and GIFs film only these renders and the project page.
- [x] **No benchmark frames or annotations:** no path matches the benchmark-data patterns. Media files exist only
  in `docs/figures/`, `docs/demo/` and `camlog/demo/examples/`. `splits/`, `data/` and `runs/` are git-ignored.
- [x] **Placeholders** with the exact lines to edit:

  | file | line | placeholder | action |
  |---|---|---|---|
  | `CODE_OF_CONDUCT.md` | 3, 41 | maintainer comment; `[CONTACT: ...]` | **must**: contact method (decision 3) |
  | `CITATION.cff` | 11-15 | commented `given-names` / `family-names` | should: your name, then `make site` (decision 2) |
  | `CHANGELOG.md` | 7, 9 | `Unreleased`; "Nothing has been tagged or published yet." | **done in task 40**: dated 2026-12-12 |
  | `README.md` / `CONTRIBUTING.md` | clone lines | was `OWNER` | **done in this task**: `Poker0423/camlog` |
  | `camlog/cli.py` | 40 | `WEIGHTS_URL = None` | **done in task 40**: release URL and three pinned sha256 values |
  | `docs/MODEL_CARD.md` | 3-4 | `license: other`, `license_name: to-be-decided` | **done in task 40**: `license: apache-2.0` |
  | `README.md` | 204, 349 | "weights are not published yet (licence to be decided)" | **done in task 40** |

## 3. Consistency

- [x] **Numbers:** `tests/test_docs_numbers.py`, `tests/test_readme.py`, `tests/test_site.py` and
  `tests/test_demo_media.py` pass. They check every marked number in the README, report, findings, model card,
  handoff, project page and demo manifest against `docs/stats/`.
- [x] **Links:** `scripts/check_links.py`: 0 dead links in the 75 Markdown files.
- [x] **`make check-docs`** passes: links, hygiene, model card, report tables, site and site extras, plus the
  report-table collection from `runs/`.
- [x] **`scripts/ci_local.sh`** replays every job (lint, tests on 3.10 and 3.12, changes, docker, release-dist,
  actionlint). All passed at `fbf6eac` before this task's edits, and again on the final tree
  (`runs/analysis/publish_audit/ci_local_*.log`).
- [x] **Rebuilt from current data:** the test, test_r0, selective, dev, dev_r0, effort, frames, generalisation
  and effort-trace statistics were regenerated from `runs/` into a scratch directory and compared with
  `docs/stats/`. `make report`, the permutation check, the site extras, `make site`, the model card and
  `make report-pdf` were rebuilt in place and compared with `git diff`.
  - Every output was byte-identical to the committed file, with two exceptions. (Not re-run: the ablation,
    robustness, ensemble and error-gallery statistics, which need the GPU or were a single preregistered
    evaluation.)
  - `docs/stats/effort_test.{md,json}`: two tools tied at 100 % swapped places from run to run, because
    `camlog.followup.coverage` ordered ties by Python's per-process string hash. Fixed with a tie-break by name
    and a test. The committed files were regenerated; no value changed.
  - `docs/report.pdf` differs in its creation and modification timestamps only (6 bytes), so the committed PDF
    was kept rather than adding another 1 MB binary to the history.
- [x] **HANDOFF** lists the final state. It now has a "What changed since task 34" section (tasks 37, 38 and 39),
  the task table runs to 39, and no queued task remains.

## 4. Author decisions

| # | decision | recommendation |
|---|---|---|
| 1 | **Git history**: keep, squash, or rewrite | **Keep.** See the pros and cons below. |
| 2 | **CITATION name** | Add your real name. A portfolio project should be citable under the name on your CV; the handle stays as `alias`. Then run `make site`. |
| 3 | **Code-of-conduct contact** | Avoid a new e-mail address in the repository. Use the wording the checklist suggests: "the maintainer, through the e-mail address on their GitHub profile". It keeps the hygiene scan green. If you do use an address, add it to `EMAIL_ALLOWED` in `scripts/check_hygiene.py`. |
| 4 | **Trained weights as a release asset** | **Taken on 2026-12-12: published under Apache-2.0 as v0.1.0 release assets; repository side done in task 40, the upload is yours (RELEASE_CHECKLIST.md §7).** The original recommendation: publish them. They are the main thing a newcomer cannot reproduce without a GPU. Licence: **Apache-2.0**, like the code. The network is randomly initialised (no ImageNet weights) and trained only on renders of CC0 Poly Haven panoramas through the vendors' published formulas, using the Apache-2.0 official curve code, so no CC BY-NC material is in the weights. The benchmark was used only for evaluation and dev-slice choices; say so in the model card. Attach the 3 seeds' checkpoints (47 MB each, `runs/analysis/publish_audit/ckpt_sizes.txt`) and their SHA-256 to the v0.1.0 release (or the HF Hub). Then set `WEIGHTS_URL` (`camlog/cli.py:40`) and the model-card licence. |
| 5 | **Open Dependabot PRs** | Not checked: this task has no GitHub access. The config (`.github/dependabot.yml`) opens at most one grouped PR per month per ecosystem. Before going public, merge each grouped PR only if CI is green. Otherwise close it; it reopens next month. Do not leave stale bot PRs on a portfolio repository. |
| 6 | **Enabling Pages** | Yes, right after the switch to public (Settings → Pages → Source: GitHub Actions, then run the manual `Pages` workflow). The project page is the best entry point for a reader. Free Pages needs a public repository. |
| 7 | **Tagging v0.1.0** | Yes, after decisions 2-4 are merged. Tag and `release.yml` build the dists and the GHCR image (RELEASE_CHECKLIST.md §7). Fill in the CHANGELOG date in that commit. |
| 8 | **Optional cleanups** | `scripts/legacy/*.sh` and `docs/dev/README.md`: keep them as provenance (recommended). If you prefer generic defaults, replace the `/mnt` defaults in `scripts/ci_local.sh` (header and `CI_DIR=` line) and `scripts/make_demo_examples.py` (docstring and `DEFAULT_HDRI`) with paths under the repository or `$HOME`. |

**Decision 1, the git history.** There are three options.

- **Keep (recommended).**
  - Pros: an honest, incremental record of how the work was done: tasks, reviews, fix rounds and the
    preregistration commit `dafc83c` before the ensemble's test evaluation. That timestamped order is part of the
    project's credibility. No force-push, the commit hashes cited in the docs stay valid, and there is no risk.
  - Cons: old revisions show workstation directory names, `/root`, the development loop's name in 31 commit
    messages, and three versions of the demo video, so clones are about 47 MB.
- **Squash into one fresh commit** (`git checkout --orphan public && git add -A && git commit`, then push as
  `main`; the private history stays in a private backup).
  - Pros: none of the informational findings; a clone of about 29 MB
    (`runs/analysis/publish_audit/squashed_pack_bytes.txt`).
  - Cons: loses the development record, including the evidence that preregistrations came before test
    evaluations. The commit hashes cited in `docs/findings_ensemble.md` (`dafc83c`), `docs/preregistration_*.md`
    and this page stop resolving. Needs a force-push and replacing every branch on the remote.
- **Selective rewrite** (`git filter-repo`: drop `sync.sh` and `scripts/codex_probe.sh`, `--replace-text` on the
  paths, `--message-callback` on the commit messages).
  - Pros: keeps the record and removes the names.
  - Cons: every hash changes, so the same broken citations and force-push as a squash. It is also the
    error-prone option, and it gains little over keeping, since nothing secret is there.

## How to re-run

```bash
ruff check camlog tests scripts && pytest -q
make check-docs RUNS=<runs>
python scripts/check_hygiene.py --history
python scripts/publish_audit.py --names-dir /mnt --name "$(hostname)" --out <runs>/analysis/publish_audit/audit.json
scripts/ci_local.sh
```

`publish_audit.py` never fails: it reports. Run-time names are printed as `name#<n>` unless you pass
`--show-names`, so the report can be shared without listing the machine's other users.
