# Release checklist: going public and tagging v0.1.0

The repository was prepared for a public release, but nothing has been published: visibility, tags, releases
(including uploading the weights), Pages, packages and repository settings are left to the maintainer. Start with
[docs/PUBLISH_READINESS.md](PUBLISH_READINESS.md) (the verdict and the decisions, with recommendations) and
[docs/HANDOFF.md](HANDOFF.md) (state of the results), then do the steps in order. Commands assume a
clone of `main` with the development environment (`make setup`) and the GitHub CLI (`gh`) logged in.

The steps assume the repository is `github.com/Poker0423/camlog`. If it is not, also change that name in
[docs/release_notes_v0.1.0.md](release_notes_v0.1.0.md) (links and install lines).

## 1. Fill in the placeholders

- [x] [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md): replace `[CONTACT: ...]` under *Enforcement* with a contact
  method. If it is an e-mail address, add it to `EMAIL_ALLOWED` in `scripts/check_hygiene.py` (with a comment), or
  the hygiene check fails, as it does for every e-mail address other than `noreply`/`example` ones. An
  alternative without an address: "the maintainer, through the e-mail address on their GitHub profile".
- [ ] [CITATION.cff](../CITATION.cff): uncomment `given-names` / `family-names` and fill in your name (keep
  `alias`), then run `make site` (the project page's BibTeX block is generated from it) and commit both.
- [x] The `git clone` lines of [README.md](../README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) name
  `Poker0423/camlog` (task 39; change them if the repository moves). Decide on the extra badges kept in
  [docs/TODO.md](TODO.md) ("README badges").
- [x] [CHANGELOG.md](../CHANGELOG.md): `## [0.1.0] - 2026-12-12` (task 40). If you tag on a later day, change
  the date.

## 2. Review before the repository is public

Run the automated checks first; all must pass:

```bash
ruff check camlog tests scripts && pytest -q
make check-docs                                # dead links, hygiene scan, model-card tables
python scripts/check_hygiene.py --history      # the whole git history (report; see section 3)
```

The current tree scans clean: no machine paths outside documented defaults, no e-mail addresses, no credentials,
no internal names outside provenance files, no benchmark data, no file above 50 MB (re-checked in task
39: 0 findings). Three files are above the 5 MB warning size and are intended: `docs/demo/demo.mp4` (8.7 MB,
the demo video), `results/agent/test__opus_high.jsonl` (6.5 MB) and `results/agent/test__opus_med.jsonl` (6.0 MB),
the recorded test-slice agent answers.

Then read these by hand; they are judgment calls a scanner cannot make:

- [ ] **`results/agent/`**: the recorded agent answers ship without the benchmark's labels (the label-revealing
  parts are encrypted with a key derived from the labels, `camlog/results.py`). They do contain clip ids, option
  lists and the models' free-text reasoning about the frames. Confirm you are comfortable publishing them under
  the CameraLogBench CC BY-NC 4.0 terms (or drop them from the release).
- [ ] **`docs/site/data.json`, `docs/error_analysis.md`, `docs/stats/site_traces.json`**: excerpts of agent
  transcripts (text only, no frames). Same question as above.
- [ ] **Media**: `docs/demo/` (demo video, GIFs) and `camlog/demo/examples/` show only CC0 scenes rendered by
  camlog (`camlog/demo/examples/LICENSE.md`), no benchmark frames. Watch the video once.
- [ ] **`scripts/legacy/*.sh`**: the queue scripts that produced the recorded runs, kept as provenance. They
  still name the development machine's directories and CLI install as overridable defaults, and set
  `HOME=/root`. Keep them (they document how every recorded number was made) or delete them before going public.
- [ ] **`docs/dev/README.md`**: notes on the development process (the task runner, machine-specific settings).
  Keep, or delete if you prefer the repository not to describe how it was built.
- [ ] **`docs/TODO.md`, `docs/review_notes.md`, `docs/review_round2.md`**: open items and two critical self-reviews,
  written for transparency. Items name the internal task that found them ("task 04"); that is harmless but can
  be shortened.
- [x] **Trained weights** (decision 4, taken 2026-12-12): Apache-2.0, attached to the v0.1.0 release (step 7),
  not committed (`*.pt` stays git-ignored). `WEIGHTS_URL` and the three sha256 values are set in `camlog/cli.py`,
  and `camlog fetch-weights` downloads them (task 40). Until you upload them in step 7, `fetch-weights` fails with
  an HTTP 404 and a message on how to get the files by hand.

## 3. Git history: findings (not rewritten)

`python scripts/check_hygiene.py --history` scans all 739 blobs reachable from any ref and every commit message
(re-run in task 39 on top of commit `fbf6eac`, 85 commits; every later task adds about two). Result: **0
failures**, so no rewrite is required. Task 39 also ran the wider `scripts/publish_audit.py` (IP addresses, ssh
ports and aliases, host names, `/root` and home-directory paths, other directory names of the machine, binary
files); its counts are in [PUBLISH_READINESS.md](PUBLISH_READINESS.md#1-git-history).

- **Credentials**: none in any revision.
- **E-mail addresses**: none in any blob. Every commit's author and committer is the GitHub noreply address
  `144522332+Poker0423@users.noreply.github.com`; the 48 `Co-Authored-By` trailers use `noreply@anthropic.com`.
- **Machine paths** (informational) in old revisions of `camlog/summary.py`, `camlog/usage_guard.py`,
  `.gitignore`, `docs/TODO.md` and of the scripts removed or moved since: `sync.sh`, `scripts/codex_probe.sh`,
  `scripts/serve_qwen.sh`, `scripts/{after_queues,agent_dev,agent_s3,test_final,train_queue,train_s3}.sh`.
  They show directory names of the development workstation (no credentials). `sync.sh` also names a personal SSH
  wrapper script in the home directory (its contents were never committed).
- **Internal names** (informational): 31 commit messages name the development tooling (most of them end in
  "Task NN_name (... builder)", naming the tool that ran the task), and old revisions of
  `camlog/usage_guard.py`, `docs/TODO.md`, `tests/test_release.py` and the scripts above name the development
  tooling and another local project's directory.
- **Large blobs**: none above 50 MB; above 5 MB: three versions of `docs/demo/demo.mp4` (8.7 MB current, 8.7 MB
  from task 26, 6.6 MB from task 10), `results/agent/test__opus_high.jsonl` (6.5 MB) and
  `results/agent/test__opus_med.jsonl` (6.0 MB). A clone of `main` transfers about 47 MB; every re-recording of
  the demo adds about 13 MB of binaries (Git LFS or release assets would avoid that; docs/TODO.md).
- **Benchmark data**: no path in any revision matches the benchmark-data patterns (splits, frames, annotations).

If you want none of the informational findings to be public, the options are (your decision; each one changes
every commit hash and needs a force-push before anyone has cloned):

1. **Squash to one commit** for the public history: `git checkout --orphan public && git commit -m "camlog
   0.1.0"`, then push it as `main`. Simple, loses the development history.
2. **Rewrite selectively** with `git filter-repo` (e.g. `--path sync.sh --path scripts/codex_probe.sh
   --invert-paths` and `--replace-text`, `--message-callback` for the commit messages).
3. **Publish as is** (recommended unless you mind the directory names): nothing secret is in the history.

## 4. Repository settings

- [ ] **Description**: "Identify a camera's Log curve (S-Log3, LogC3, ...) from three frames: a classifier
  trained only on synthetic renders vs. tool-calling LLM agents, on CameraLogBench, with bootstrap CIs."
- [ ] **Website**: the Pages URL from step 6 (`https://poker0423.github.io/camlog/site/`).
- [ ] **Topics**: `color-science`, `log-curve`, `camera`, `video`, `computer-vision`, `benchmark`, `llm-agents`,
  `tool-use`, `mcp`, `synthetic-data`, `pytorch`, `uncertainty-quantification`.
- [ ] **Social preview** (Settings → General → Social preview → Edit → Upload an image):
  [docs/figures/social_preview.png](figures/social_preview.png), 1280 × 640, regenerated by `make
  social-preview` from the official-formula curve samples.
- [ ] **Features**: Issues on (the templates are in `.github/ISSUE_TEMPLATE/`: bug report, question, feature
  request); Discussions optional; Wiki off (docs live in `docs/`).
- [ ] **Security** (Settings → Code security): enable *Private vulnerability reporting* ([SECURITY.md](../SECURITY.md)
  sends reporters there), Dependabot alerts and secret scanning (free for public repositories).
- [ ] **Branch protection** for `main` (Settings → Rules → Rulesets): require a pull request and the CI checks
  (`ruff + package build`, `pytest (Python 3.10)`, `pytest (Python 3.12)`), block force-pushes.

## 5. Make the repository public

- [ ] Settings → General → Danger Zone → Change repository visibility → Public.
- [ ] Open the repository logged out (or in a private window): the README renders, the CI badge shows, the
  two mermaid diagrams in `docs/architecture.md` render (not checked locally, see docs/TODO.md), and *Cite this
  repository* shows the CITATION.cff entry.
- [ ] Run the CI workflow once on `main` (Actions → CI → Run workflow, or push) and check it is green.

## 6. GitHub Pages

- [ ] Settings → Pages → Build and deployment → Source: **GitHub Actions**.
- [ ] Actions → Pages → Run workflow (on `main`). It is manual only (`.github/workflows/pages.yml`, docs/CI.md).
- [ ] Open `https://poker0423.github.io/camlog/site/`: the page loads, the charts render, the links to the
  report PDF, the video and the Markdown docs work.

## 7. Tag v0.1.0 and publish the release

The version is already `0.1.0` in `pyproject.toml`, `camlog/__init__.py` and `CITATION.cff`
(`tests/test_release.py` checks they agree). With step 1 merged to `main`:

```bash
git switch main && git pull
pytest -q                                           # last check on the commit you tag
git tag -a v0.1.0 -m "camlog 0.1.0"
git push origin v0.1.0
```

The tag starts `.github/workflows/release.yml`: it checks that the tag matches the package version, builds the
sdist and wheel, creates the GitHub Release with them attached (auto-generated notes), and pushes the CPU image
to `ghcr.io/poker0423/camlog` (`0.1.0`, `0.1`, `latest`). PyPI stays off (`PUBLISH_TO_PYPI` is unset; see the
workflow's comments for what is missing). When the workflow is green:

```bash
gh release edit v0.1.0 --notes-file docs/release_notes_v0.1.0.md   # replace the generated notes
```

Then attach the specialist weights (decision 4). The workflow creates the release, so do not create it by
hand before pushing the tag (`gh release create` in the workflow would then fail); if the workflow failed before
creating it, create it with `gh release create v0.1.0 --verify-tag --title "camlog v0.1.0" --notes-file
docs/release_notes_v0.1.0.md`. The four files are the recorded checkpoints renamed, plus their hash list:

```bash
cp runs/model/camera_both/ckpt.pt camera_both.pt          # or use the staged copies of these four files
cp runs/model/camera_both_s1/ckpt.pt camera_both_s1.pt
cp runs/model/camera_both_s2/ckpt.pt camera_both_s2.pt
sha256sum camera_both.pt camera_both_s1.pt camera_both_s2.pt > SHA256SUMS
cat SHA256SUMS      # must equal the table in docs/release_notes_v0.1.0.md and WEIGHTS_SHA256 in camlog/cli.py
gh release upload v0.1.0 camera_both.pt camera_both_s1.pt camera_both_s2.pt SHA256SUMS
```

- [ ] Check the release page: notes render, the links (pinned to the tag) open, two distributions and the four
  weight files attached.
- [ ] In a fresh environment: `camlog fetch-weights --all` downloads the three files and prints `sha256 ok` for
  each; `camlog predict camlog/demo/examples/piazza_slog3_{1,2,3}.webp` then runs without `--ckpt`.
- [ ] The container package is private at first: Packages → camlog → Package settings → Change visibility →
  Public, and connect it to the repository. Then `docker run --rm ghcr.io/poker0423/camlog:0.1.0 curves` works
  for anyone.
- [ ] Add a `## [Unreleased]` heading above `## [0.1.0]` in CHANGELOG.md for the next changes.

## 8. Afterwards

- [ ] Pin the repository on your GitHub profile, and link the project page and the report PDF where you list it.
- [ ] Remaining open items are in [docs/TODO.md](TODO.md) (coverage badge, declaring `cameralogbench` as a
  dependency, ...).
