# CI/CD

Three GitHub Actions workflows plus Dependabot. Only the built-in `GITHUB_TOKEN` is used: there are no secrets.
`tests/test_ci.py` checks the configuration statically (part of `pytest -q`), and `make lint-ci` runs
[actionlint](https://github.com/rhysd/actionlint) on it.

## `ci.yml`: every push to `main`, every pull request

| job | what | when |
|-----|------|------|
| `lint` | `ruff check camlog tests scripts` (ruff pinned), dead markdown links (`scripts/check_links.py`), `python -m build` + `twine check` | always |
| `test` | `make setup` then `pytest -q --cov=camlog` on CPU, Python 3.10 and 3.12; the coverage table goes to the run summary | always |
| `changes` | `git diff` against the previous commit / PR base: did any input of the image change? | always |
| `docker` | builds the CPU image (not pushed), runs `camlog --help`, `camlog curves`, checks the non-root user | after `lint` + `test`, and only if `changes` says so (or on a manual run) |

PyTorch comes from the CPU wheel index, so no CUDA libraries are downloaded. Python 3.12 uses the stack of the
recorded runs (the Dockerfile's `TORCH_VERSION` / `TORCHVISION_VERSION`). Python 3.10 uses PyTorch 2.14.1,
the newest release with CPython 3.10 wheels. `make setup` installs `cameralogbench` at the Makefile's pinned
`BENCH_REF`, so CI tests the documented install path. The default suite needs no dataset or GPU (`data` / `gpu`
tests are skipped).

Keeping Actions minutes low (the repository is private):

- `concurrency` with `cancel-in-progress`: a new push cancels the running workflow of the same branch or PR;
- pip downloads are cached per job (`actions/setup-python`, keyed on `pyproject.toml` and the workflow);
- the image build (the slow part) runs only when `Dockerfile`, `.dockerignore`, `pyproject.toml`, `LICENSE`,
  `camlog/`, the copied `docs/stats/selective_test.*` or `ci.yml` change, and only after the tests pass;
- Docker layers are cached in the Actions cache (`type=gha`), so the PyTorch layer is rebuilt only when its pins
  change;
- every job has a `timeout-minutes`.

## `release.yml`: tags `v*`

1. `dist`: fails unless the tag equals `v` + `version` in `pyproject.toml`; builds sdist + wheel.
2. `github-release`: creates the GitHub Release for the tag with the distributions attached and generated notes
   (marked pre-release for PEP 440 `a` / `b` / `rc` / `dev` versions).
3. `image`: builds the CPU image, smoke-tests it, pushes `ghcr.io/<owner>/camlog:<version>`, `:<major>.<minor>`
   and `:latest` with `GITHUB_TOKEN` (`packages: write`). A pre-release gets only its `:<version>` tag.
4. `pypi`: trusted publishing (OIDC), **off**. It runs only if the repository variable `PUBLISH_TO_PYPI` is `true`;
   the steps to enable it are in the comment above the job. Not before `cameralogbench` is installable from PyPI
   (see `docs/TODO.md`).

To release: bump `version` in `pyproject.toml`, merge, then `git tag v<version> && git push origin v<version>`.

## `pages.yml`: manual only

Deploys the project page (`docs/site/`) to GitHub Pages. It runs only on `workflow_dispatch` and is meant for when
the repository is public: Pages on a private repository needs a paid plan, and the page would link to code nobody
can open. To enable it: Settings -> Pages -> Source "GitHub Actions", then Actions -> Pages -> Run workflow.

1. `build`: fails if the committed `docs/site/` differs from `python scripts/build_site.py --check`; copies `docs/`
   into the artifact with the page rebuilt under `site/` with `--repo-url` (Markdown and code links go to the
   repository, since Pages serves Markdown as plain text), and adds a root `index.html` that redirects to `site/`.
   The check covers `data.json` / `data.js` (the charts' data) too; `app.js` and `style.css` are copied as they are.
   It needs only PyYAML (and pytest for the shared number resolver): the curve samples and trace excerpts that need
   `cameralogbench` or the recorded traces are committed in `docs/stats/site_*.json` (`scripts/site_extras.py`).
2. `deploy`: `actions/deploy-pages` with `pages: write` and `id-token: write` for this job only.

`ci_local.sh` does not replay it (it deploys; there is nothing to check locally beyond `tests/test_site.py`).

## Run the CI locally: `scripts/ci_local.sh`

Actions results are only visible on GitHub. `scripts/ci_local.sh` replays the workflows on a Linux machine with
bash, git, Python 3 and network access. It needs no Docker daemon and no GitHub token.

```bash
scripts/ci_local.sh                  # every job, on HEAD + the uncommitted changes (= the next commit)
scripts/ci_local.sh --head           # committed HEAD only
scripts/ci_local.sh lint test:3.10   # some jobs: lint, test, test:<python>, changes, docker, release-dist, actionlint
CAMLOG_CI_DIR=/scratch/ci scripts/ci_local.sh   # scratch directory (the default is set at the top of the script)
```

The job steps are not copied into the script. `scripts/ci_local_render.py` renders each job of the workflow files
(and the `Dockerfile`) as bash, so the `run:` lines, the ruff pin, the PyTorch matrix and the CPU wheel index are
CI's own. A construct the renderer cannot replay makes it stop with an error; it never skips a step. That covers
an unknown `uses:` action, an expression without a local value, and an unsupported Dockerfile instruction.
`tests/test_ci_local.py` renders every replayed job, so such a change to a workflow also fails `pytest`.
The script stands in for the runner:

| GitHub | local stand-in |
|---|---|
| runner VM | `env -i` with a scratch `HOME`, `CI=true`, `GITHUB_OUTPUT` / `GITHUB_STEP_SUMMARY` files; nothing of the calling shell leaks in (no `CAMLOG_DATA_ROOT`, no active venv) |
| `actions/checkout` | a fresh clone per job of a snapshot commit (HEAD + uncommitted changes); `fetch-depth` honoured |
| `actions/setup-python` | a fresh venv per job: the host's `pythonX.Y` if present, else `uv python install X.Y` into the scratch directory; pip upgraded |
| `docker/build-push-action` | the Dockerfile replayed in a directory (below) |
| `docker run` | a shim that runs the replayed image's entrypoint with only its `ENV`, from its `WORKDIR` |

The Docker replay builds the context Docker would get (`.dockerignore` applied with moby's matching rules) and
rewrites the container paths (`/opt`, `/app`, `/data`) under the scratch directory. Each `RUN` line runs with
`/bin/sh -c`, against the Python of the base image's tag. A `COPY` source that is missing or docker-ignored
therefore fails, and so do torch / torchvision pins without a wheel for that Python. So does an install that
breaks, or a runtime file the image lacks (the smoke steps run from the image's `WORKDIR`, with only `/app` and
the venv).

Each run adds the `actionlint` check of `make lint-ci`, which is not a CI job, and the `dist` job of `release.yml`
with the tag set to `v<version>`. All of it lives in `CAMLOG_CI_DIR`: the tool venv (PyYAML, uv, actionlint), the
pip and uv caches, the Pythons uv installed, and `jobs/<job>/` with each job's log, workspace, venv and rendered
script. Only paths inside it are ever deleted. A full run took about 10 min on the development machine with warm caches.
Most of that is the Docker replay: the Dockerfile sets `PIP_NO_CACHE_DIR`, so PyTorch is downloaded again on
every run, as in an uncached image build.

What it cannot cover:

- **The real image.** OS packages (`apt-get install git` is only checked to exist on the host), the base image
  (its exact Python patch release and its Debian libraries), file ownership and permissions, and the uid. `id -u`
  is answered from the Dockerfile's `USER`, and `useradd` is not run. The replay runs on the host's glibc, so a
  wheel that needs a newer glibc than `python:3.12-slim` provides would pass here.
- **The runner.** `ubuntu-24.04`'s preinstalled tools and the exact Python patch release `setup-python` picks.
  The `actions/*` caches (pip downloads are cached in the scratch directory instead) and the `type=gha` Docker
  layer cache.
- **GitHub itself.** Triggers, `concurrency`, `if:` conditions between jobs (here the docker job always runs),
  the `changes` diff base (here the merge base with `main`, or `CAMLOG_CI_BASE`), permissions, `GITHUB_TOKEN`,
  artifacts, and every publishing step: the GitHub Release, the GHCR push and PyPI are never replayed.

## Hardening

- Every third-party action is pinned to a full commit SHA (version in a comment); Dependabot bumps them monthly.
- The default token permission is `contents: read`; jobs that need more ask for it (`contents: write` for the
  release, `packages: write` for GHCR, `id-token: write` for PyPI).
- `actions/checkout` runs with `persist-credentials: false`.

Dependabot (`.github/dependabot.yml`) opens one grouped PR per month for pip and one for GitHub Actions. It does
not see the versions pinned inside `run:` steps (ruff, PyTorch) or the Dockerfile `ARG`s; bump those by hand
(`tests/test_ci.py` keeps the CI and Dockerfile PyTorch pins in sync).
