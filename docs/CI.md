# CI/CD

Two GitHub Actions workflows plus Dependabot. Only the built-in `GITHUB_TOKEN` is used: there are no secrets.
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

## Hardening

- Every third-party action is pinned to a full commit SHA (version in a comment); Dependabot bumps them monthly.
- The default token permission is `contents: read`; jobs that need more ask for it (`contents: write` for the
  release, `packages: write` for GHCR, `id-token: write` for PyPI).
- `actions/checkout` runs with `persist-credentials: false`.

Dependabot (`.github/dependabot.yml`) opens one grouped PR per month for pip and one for GitHub Actions. It does
not see the versions pinned inside `run:` steps (ruff, PyTorch) or the Dockerfile `ARG`s; bump those by hand
(`tests/test_ci.py` keeps the CI and Dockerfile PyTorch pins in sync).
