"""Static checks of the GitHub Actions configuration (no network, no runner).

The workflows only run on GitHub, so these catch the mistakes that would show up there late or not at all: invalid
YAML, a secret other than the built-in GITHUB_TOKEN, an enabled PyPI job, an unpinned action, test pins that drift
from the Dockerfile's, or an image input that the Docker job's paths filter does not watch (the image would then
go untested). actionlint checks the workflow syntax itself (`make lint-ci`).
"""
from __future__ import annotations

import fnmatch
import re
import shlex
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github"
WORKFLOWS = sorted((GITHUB / "workflows").glob("*.yml"))
YAML_FILES = sorted(GITHUB.rglob("*.yml"))


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _on(workflow: dict) -> dict:
    """The `on:` block; YAML 1.1 (PyYAML) reads the bare key `on` as the boolean True."""
    return workflow.get("on", workflow.get(True))


def _workflow(name: str) -> dict:
    return _load(GITHUB / "workflows" / name)


def _steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _dockerfile_args() -> dict[str, str]:
    text = (ROOT / "Dockerfile").read_text()
    return dict(re.findall(r"^ARG (\w+)=(\S+)$", text, flags=re.M))


def _dockerfile_copy_sources() -> list[str]:
    """Sources of the Dockerfile's COPY instructions that read the build context (not --from=<stage>)."""
    srcs = []
    for line in (ROOT / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY ") and "--from" not in line:
            srcs += shlex.split(line)[1:-1]   # the last word is the destination
    return srcs


def test_expected_files_exist():
    names = {p.relative_to(GITHUB).as_posix() for p in GITHUB.rglob("*") if p.is_file()}
    assert {"workflows/ci.yml", "workflows/release.yml", "dependabot.yml", "PULL_REQUEST_TEMPLATE.md",
            "ISSUE_TEMPLATE/bug_report.yml", "ISSUE_TEMPLATE/feature_request.yml"} <= names
    assert "CODEOWNERS" not in names


@pytest.mark.parametrize("path", YAML_FILES, ids=lambda p: p.relative_to(GITHUB).as_posix())
def test_yaml_parses(path):
    assert isinstance(_load(path), dict)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_secret_other_than_github_token(path):
    used = set(re.findall(r"secrets\.(\w+)", path.read_text()))
    assert used <= {"GITHUB_TOKEN"}, f"{path.name} uses secrets {used - {'GITHUB_TOKEN'}}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_actions_pinned_to_commit_sha(path):
    for step in _steps(_load(path)):
        if "uses" in step and not step["uses"].startswith("./"):
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", step["uses"]), f"{step['uses']} is not SHA-pinned"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_default_permissions_read_only(path):
    assert _load(path)["permissions"] == {"contents": "read"}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_has_a_timeout(path):
    for name, job in _load(path)["jobs"].items():
        assert job.get("timeout-minutes"), f"{path.name}: job {name} has no timeout-minutes"


def test_ci_triggers_and_cancels_superseded_runs():
    ci = _workflow("ci.yml")
    assert {"push", "pull_request"} <= set(_on(ci))
    assert ci["concurrency"]["cancel-in-progress"] is True
    assert "github.ref" in ci["concurrency"]["group"]


def test_ci_caches_pip():
    setups = [s for s in _steps(_workflow("ci.yml")) if s.get("uses", "").startswith("actions/setup-python@")]
    assert setups and all(s["with"].get("cache") == "pip" for s in setups)
    # distinct cache keys, so the lint job's small cache cannot shadow the test job's
    assert len({s["with"]["cache-dependency-path"] for s in setups}) == len(setups)


def test_ci_lint_job_checks_markdown_links():
    runs = [s.get("run", "") for s in _workflow("ci.yml")["jobs"]["lint"]["steps"]]
    assert "python scripts/check_links.py" in runs
    assert (ROOT / "scripts" / "check_links.py").is_file()


def test_ci_python_matrix_and_torch_pins_match_dockerfile():
    test = _workflow("ci.yml")["jobs"]["test"]
    matrix = test["strategy"]["matrix"]["include"]
    assert [m["python"] for m in matrix] == ["3.10", "3.12"]
    args = _dockerfile_args()
    recorded = next(m for m in matrix if m["python"] == args["PYTHON_VERSION"])
    assert (recorded["torch"], recorded["torchvision"]) == (args["TORCH_VERSION"], args["TORCHVISION_VERSION"])
    runs = " ".join(s.get("run", "") for s in test["steps"])
    assert "$CPU_TORCH_INDEX" in runs and _workflow("ci.yml")["env"]["CPU_TORCH_INDEX"] == args["TORCH_INDEX"]
    assert "make setup" in runs, "the test job should exercise the documented install"
    assert "--cov=camlog" in runs


def test_ci_docker_job_is_path_filtered_and_smoke_tests_the_cli():
    ci = _workflow("ci.yml")
    docker = ci["jobs"]["docker"]
    assert "needs.changes.outputs.image" in docker["if"]
    filters = yaml.safe_load(ci["jobs"]["changes"]["steps"][-1]["with"]["filters"])["image"]
    watched = _dockerfile_copy_sources() + ["Dockerfile", ".dockerignore", "pyproject.toml"]
    for src in watched:
        probe = src.rstrip("/") + ("/x.py" if (ROOT / src).is_dir() else "")
        assert any(fnmatch.fnmatch(probe, pat) for pat in filters), f"{src} is not in the image paths filter"
    runs = [s.get("run", "") for s in docker["steps"]]
    assert "docker run --rm camlog:ci --help" in runs
    assert "docker run --rm camlog:ci curves" in runs


def test_release_on_version_tags_publishes_ghcr_and_keeps_pypi_off():
    rel = _workflow("release.yml")
    assert _on(rel) == {"push": {"tags": ["v*"]}}
    jobs = rel["jobs"]
    assert jobs["github-release"]["permissions"] == {"contents": "write"}
    assert jobs["image"]["permissions"]["packages"] == "write"
    assert "ghcr.io/" in " ".join(s.get("run", "") for s in jobs["image"]["steps"])
    pypi = jobs["pypi"]
    assert pypi["if"] == "vars.PUBLISH_TO_PYPI == 'true'", "the PyPI job must stay opt-in"
    assert pypi["permissions"] == {"id-token": "write"}       # trusted publishing: OIDC, no token
    publish = [s for s in pypi["steps"] if s.get("uses", "").startswith("pypa/gh-action-pypi-publish@")]
    assert publish and "with" not in publish[0], "no password/token input: trusted publishing only"


def test_dependabot_monthly_for_pip_and_actions():
    updates = _load(GITHUB / "dependabot.yml")["updates"]
    assert {u["package-ecosystem"] for u in updates} == {"pip", "github-actions"}
    assert all(u["schedule"]["interval"] == "monthly" for u in updates)
