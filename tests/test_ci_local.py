"""The local CI replay (scripts/ci_local.sh + scripts/ci_local_render.py), without network, Docker or venvs.

`ci_local.sh` replays the workflows by rendering them, so the first group of tests is a drift guard: every job it
replays must still render, i.e. a new `uses:` action or an expression without a local value fails here instead of
being silently skipped by the replay. The rest checks the pieces with tiny fixtures: .dockerignore matching
(moby semantics), the Dockerfile replay script, and the bash stand-ins for `COPY` and `docker run`.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SCRIPT = ROOT / "scripts" / "ci_local.sh"
bash_only = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture(scope="module")
def render() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_local_render", ROOT / "scripts" / "ci_local_render.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ci_local_render"] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _runs(workflow: str, job: str) -> list[str]:
    import yaml

    steps = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"][job]["steps"]
    return [s["run"] for s in steps if "run" in s]


# ------------------------------------------------------------------------------------------- drift guard


@pytest.mark.parametrize(("workflow", "job"), [("ci.yml", "lint"), ("ci.yml", "docker"), ("release.yml", "dist")])
def test_replayed_jobs_render_with_their_run_lines_verbatim(render: ModuleType, workflow: str, job: str) -> None:
    script = render.render_job(WORKFLOWS / workflow, job)
    for run in _runs(workflow, job):
        assert f"ci_run {render.shlex.quote(run)}" in script


def test_every_test_matrix_entry_renders_with_its_pins(render: ModuleType) -> None:
    import yaml

    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["test"]
    entries = render.matrix_entries(job)
    assert len(entries) == len(job["strategy"]["matrix"]["include"]) >= 2
    for i, entry in enumerate(entries):
        script = render.render_job(WORKFLOWS / "ci.yml", "test", i)
        assert f"TORCH={entry['torch']} TORCHVISION={entry['torchvision']} ci_run" in script
        assert f'"python-version": "{entry["python"]}"' in script     # setup-python gets the resolved version


def test_changes_job_renders_with_the_local_base(render: ModuleType) -> None:
    script = render.render_job(WORKFLOWS / "ci.yml", "changes",
                               github={"event.pull_request.base.sha": "", "event.before": "abc123"})
    assert "BASE=abc123 IMAGE_PATHS=" in script
    with pytest.raises(render.RenderError, match="no local value"):
        render.render_job(WORKFLOWS / "ci.yml", "changes")


def test_ci_local_replays_every_ci_job() -> None:
    import yaml

    jobs = set(yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"])
    text = SCRIPT.read_text()
    for job in jobs:
        assert f"run_job {job} ci.yml {job}" in text or f"ci.yml {job} --matrix" in text, f"ci.yml job {job}"


def test_unknown_action_and_unresolvable_expression_are_errors(render: ModuleType, tmp_path: Path) -> None:
    wf = tmp_path / "w.yml"
    wf.write_text("jobs:\n  a:\n    steps:\n      - uses: someone/thing@0123\n")
    with pytest.raises(render.RenderError, match="no local stand-in"):
        render.render_job(wf, "a")
    wf.write_text("jobs:\n  a:\n    steps:\n      - run: echo ${{ secrets.X }}\n")
    with pytest.raises(render.RenderError, match="no local value"):
        render.render_job(wf, "a")
    wf.write_text("jobs:\n  a:\n    steps:\n      - run: echo hi\n        if: always()\n")
    with pytest.raises(render.RenderError, match="unsupported keys"):
        render.render_job(wf, "a")


# ------------------------------------------------------------------------------------------- Docker replay


def test_dockerignore_matching_follows_moby(render: ModuleType) -> None:
    rules = render.dockerignore_rules((ROOT / ".dockerignore").read_text())
    included = ["pyproject.toml", "LICENSE", "camlog/cli.py", "camlog/demo/examples/a.webp",
                "docs/stats/selective_test.md", "docs/stats/selective_test.json"]
    excluded = ["tests/test_cli.py", ".git/HEAD", "docs/stats/other.md", "README.md", "camlog/__pycache__/x.pyc",
                "camlog/x.pyc", "camlog/ckpt.pt", "camlog.egg-info/PKG-INFO", "runs/model/a/ckpt.pt"]
    assert [p for p in included if render.is_ignored(p, rules)] == []
    assert [p for p in excluded if not render.is_ignored(p, rules)] == []
    # `**` also matches zero directories; `?` and `[...]` never cross a slash
    rules = render.dockerignore_rules("**/*.log\na?c\n[xy].txt\n")
    assert render.is_ignored("top.log", rules) and render.is_ignored("a/b/c.log", rules)
    assert render.is_ignored("abc", rules) and not render.is_ignored("a/c", rules)
    assert render.is_ignored("x.txt", rules) and not render.is_ignored("z.txt", rules)


def test_copy_context_applies_dockerignore(render: ModuleType, tmp_path: Path) -> None:
    src, dest = tmp_path / "src", tmp_path / "ctx"
    for rel in ("keep/a.py", "keep/__pycache__/a.pyc", "drop/b.py", "top.txt"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("x")
    (src / ".dockerignore").write_text("*\n!keep/\n**/__pycache__\n")
    assert render.copy_context(src, dest) == ["keep/a.py"]
    assert (dest / "keep" / "a.py").is_file() and not (dest / "drop").exists()


def test_repo_dockerfile_renders_to_a_rooted_replay(render: ModuleType) -> None:
    script = render.render_dockerfile((ROOT / "Dockerfile").read_text(), "camlog:ci")
    assert "ci_docker_from python:3.12-slim builder" in script
    assert "python -m venv ${CI_IMG}/opt/venv" in script and " /opt/venv" not in script.split("ci_docker_skip")[0]
    assert "ci_docker_copy camlog \"./camlog\"" in script
    assert "ci_docker_apt git" in script
    image = script.strip().splitlines()[-1]
    assert image.startswith("ci_docker_image camlog:ci python:3.12-slim 1000:1000 ")
    assert '["camlog"]' in image and "GRADIO_ANALYTICS_ENABLED" in image


def test_unsupported_dockerfile_instruction_is_an_error(render: ModuleType) -> None:
    with pytest.raises(render.RenderError, match="ADD"):
        render.render_dockerfile("FROM python:3.12-slim\nADD x /x\n", "t")
    with pytest.raises(render.RenderError, match="exec-form"):
        render.render_dockerfile('FROM python:3.12-slim\nRUN ["echo"]\n', "t")


# ------------------------------------------------------------------------------------------- bash stand-ins


def _bash(snippet: str, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-c", f'source "$0" --lib; {snippet}', str(SCRIPT), *args],
                          env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True, timeout=30)


@bash_only
def test_ci_local_sh_parses() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@bash_only
def test_docker_copy_follows_docker_rules(tmp_path: Path) -> None:
    ctx = tmp_path / "img" / "context"
    (ctx / "pkg" / "sub").mkdir(parents=True)
    (ctx / "pkg" / "sub" / "m.py").write_text("x")
    (ctx / "a.txt").write_text("a")
    (ctx / "b.txt").write_text("b")
    work = tmp_path / "img" / "app"
    work.mkdir()
    env = {"CI_IMG": str(tmp_path / "img"), "CI_JOB": "t"}
    snippet = ('cd "$CI_IMG/app" && ci_docker_copy a.txt b.txt ./d/ && ci_docker_copy pkg ./pkg'
               " && ci_docker_copy a.txt f")
    assert _bash(snippet, env).returncode == 0
    assert (work / "d" / "a.txt").is_file() and (work / "d" / "b.txt").is_file()
    assert (work / "pkg" / "sub" / "m.py").is_file() and (work / "f").read_text() == "a"
    missing = _bash('cd "$CI_IMG/app" && ci_docker_copy nope ./', env)
    assert missing.returncode != 0 and "not in the build context" in missing.stderr


@bash_only
def test_docker_run_shim_uses_the_image_config(tmp_path: Path) -> None:
    img = tmp_path / "image"
    (img / "opt" / "venv" / "bin").mkdir(parents=True)
    (img / "data").mkdir()
    tool = img / "opt" / "venv" / "bin" / "tool"
    tool.write_text('#!/bin/sh\necho "args=$* cwd=$(pwd) flag=$FLAG"\n')
    tool.chmod(0o755)
    conf = (f"IMG_ROOT={img}\nIMG_USER=1000:1000\nIMG_WORKDIR={img}/data\nIMG_ENTRYPOINT=(tool)\n"
            "IMG_CMD=(--help)\nIMG_ENV=('PATH=${CI_IMG}/opt/venv/bin:$PATH' FLAG=on)\n")
    (tmp_path / "image-camlog_ci.sh").write_text(conf)
    env = {"CI_JOB_DIR": str(tmp_path), "SECRET_FROM_HOST": "leak"}
    out = _bash("ci_docker_cli run --rm camlog:ci", env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"args=--help cwd={img}/data flag=on"
    assert _bash("ci_docker_cli run --rm camlog:ci curves", env).stdout.startswith("args=curves ")
    uid = _bash("ci_docker_cli run --rm --entrypoint id camlog:ci -u", env)
    assert uid.stdout.strip() == "1000" and "static" in uid.stderr
    env_out = _bash("ci_docker_cli run --rm --entrypoint env camlog:ci", env).stdout
    assert "SECRET_FROM_HOST" not in env_out and "FLAG=on" in env_out
    assert _bash("ci_docker_cli build .", env).returncode != 0
