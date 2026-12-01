"""Static checks of the Dockerfile against the repository (no Docker daemon needed).

The image is only built in CI, so these catch the mistakes that would break that build or silently change what
the image contains: a COPY of a missing or docker-ignored path, extras or pins that disagree with pyproject.toml,
a benchmark commit that differs from the Makefile's.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

tomllib = pytest.importorskip("tomllib")  # Python >= 3.11

ROOT = Path(__file__).resolve().parents[1]


def _instructions() -> list[tuple[str, str]]:
    """(INSTRUCTION, arguments) of the Dockerfile, continuation lines joined, comments dropped."""
    lines = [ln for ln in (ROOT / "Dockerfile").read_text().splitlines() if not ln.lstrip().startswith("#")]
    text = re.sub(r"\\\n", " ", "\n".join(lines))
    out = []
    for ln in text.splitlines():
        if ln.strip():
            word, _, rest = ln.strip().partition(" ")
            out.append((word.upper(), rest.strip()))
    return out


def _args() -> dict[str, str]:
    return dict(rest.split("=", 1) for ins, rest in _instructions() if ins == "ARG" and "=" in rest)


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _copy_sources() -> list[str]:
    """Sources of the COPY instructions that read the build context (not --from=<stage>)."""
    srcs = []
    for ins, rest in _instructions():
        if ins != "COPY":
            continue
        words = shlex.split(rest)
        if any(w.startswith("--from") for w in words):
            continue
        srcs += [w for w in words if not w.startswith("--")][:-1]   # the last word is the destination
    return srcs


def test_copy_sources_exist_and_are_not_dockerignored():
    allowed = [ln[1:].rstrip("/") for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.startswith("!")]
    srcs = _copy_sources()
    assert srcs, "no COPY from the build context found"
    for src in srcs:
        assert (ROOT / src).exists(), f"COPY source {src} does not exist"
        assert any(src == a or src.startswith(a + "/") for a in allowed), f"{src} is excluded by .dockerignore"


def test_benchmark_commit_matches_makefile():
    make = re.search(r"^BENCH_REF\s*\?=\s*(\S+)", (ROOT / "Makefile").read_text(), re.M)
    assert make and _args()["BENCH_REF"] == make.group(1)


def test_extras_and_torch_pins_match_pyproject():
    extras = _pyproject()["project"]["optional-dependencies"]
    wanted = _args()["CAMLOG_EXTRAS"].split(",")
    assert set(wanted) <= set(extras), f"unknown extras {set(wanted) - set(extras)}"
    assert "model" in wanted, "`camlog predict` needs the model extra (PyTorch)"
    pins = {"torch": _args()["TORCH_VERSION"], "torchvision": _args()["TORCHVISION_VERSION"]}
    for req in extras["model"]:
        name, spec = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)", req).groups()
        assert Version(pins[name]) in SpecifierSet(spec), f"{name}=={pins[name]} violates {req}"
    assert "/whl/cpu" in _args()["TORCH_INDEX"], "torch must come from the CPU wheel index"


def test_entrypoint_and_non_root_user():
    ins = _instructions()
    final = ins[max(i for i, (w, _) in enumerate(ins) if w == "FROM"):]
    assert ("ENTRYPOINT", '["camlog"]') in final
    assert "camlog" in _pyproject()["project"]["scripts"]
    users = [rest for w, rest in final if w == "USER"]
    assert users and users[-1].split(":")[0] not in ("0", "root")
