"""Release hygiene: no machine paths, e-mail addresses or credentials in the files of the repository.

Scans every text file that git tracks or would track (untracked but not ignored) for:

- **machine paths**: absolute paths under ``/mnt``, ``/media``, ``/Users`` or ``/home`` (except ``/home/camlog``,
  the user of the Docker image). They are allowed only in the files of ``PATH_ALLOWED``, where each one is a
  documented, overridable default (an environment variable or a CLI flag);
- **e-mail addresses**, except the placeholders and bot addresses of ``EMAIL_ALLOWED``;
- **credentials**: API keys and tokens of the common providers, private-key blocks, and assignments such as
  ``api_key = "..."`` with a literal value.

Usage:
    python scripts/check_hygiene.py          # exit 1 and list the findings if anything is found
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# file glob -> why a machine path is allowed there (each path in it must be an overridable default)
PATH_ALLOWED = {
    "camlog/summary.py": "default of --root, used only if that directory exists (documented in --help)",
    "camlog/usage_guard.py": "defaults of CAMLOG_USAGE_PY / CAMLOG_USAGE_CACHE / CAMLOG_STATUS (module docstring)",
    "scripts/make_demo_examples.py": "default of --hdri-root / CAMLOG_HDRI_ROOT (module docstring)",
    "scripts/ci_local.sh": "default of CAMLOG_CI_DIR, the scratch directory (header comment, docs/CI.md)",
    "scripts/legacy/*.sh": "provenance of the recorded runs; defaults of CAMLOG_ROOT etc. (scripts/legacy/README.md)",
}
EMAIL_ALLOWED = re.compile(r"(noreply@[\w.-]+|[\w.+-]+@example\.(com|org)|git@github\.com)$", re.I)

MACHINE_PATH = re.compile(r"(?<![\w./~-])/(?:mnt|media|Users|home)/(?!camlog\b)[\w.-]+")
EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9][\w.+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
SECRETS = {
    "OpenAI / Anthropic key": re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "private key": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "literal secret": re.compile(r"""(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d)\b["']?\s*[:=]\s*["']"""
                                 r"""(?!EMPTY["'])[A-Za-z0-9_\-+/=.]{16,}["']"""),
}
MAX_BYTES = 5_000_000


@dataclass(frozen=True)
class Finding:
    """One hygiene problem in one line of one file."""

    file: str
    line: int
    kind: str
    text: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.kind}: {self.text}"


def repo_files(root: Path = ROOT) -> list[str]:
    """Paths (relative, posix) of the files git tracks or would track; a directory walk without git."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=root, capture_output=True, text=True, check=True).stdout
        return sorted(p for p in out.splitlines() if (root / p).is_file())
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                      if p.is_file() and not skip & set(p.relative_to(root).parts))


def path_allowed(rel: str) -> bool:
    """True if machine paths are a documented default in this file (see ``PATH_ALLOWED``)."""
    return any(fnmatch.fnmatch(rel, pattern) for pattern in PATH_ALLOWED)


def scan_text(rel: str, text: str) -> list[Finding]:
    """The findings of one file's text; ``rel`` decides whether machine paths are allowed in it."""
    findings = []
    allow_paths = path_allowed(rel)
    for no, line in enumerate(text.splitlines(), 1):
        if not allow_paths:
            findings += [Finding(rel, no, "machine path", m) for m in MACHINE_PATH.findall(line)]
        findings += [Finding(rel, no, "e-mail address", m) for m in EMAIL.findall(line) if not EMAIL_ALLOWED.match(m)]
        for kind, pattern in SECRETS.items():
            findings += [Finding(rel, no, kind, m.group(0)[:12] + "...") for m in pattern.finditer(line)]
    return findings


def scan(root: Path = ROOT, files: list[str] | None = None) -> list[Finding]:
    """The findings of every text file under ``root`` (binary and very large files are skipped)."""
    findings = []
    for rel in repo_files(root) if files is None else files:
        p = root / rel
        if p.stat().st_size > MAX_BYTES:
            continue
        data = p.read_bytes()
        if b"\0" in data[:8192]:
            continue  # binary: images, videos, the coverage database
        findings += scan_text(rel, data.decode("utf-8", errors="replace"))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this script's repo)")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    findings = scan(root)
    for f in findings:
        print(f)
    print(f"{len(repo_files(root))} files scanned, {len(findings)} findings", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
