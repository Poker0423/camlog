"""Release hygiene: no machine paths, e-mail addresses, credentials, internal names or benchmark data in the repo.

Scans every file that git tracks or would track (untracked but not ignored) for:

- **machine paths**: absolute paths under ``/mnt``, ``/media``, ``/Users`` or ``/home`` (except ``/home/camlog``,
  the user of the Docker image). They are allowed only in the files of ``PATH_ALLOWED``, where each one is a
  documented, overridable default (an environment variable or a CLI flag);
- **e-mail addresses**, except the placeholders and bot addresses of ``EMAIL_ALLOWED``;
- **credentials**: API keys and tokens of the common providers, private-key blocks, and assignments such as
  ``api_key = "..."`` with a literal value;
- **internal names** of the development machine's other projects and tooling (``INTERNAL``), allowed only in the
  provenance files of ``INTERNAL_ALLOWED``;
- **benchmark data**: CameraLogBench is CC BY-NC 4.0, so no split files, frames or annotations (``BENCH_DATA``),
  and media files only in the directories of ``MEDIA_ALLOWED``;
- **file size**: a file above ``WARN_BYTES`` is reported as a warning (it is not a finding), one above
  ``MAX_BYTES`` is a finding (GitHub rejects files above 100 MB and warns above 50 MB).

``--history`` instead scans every blob in the git history (all refs) and every commit message, and reports what it
finds without failing on the machine paths and internal names of old revisions: history is never rewritten by a
tool, only by the author (docs/RELEASE_CHECKLIST.md). It exits 1 only for credentials, e-mail addresses and blobs
above ``MAX_BYTES``.

Usage:
    python scripts/check_hygiene.py              # exit 1 and list the findings if anything is found
    python scripts/check_hygiene.py --history    # report on the whole git history
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# file glob -> why a machine path is allowed there (each path in it must be an overridable default)
PATH_ALLOWED = {
    "scripts/make_demo_examples.py": "default of --hdri-root / CAMLOG_HDRI_ROOT (module docstring)",
    "scripts/ci_local.sh": "default of CAMLOG_CI_DIR, the scratch directory (header comment, docs/CI.md)",
    "scripts/legacy/*.sh": "provenance of the recorded runs; defaults of CAMLOG_ROOT etc. (scripts/legacy/README.md)",
}
# file glob -> why the development machine's internal names may appear there
INTERNAL_ALLOWED = {
    "scripts/legacy/*.sh": "provenance of the recorded runs: the CLI install they used (scripts/legacy/README.md)",
    "docs/dev/*": "notes on the development process that produced the repository",
    "scripts/check_hygiene.py": "the pattern itself",
}
# names of the development machine's other projects and tooling; they mean nothing to a reader of the repo
INTERNAL = re.compile(r"(?i)\b(?:robodojo|devloop|ssh5090)\b")
# CameraLogBench (CC BY-NC 4.0) is downloaded by scripts/download_data.py, never committed
BENCH_DATA = ("splits/*", "data/*", "data_train/*", "*CameraLogBench*", "*/frames/real/*", "*/frames/synthetic/*",
              "*annotations*.json*")
MEDIA = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif", "*.mp4", "*.mov", "*.tif", "*.tiff", "*.exr", "*.dng",
         "*.npz", "*.npy")
MEDIA_ALLOWED = ("docs/figures/*", "docs/demo/*", "camlog/demo/examples/*")
# bot and GitHub noreply addresses, documentation placeholders, and git's SSH remote user
EMAIL_ALLOWED = re.compile(r"(noreply@[\w.-]+|[\w.+-]+@users\.noreply\.github\.com|[\w.+-]+@example\.(com|org)"
                           r"|git@github\.com)$", re.I)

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
WARN_BYTES = 5_000_000
MAX_BYTES = 50_000_000
SECRET_KINDS = frozenset(SECRETS)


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


def _matches(rel: str, patterns: dict[str, str] | tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(rel, pattern) for pattern in patterns)


def path_allowed(rel: str) -> bool:
    """True if machine paths are a documented default in this file (see ``PATH_ALLOWED``)."""
    return _matches(rel, PATH_ALLOWED)


def scan_text(rel: str, text: str) -> list[Finding]:
    """The findings of one file's text; ``rel`` decides whether machine paths and internal names are allowed."""
    findings = []
    allow_paths, allow_internal = path_allowed(rel), _matches(rel, INTERNAL_ALLOWED)
    for no, line in enumerate(text.splitlines(), 1):
        if not allow_paths:
            findings += [Finding(rel, no, "machine path", m) for m in MACHINE_PATH.findall(line)]
        if not allow_internal:
            findings += [Finding(rel, no, "internal name", m) for m in INTERNAL.findall(line)]
        findings += [Finding(rel, no, "e-mail address", m) for m in EMAIL.findall(line) if not EMAIL_ALLOWED.match(m)]
        for kind, pattern in SECRETS.items():
            findings += [Finding(rel, no, kind, m.group(0)[:12] + "...") for m in pattern.finditer(line)]
    return findings


def scan_path(rel: str, size: int) -> list[Finding]:
    """Findings that depend only on a file's path and size: benchmark data, stray media, oversized files."""
    findings = []
    if _matches(rel, BENCH_DATA):
        findings.append(Finding(rel, 0, "benchmark data", "CameraLogBench is CC BY-NC 4.0: never commit it"))
    elif _matches(rel, MEDIA) and not _matches(rel, MEDIA_ALLOWED):
        findings.append(Finding(rel, 0, "media outside " + ", ".join(MEDIA_ALLOWED), "check its source and licence"))
    if size > MAX_BYTES:
        findings.append(Finding(rel, 0, f"file > {MAX_BYTES // 1_000_000} MB", f"{size / 1e6:.1f} MB"))
    return findings


def scan_blob(rel: str, data: bytes) -> list[Finding]:
    """The text findings of one file's bytes; binary files (a NUL byte near the start) have none."""
    if len(data) > MAX_BYTES or b"\0" in data[:8192]:
        return []  # binary: images, videos, the coverage database
    return scan_text(rel, data.decode("utf-8", errors="replace"))


def scan(root: Path = ROOT, files: list[str] | None = None) -> list[Finding]:
    """The findings of every file under ``root``: its path and size, and its text unless it is binary."""
    findings = []
    for rel in repo_files(root) if files is None else files:
        p = root / rel
        findings += scan_path(rel, p.stat().st_size)
        if p.stat().st_size <= MAX_BYTES:
            findings += scan_blob(rel, p.read_bytes())
    return findings


def large_files(root: Path = ROOT, files: list[str] | None = None) -> list[tuple[str, int]]:
    """(path, bytes) of the files above ``WARN_BYTES``, largest first: a warning, not a finding."""
    sizes = [(rel, (root / rel).stat().st_size) for rel in (repo_files(root) if files is None else files)]
    return sorted(((rel, n) for rel, n in sizes if n > WARN_BYTES), key=lambda x: -x[1])


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=root, input=stdin, capture_output=True, check=True).stdout


def history_blobs(root: Path = ROOT) -> list[tuple[str, str, int]]:
    """(sha, first path seen, bytes) of every blob reachable from any ref, each blob once."""
    seen: dict[str, str] = {}
    for line in _git(root, "rev-list", "--objects", "--all").decode().splitlines():
        sha, _, path = line.partition(" ")
        seen.setdefault(sha, path)
    batch = _git(root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                 stdin="\n".join(seen).encode()).decode()
    return [(sha, seen[sha], int(n)) for sha, kind, n in (r.split() for r in batch.splitlines()) if kind == "blob"]


def scan_history(root: Path = ROOT) -> tuple[list[Finding], list[tuple[str, int]]]:
    """Findings in every blob of the git history and in every commit message, plus the blobs above WARN_BYTES.

    A blob's findings name it ``path@sha7`` (the first path it was seen under). Path and size checks use the same
    rules as :func:`scan`; text checks skip blobs above ``MAX_BYTES``."""
    findings, large = [], []
    for sha, path, size in history_blobs(root):
        rel = f"{path}@{sha[:7]}"
        findings += [Finding(rel, f.line, f.kind, f.text) for f in scan_path(path, size)]
        if size > WARN_BYTES:
            large.append((rel, size))
        if size <= MAX_BYTES:
            text = scan_blob(path, _git(root, "cat-file", "blob", sha))
            findings += [Finding(rel, f.line, f.kind, f.text) for f in text]
    log = _git(root, "log", "--all", "--format=%H%x00%B%x01").decode("utf-8", errors="replace")
    for entry in filter(str.strip, log.split("\x01")):
        sha, _, msg = entry.strip().partition("\0")
        findings += [Finding(f"commit {sha[:7]}", f.line, f.kind, f.text) for f in scan_text("COMMIT_MSG", msg)]
    return findings, sorted(large, key=lambda x: -x[1])


def history_failures(findings: list[Finding]) -> list[Finding]:
    """The history findings that matter even in old revisions: credentials, e-mails, blobs above MAX_BYTES."""
    return [f for f in findings if f.kind in SECRET_KINDS or f.kind == "e-mail address" or f.kind.startswith("file >")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this script's repo)")
    ap.add_argument("--history", action="store_true",
                    help="scan every blob and commit message in the git history instead (report only)")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if a.history:
        findings, large = scan_history(root)
        failures = history_failures(findings)
        for f in failures:
            print(f)
        by_kind = Counter(f.kind for f in findings if f not in failures)
        for kind, n in sorted(by_kind.items()):
            files = sorted({f.file.split("@")[0] for f in findings if f.kind == kind})
            print(f"info: {n} {kind} finding(s) in old revisions of: {', '.join(files)}")
        for rel, n in large:
            print(f"warning: blob above {WARN_BYTES // 1_000_000} MB: {rel} ({n / 1e6:.1f} MB)")
        print(f"{len(history_blobs(root))} blobs scanned, {len(failures)} failures, "
              f"{sum(by_kind.values())} informational findings", file=sys.stderr)
        return 1 if failures else 0
    findings = scan(root)
    for f in findings:
        print(f)
    for rel, n in large_files(root):
        print(f"warning: file above {WARN_BYTES // 1_000_000} MB: {rel} ({n / 1e6:.1f} MB)")
    print(f"{len(repo_files(root))} files scanned, {len(findings)} findings", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
