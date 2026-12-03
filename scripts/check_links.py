"""Dead-link check for every markdown file of the repository.

Checks, for each ``*.md`` file that git tracks (or would track: untracked files that are not ignored):

- relative links and images, ``[text](path)``, ``![alt](path)``, reference definitions ``[id]: path`` and HTML
  ``href=`` / ``src=`` attributes: the target file or directory exists;
- anchors, ``path.md#heading`` or ``#heading``: the target markdown file has a heading with that GitHub anchor
  (or an explicit ``id=`` / ``name=`` attribute);
- GitHub routes written relative to the rendered page, ``../../actions/workflows/ci.yml/badge.svg`` from a file
  at the repository root (GitHub shows it under ``/<owner>/<repo>/blob/<branch>/``, so ``../..`` leads to
  ``/<owner>/<repo>/``): the workflow file exists in ``.github/workflows/``. This is how the README shows the CI
  badge without hard-coding the owner;
- with ``--external``, http(s) links answer below HTTP 400 (needs the network, so it is off by default and not
  part of the test suite).

Links inside fenced code blocks, inline code spans and HTML comments are ignored, as GitHub does not render
them as links.

Usage:
    python scripts/check_links.py                 # offline check of all markdown files, exit 1 on a dead link
    python scripts/check_links.py --external      # also request every http(s) link
    python scripts/check_links.py README.md docs  # only these files / directories
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INLINE = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s+<?(\S+?)>?(?:\s+[\"'(].*)?$")
HTML_ATTR = re.compile(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""")
HTML_ID = re.compile(r"""\b(?:id|name)\s*=\s*["']([^"']+)["']""")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(```|~~~)")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
WORKFLOW_ROUTE = re.compile(r"actions/workflows/([\w.-]+\.ya?ml)(?:/badge\.svg)?/?")


@dataclass(frozen=True)
class Problem:
    """One dead link: where it is and why it fails."""

    file: Path
    line: int
    target: str
    reason: str

    def __str__(self) -> str:
        try:
            shown = self.file.relative_to(ROOT)
        except ValueError:
            shown = self.file
        return f"{shown}:{self.line}: {self.target}: {self.reason}"


def _strip_comments(text: str) -> str:
    """Blank out HTML comments but keep their newlines, so line numbers stay right."""
    return re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def _rendered_lines(text: str) -> list[tuple[int, str]]:
    """(line number, text) of the lines GitHub renders as markdown: no code fences, no inline code."""
    out, in_fence = [], False
    for no, line in enumerate(_strip_comments(text).splitlines(), 1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((no, re.sub(r"`[^`]*`", "", line)))
    return out


def slug(heading: str) -> str:
    """GitHub's anchor for a heading text: links reduced to their text, lower case, punctuation dropped."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # [text](url) -> text
    text = re.sub(r"<[^>]+>", "", text)  # inline HTML tags
    text = text.strip().lower().replace("`", "").replace("*", "")
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def anchors(md_file: Path) -> set[str]:
    """Every anchor a markdown file offers: heading slugs (GitHub numbers duplicates -1, -2, ...) and HTML ids."""
    seen: dict[str, int] = {}
    found: set[str] = set()
    in_fence = False
    for line in _strip_comments(md_file.read_text(encoding="utf-8")).splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        found.update(HTML_ID.findall(line))
        m = HEADING.match(line)
        if m:
            s = slug(m.group(1))
            n = seen.get(s, 0)
            seen[s] = n + 1
            found.add(s if n == 0 else f"{s}-{n}")
    return found


def links(md_file: Path) -> Iterable[tuple[int, str]]:
    """(line number, target) of every link and image in the rendered part of a markdown file."""
    for no, line in _rendered_lines(md_file.read_text(encoding="utf-8")):
        for pattern in (INLINE, HTML_ATTR):
            for target in pattern.findall(line):
                yield no, target
        m = REFDEF.match(line)
        if m:
            yield no, m.group(1)


def check_file(md_file: Path, root: Path = ROOT, external: bool = False, timeout: float = 10.0) -> list[Problem]:
    """All dead links of one markdown file. Relative targets resolve against the file; '/x' against ``root``."""
    problems = []
    for no, target in links(md_file):
        if SCHEME.match(target):
            if external and target.startswith(("http://", "https://")):
                reason = _external_problem(target, timeout)
                if reason:
                    problems.append(Problem(md_file, no, target, reason))
            continue  # mailto:, data:, ... and (offline) http(s) are not checked
        path, _, anchor = target.partition("#")
        path = urllib.request.url2pathname(path.split("?", 1)[0])
        if not path:
            dest = md_file
        elif path.startswith("/"):
            dest = root / path.lstrip("/")
        else:
            dest = md_file.parent / path
        route = _github_route(dest, root)
        if route is not None:
            if not (root / ".github" / "workflows" / route).is_file():
                problems.append(Problem(md_file, no, target, f"no workflow .github/workflows/{route}"))
            continue
        if not dest.exists():
            problems.append(Problem(md_file, no, target, "target does not exist"))
            continue
        if anchor:
            if dest.is_dir() or dest.suffix.lower() != ".md":
                continue  # GitHub line anchors (#L10) and anchors into non-markdown files are not checked
            if anchor.lower() not in anchors(dest):
                problems.append(Problem(md_file, no, target, f"no heading or id for #{anchor} in {dest.name}"))
    return problems


def _github_route(dest: Path, root: Path) -> str | None:
    """The workflow file name if ``dest`` is a GitHub Actions route relative to a page of the repository.

    GitHub renders a file at ``/<owner>/<repo>/blob/<branch>/<path>``, so a relative link that climbs exactly two
    levels above the repository root lands on ``/<owner>/<repo>/``. Only the workflow and badge routes are
    recognised; anything else outside the root stays a dead link.
    """
    rel = Path(os.path.relpath(os.path.normpath(dest), os.path.normpath(root))).as_posix()
    if not rel.startswith("../../") or rel.startswith("../../../"):
        return None
    m = WORKFLOW_ROUTE.fullmatch(rel[len("../../"):])
    return m.group(1) if m else None


def _external_problem(url: str, timeout: float) -> str | None:
    """None if the URL answers below 400 (HEAD, then GET if HEAD is refused), else the reason."""
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": "camlog-link-check"})
        try:
            with urllib.request.urlopen(req, timeout=timeout):
                return None
        except urllib.error.HTTPError as e:
            if method == "HEAD" and e.code in (403, 405, 501):
                continue  # some servers refuse HEAD; retry with GET
            return f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return f"unreachable ({type(e).__name__})"
    return "refused HEAD and GET"


def markdown_files(root: Path = ROOT) -> list[Path]:
    """The markdown files git tracks or would track (untracked but not ignored); a directory walk without git."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.md"],
                             cwd=root, capture_output=True, text=True, check=True).stdout
        files = [root / p for p in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", ".venv", "venv", "node_modules", ".pytest_cache", ".ruff_cache"}
        files = [p for p in root.rglob("*.md") if not skip & set(p.relative_to(root).parts)]
    return sorted(p for p in files if p.is_file())


def _expand(paths: list[Path], root: Path) -> list[Path]:
    every = markdown_files(root)
    out = []
    for p in paths:
        p = p.resolve()
        out += [f for f in every if f == p or p in f.parents] if p.is_dir() else [p]
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*", type=Path, help="markdown files or directories (default: the whole repo)")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this script's repo)")
    ap.add_argument("--external", action="store_true", help="also request http(s) links (needs the network)")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per external request (default 10)")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    files = _expand(a.paths, root) if a.paths else markdown_files(root)
    problems = [p for f in files for p in check_file(f, root, a.external, a.timeout)]
    for p in problems:
        print(p)
    print(f"{len(files)} markdown files, {len(problems)} dead links", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
