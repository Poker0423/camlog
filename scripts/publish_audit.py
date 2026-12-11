"""Pre-publication audit: a broader, report-only scan of the working tree and of every blob in the git history.

``scripts/check_hygiene.py`` is the CI gate: it fails on what must never be committed. This script is the
release manager's one-off look before the repository is made public (docs/PUBLISH_READINESS.md). It scans for
more kinds of identifying text, also inside binary files (PDF streams, image and video metadata), and never
fails: it counts matches per pattern and gives example files, for a human to judge.

Patterns:

- the credential, e-mail and internal-name patterns of ``check_hygiene`` (e-mails split into allowed
  noreply/placeholder ones and all others), plus HTTP ``Authorization`` headers;
- IPv4 addresses (loopback and bind-all addresses counted apart), ssh ports and ssh host aliases, host names in
  private DNS zones (``.local``, ``.lan``, ``.internal``, ...);
- machine paths: ``/mnt``, ``/media``, ``/root``, ``/home`` (except ``/home/camlog``, the Docker image's user),
  ``/Users``, ``~/.dotfiles``;
- names given at run time (``--name``, ``--names-file``, ``--names-dir``): host names, colleagues' or other
  projects' directory names. They are never stored in the repository; the output shows them only with
  ``--show-names``, otherwise as ``name#<n>``.

Each blob of the history is scanned once (``git rev-list --objects --all``), so a line that survives many
revisions of a file counts once per distinct blob. Commit messages and author/committer identities are scanned
too. Matches in binary files (and in the base64 ciphertext of ``*.sealed`` records) are counted under their own
``(binary)`` kinds: short patterns match the printable runs of compressed or random data by chance. This file is
skipped, since it contains the patterns.

Usage:
    python scripts/publish_audit.py --out runs/analysis/publish_audit/audit.json \\
        --names-dir /mnt --name "$(hostname)"
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hygiene as hygiene  # noqa: E402  (a sibling script, not a package)

ROOT = Path(__file__).resolve().parents[1]

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PATTERNS: dict[str, re.Pattern[str]] = {
    **{f"credential: {k}": p for k, p in hygiene.SECRETS.items()},
    "credential: authorization header": re.compile(r"(?i)\bauthorization:\s*(?:bearer|basic|token)\s+[\w.~+/=-]{8,}"),
    "e-mail": hygiene.EMAIL,
    "internal tool name": hygiene.INTERNAL,
    "ipv4": re.compile(rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w.])"),
    "ssh port": re.compile(r"\bssh\b[^\n]{0,80}?\s-p\s*\d{2,5}\b|^\s*Port\s+\d{2,5}\b|ssh://[\w.@-]+:\d+", re.M),
    # scp-style remotes (a user, an ssh alias, then a path or owner/repo.git), ssh config entries
    "ssh host alias": re.compile(r"\b[A-Za-z_][\w.-]*@(?!github\.com\b)[A-Za-z][\w-]*(?:\.[\w-]+)*:"
                                 r"(?=[~/]|[\w.-]+/[\w.-]+\.git\b)"
                                 r"|\bProxy(?:Command|Jump)\b|^\s*Host\s+[\w.-]+\s*$", re.M),
    "private host name": re.compile(r"\b[\w-]+\.(?:local|lan|internal|intranet|corp|home\.arpa)\b"),
    # unlike check_hygiene, a path after "-" counts too: ${VAR:-/mnt/...} defaults are reported, not excused
    "machine path": re.compile(r"(?<![\w./~])(?:/(?:mnt|media|Users)/[\w.-]+|/home/(?!camlog\b)[\w.-]+"
                               r"|/root\b(?:/[\w.-]+)?)|~/\.[\w.-]+"),
}
LOCAL_IP = {"127.0.0.1", "0.0.0.0"}  # loopback / bind-all: not identifying
BINARY_HINT = b"\0"
CIPHERTEXT = (".sealed",)  # base64 AES-GCM records (camlog/results.py): text, but random like a binary
SKIP = {"scripts/publish_audit.py"}  # the patterns themselves


@dataclass
class Tally:
    """Matches of one pattern: total count, distinct matched strings, and the files they were found in."""

    count: int = 0
    strings: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    files: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, file: str, text: str) -> None:
        self.count += 1
        self.strings[text] += 1
        self.files[file] += 1

    def summary(self, examples: int = 5) -> dict:
        top = sorted(self.files.items(), key=lambda kv: (-kv[1], kv[0]))
        commits = sum(f.startswith("commit ") for f in self.files)
        return {"matches": self.count, "distinct": len(self.strings), "files": len(self.files) - commits,
                "commit_messages": commits,
                "example_files": [f for f, _ in top[:examples]],
                "strings": dict(sorted(self.strings.items(), key=lambda kv: (-kv[1], kv[0])))}


def name_pattern(names: list[str]) -> tuple[list[str], re.Pattern[str] | None]:
    """The run-time names (3+ characters, deduplicated case-insensitively) and one word-bounded,
    case-insensitive pattern matching any of them (longest first, so ``abc_x`` wins over ``abc``)."""
    canon: dict[str, str] = {}
    for n in (n.strip() for n in names):
        if len(n) >= 3:
            canon.setdefault(n.lower(), n)
    if not canon:
        return [], None
    alts = "|".join(re.escape(n) for n in sorted(canon, key=lambda n: (-len(n), n)))
    return sorted(canon.values()), re.compile(rf"(?i)(?<![A-Za-z0-9])(?:{alts})(?![A-Za-z0-9])")


def names_from_dirs(dirs: list[Path]) -> list[str]:
    """The entry names of each directory (the other users and projects on a shared machine)."""
    return [p.name for d in dirs if d.is_dir() for p in d.iterdir()]


def printable(data: bytes) -> str:
    """The printable ASCII runs of 4+ bytes of a binary, one per line (what ``strings`` shows)."""
    return "\n".join(m.decode("ascii") for m in re.findall(rb"[\x20-\x7e]{4,}", data))


def pdf_text(data: bytes) -> str:
    """The printable runs of a PDF and of its inflated FlateDecode streams (where metadata and page text hide)."""
    parts = [printable(data)]
    for m in re.finditer(rb"stream\r?\n", data):
        end = data.find(b"endstream", m.end())
        if end < 0:
            continue
        try:
            parts.append(printable(zlib.decompress(data[m.end():end])))
        except zlib.error:
            pass
    return "\n".join(parts)


def blob_text(path: str, data: bytes) -> tuple[str, bool]:
    """Searchable text of a file and whether it is binary: UTF-8 for text, inflated streams for PDFs, printable
    runs of other binaries (image/video metadata, sealed records)."""
    if path.lower().endswith(".pdf"):
        return pdf_text(data), True
    if BINARY_HINT in data[:8192] or path.endswith(CIPHERTEXT):
        return printable(data), True
    return data.decode("utf-8", errors="replace"), False


class Audit:
    """Accumulates the tallies of one scan target (the working tree or the history)."""

    def __init__(self, names: list[str], pattern: re.Pattern[str] | None) -> None:
        self.names, self.name_re = names, pattern
        self.canon = {n.lower(): n for n in names}
        self.tallies: dict[str, Tally] = defaultdict(Tally)
        self.scanned = 0

    def scan(self, file: str, text: str, binary: bool = False) -> None:
        """Tally every match in ``text``; matches in binary files get their own " (binary)" kinds, since the
        printable runs of compressed data match short patterns by chance."""
        self.scanned += 1
        tag = " (binary)" if binary else ""
        for kind, pattern in PATTERNS.items():
            for m in pattern.finditer(text):
                s = m.group(0)
                if kind == "e-mail":
                    kind_ = "e-mail (noreply/placeholder)" if hygiene.EMAIL_ALLOWED.match(s) else "e-mail (other)"
                elif kind == "ipv4":
                    kind_ = "ipv4 (loopback/any)" if s in LOCAL_IP else "ipv4 (other)"
                else:
                    kind_ = kind
                self.tallies[kind_ + tag].add(file, s if not kind.startswith("credential") else s[:10] + "...")
        if self.name_re is not None:
            for m in self.name_re.finditer(text):
                name = self.canon[m.group(0).lower()]
                self.tallies[f"name: {name}{tag}"].add(file, name)

    def report(self, show_names: bool) -> dict:
        out, aliases = {}, {name: f"name#{i}" for i, name in enumerate(self.names)}
        for kind in sorted(self.tallies):
            summary = self.tallies[kind].summary()
            if kind.startswith("name: ") and not show_names:
                name, binary, _ = kind[6:].partition(" (binary)")
                kind = "name: " + aliases[name] + binary
                summary["strings"] = {kind[6:]: summary["matches"]}
            out[kind] = summary
        return {"scanned": self.scanned, "patterns": out}


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=root, input=stdin, capture_output=True, check=True).stdout


def scan_tree(root: Path, audit: Audit) -> None:
    """Every file git tracks or would track, text and binary."""
    for rel in (r for r in hygiene.repo_files(root) if r not in SKIP):
        audit.scan(rel, *blob_text(rel, (root / rel).read_bytes()))


def scan_history(root: Path, audit: Audit, ref: str = "--all") -> dict:
    """Every blob reachable from ``ref`` (once each), every commit message and identity. Returns ref statistics."""
    objects = _git(root, "rev-list", "--objects", ref).decode().splitlines()
    first_path: dict[str, str] = {}
    for line in objects:
        sha, _, path = line.partition(" ")
        first_path.setdefault(sha, path)
    sizes = _git(root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                 stdin="\n".join(first_path).encode()).decode().splitlines()
    blobs = [sha for sha, kind, _ in (r.split() for r in sizes) if kind == "blob"]
    for sha in blobs:
        path = first_path[sha]
        if path in SKIP:
            continue
        audit.scan(f"{path}@{sha[:7]}", *blob_text(path, _git(root, "cat-file", "blob", sha)))
    log = _git(root, "log", ref, "--format=%H%x00%an <%ae>%x00%cn <%ce>%x00%B%x01").decode("utf-8", "replace")
    commits = 0
    for entry in filter(str.strip, log.split("\x01")):
        sha, author, committer, msg = entry.strip().split("\0", 3)
        audit.scan(f"commit {sha[:7]}", f"{author}\n{committer}\n{msg}")
        commits += 1
    return {"ref": ref, "commits": commits, "blobs": len(blobs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this script's repo)")
    ap.add_argument("--ref", default="--all", help="history to scan: --all (default) or a ref such as origin/main")
    ap.add_argument("--name", action="append", default=[], help="extra name to look for (repeatable)")
    ap.add_argument("--names-file", type=Path, help="file with one extra name per line")
    ap.add_argument("--names-dir", type=Path, action="append", default=[],
                    help="add the entry names of this directory (repeatable), e.g. a shared machine's /mnt")
    ap.add_argument("--show-names", action="store_true", help="print the run-time names instead of name#<n>")
    ap.add_argument("--out", type=Path, help="write the full JSON report here")
    a = ap.parse_args(argv)
    names = a.name + names_from_dirs(a.names_dir)
    if a.names_file:
        names += a.names_file.read_text().splitlines()
    names, pattern = name_pattern(names)
    tree, hist = Audit(names, pattern), Audit(names, pattern)
    scan_tree(a.root, tree)
    meta = scan_history(a.root, hist, a.ref)
    report = {"tree": tree.report(a.show_names), "history": {**meta, **hist.report(a.show_names)},
              "names_checked": len(names)}
    for target in ("tree", "history"):
        print(f"== {target}: {report[target]['scanned']} files/commits scanned")
        for kind, s in report[target]["patterns"].items():
            print(f"  {kind}: {s['matches']} matches, {s['distinct']} distinct, {s['files']} files, "
                  f"{s['commit_messages']} commit messages "
                  f"(e.g. {', '.join(s['example_files'][:3])})")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
