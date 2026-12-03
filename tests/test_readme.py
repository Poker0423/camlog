"""The top-level docs stay true: links resolve, and the README's numbers match the generated statistics.

The README copies numbers from `docs/stats/*.md` (written by `camlog.analysis` / `camlog.selective`). These
tests fail when a link target is moved or a statistic is regenerated without updating the README, so the
front page cannot drift from the recorded results.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
TOP_DOCS = [README, ROOT / "CONTRIBUTING.md", ROOT / "CHANGELOG.md"]
STATS = sorted((ROOT / "docs" / "stats").glob("*.md"))

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
# a full decimal number with 3-4 decimals (the precision of the statistics tables), sign excluded
NUMBER = re.compile(r"(?<![\d.])\d+\.\d{3,4}(?![\d.])")
CI_TRIPLE = re.compile(r"[+-]?\d\.\d{3} \[[+-]?\d\.\d{3}, [+-]?\d\.\d{3}\]")
CODE_PATH = re.compile(r"`([A-Za-z0-9_.\-]+/[A-Za-z0-9_./\-]*)`")


def _visible(md: str) -> str:
    """Markdown without HTML comments and fenced code blocks (what GitHub renders as text and links)."""
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    return re.sub(r"^```.*?^```", "", md, flags=re.S | re.M)


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(md_file: Path) -> set[str]:
    body = re.sub(r"^```.*?^```", "", md_file.read_text(), flags=re.S | re.M)
    return {_slug(m) for m in re.findall(r"^#{1,6}\s+(.+?)\s*$", body, flags=re.M)}


def _stats_row(system: str) -> str:
    """The row of a system in the accuracy table of docs/stats/test.md."""
    for line in (ROOT / "docs" / "stats" / "test.md").read_text().splitlines():
        if line.startswith(f"| {system} |"):
            return line
    raise AssertionError(f"system {system} has no row in docs/stats/test.md")


@pytest.mark.parametrize("doc", TOP_DOCS, ids=lambda p: p.name)
def test_relative_links_and_anchors_resolve(doc: Path) -> None:
    for target in LINK.findall(_visible(doc.read_text())):
        if re.match(r"[a-z]+:", target):  # http(s), mailto: checked by hand, not offline
            continue
        path, _, anchor = target.partition("#")
        route = re.fullmatch(r"\.\./\.\./actions/workflows/([\w.-]+\.yml)(?:/badge\.svg)?", path)
        if route and doc.parent == ROOT:  # GitHub route /<owner>/<repo>/actions/... (see scripts/check_links.py)
            assert (ROOT / ".github" / "workflows" / route.group(1)).is_file(), f"{doc.name}: no workflow {target}"
            continue
        dest = (doc.parent / path).resolve() if path else doc
        assert dest.exists(), f"{doc.name}: link target {target} does not exist"
        if anchor:
            assert dest.suffix == ".md", f"{doc.name}: anchor on a non-markdown target {target}"
            assert anchor in _anchors(dest), f"{doc.name}: {dest.name} has no heading for #{anchor}"


def test_readme_code_paths_exist() -> None:
    """Repo paths written as code in the README (`tests/expected/`, `camlog/cli.py`, ...) exist."""
    paths = CODE_PATH.findall(_visible(README.read_text()))
    assert paths, "no code-formatted paths found: the pattern is broken"
    for p in paths:
        assert (ROOT / p).exists(), f"README names {p}, which does not exist"


def test_readme_numbers_come_from_the_stats() -> None:
    """Every 3-4 decimal number in the README text appears in a docs/stats table."""
    stats = "\n".join(p.read_text() for p in STATS)
    numbers = NUMBER.findall(_visible(README.read_text()))
    assert len(numbers) > 20, "the README should quote the statistics"
    missing = sorted({n for n in numbers if n not in stats})
    assert not missing, f"README numbers not found in docs/stats/*.md: {missing}"


def test_readme_estimates_with_cis_are_quoted_verbatim() -> None:
    """Every 'estimate [low, high]' in the README is one estimate with its own CI in docs/stats.

    Stricter than the number check: a changed estimate keeps failing even if the new value happens to occur
    somewhere else in the tables. Paired differences are tabulated as `| diff | [low, high] |`, so the cell
    border between estimate and CI is removed before matching.
    """
    stats = "\n".join(p.read_text() for p in STATS).replace(" | [", " [")
    triples = CI_TRIPLE.findall(_visible(README.read_text()))
    assert len(triples) >= 8, "the README should quote estimates with their CIs"
    missing = [t for t in triples if t not in stats]
    assert not missing, f"README estimates with CIs not found verbatim in docs/stats/*.md: {missing}"


def test_readme_results_table_matches_the_stats_rows() -> None:
    """Each results-table row quotes only numbers from the same system's row in docs/stats/test.md."""
    rows = [ln for ln in README.read_text().splitlines() if re.match(r"\| .+ \(`[a-z]+:[a-z_]+`\) \|", ln)]
    assert len(rows) >= 5, "results table not found"
    for row in rows:
        system = re.search(r"\(`([a-z]+:[a-z_]+)`\)", row).group(1)
        source = _stats_row(system)
        cells = [c.strip().strip("*") for c in row.strip("|").split("|")[1:]]  # **bold** marks the best row
        for cell in cells:
            assert cell, f"{system}: empty cell in the README results table"
            assert cell in source, f"{system}: README cell {cell!r} is not in its docs/stats/test.md row"


def test_citation_file_is_valid_and_cites_the_benchmark() -> None:
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    for key in ("cff-version", "message", "title", "authors", "version", "license"):
        assert cff.get(key), f"CITATION.cff lacks {key}"
    assert cff["license"] == "Apache-2.0"
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), flags=re.M).group(1)
    assert str(cff["version"]) == version, "CITATION.cff and pyproject.toml disagree on the version"
    bench = cff["references"][0]
    readme = README.read_text()
    assert bench["title"] in readme, "the README's benchmark citation has a different title"
    assert "2611.32172" in bench["url"] and "2611.32172" in readme
    families = [a["family-names"] for a in bench["authors"]]
    bib_authors = re.search(r"author = \{(.+?)\},", readme).group(1).split(" and ")
    assert families == [a.split(",")[0] for a in bib_authors], "author lists of README and CITATION.cff differ"


def test_changelog_version_matches_the_package() -> None:
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), flags=re.M).group(1)
    assert f"## [{version}]" in (ROOT / "CHANGELOG.md").read_text()
