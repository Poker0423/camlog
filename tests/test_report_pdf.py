"""scripts/build_report_pdf.py: docs/report.md -> print HTML -> PDF.

The HTML step runs on tiny fixtures and on the real report (internal links must resolve, no repository-relative
links may reach the PDF). The Chromium step runs only where Playwright and its Chromium are installed.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("markdown_it")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_report_pdf", ROOT / "scripts" / "build_report_pdf.py")
bp = importlib.util.module_from_spec(spec)
sys.modules["build_report_pdf"] = bp
spec.loader.exec_module(bp)

# 1x1 PNG
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d4944415478da63f8ff"
                    "ff3f0005fe02fea7d6a4b60000000049454e44ae426082")
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>'

FIXTURE = """# A title

*byline*

## 1. Introduction

Accuracy 0.230 [0.185, 0.279]<!-- num:acc --> with 80 %, see [the notes](notes.md) and [Doe](#ref-doe2020x).

<!-- BEGIN table:t -->
Source note: `docs/stats/x.json`.

| system | acc |
|---|---|
| a | 0.170 [0.133, 0.211] |
<!-- END table:t -->

*Table 1. Main result.*

![Figure 1. Accuracy with CIs.](figures/acc.png)

## References

- <a id="ref-doe2020x"></a>Doe, J. (2020). A paper.

## Appendix A. More

Text.
"""


@pytest.fixture()
def docs(tmp_path: Path) -> Path:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "acc.png").write_bytes(PNG)
    (tmp_path / "figures" / "acc.svg").write_bytes(SVG)
    return tmp_path


def test_render_html_shapes_tables_figures_links_and_sections(docs: Path) -> None:
    out = bp.render_html(FIXTURE, "body {}", docs)
    assert "<!--" not in out and "<title>A title</title>" in out and "<style>\nbody {}</style>" in out
    # the generated table block: one figure, caption (label, title, source note) above the table
    fig = re.search(r'<figure class="table"><figcaption>(.*?)</figcaption>\n(<table>.*?</table>)', out, re.S)
    assert fig and fig[1].startswith("<strong>Table 1.</strong> Main result.") and "Source note" in fig[1]
    assert "0.170 [0.133,&nbsp;0.211]" in fig[2]
    assert "<em>Table 1." not in out
    # the figure: SVG preferred and inlined, alt text as the caption
    assert '<img src="data:image/svg+xml;base64,' in out and "<figcaption><strong>Figure 1.</strong> Accuracy" in out
    # links: anchors kept, repository files unlinked (a PDF has no repository around it)
    assert '<a href="#ref-doe2020x">Doe</a>' in out and '<span class="repo-file">the notes</span>' in out
    assert "80&nbsp;%" in out
    # sections: GitHub anchor ids, page-break classes, the reference list
    assert '<h2 id="1-introduction">' in out
    assert '<h2 id="references" class="references">' in out and '<ul class="references">' in out
    assert '<h2 id="appendix-a-more" class="appendix first">' in out


def test_render_html_links_repository_files_when_given_a_url(docs: Path) -> None:
    out = bp.render_html(FIXTURE, "", docs, repo_url="https://example.org/camlog/")
    assert '<a href="https://example.org/camlog/blob/main/docs/notes.md">the notes</a>' in out


def test_render_html_refuses_uncaptioned_and_missing_figures(docs: Path) -> None:
    with pytest.raises(SystemExit, match="caption"):
        bp.render_html("![no caption](figures/acc.png)\n", "", docs)
    with pytest.raises(SystemExit, match="missing figure"):
        bp.render_html("![Figure 2. Gone.](figures/gone.png)\n", "", docs)


def test_the_report_renders_with_every_internal_link_resolved() -> None:
    report = (ROOT / "docs" / "report.md").read_text()
    out = bp.render_html(report, "", ROOT / "docs")
    ids = set(re.findall(r'id="([^"]+)"', out))
    hrefs = set(re.findall(r'href="#([^"]+)"', out))
    assert hrefs and hrefs <= ids, sorted(hrefs - ids)
    assert not re.findall(r'href="(?!https?:|#)[^"]*"', out), "a repository-relative link would reach the PDF"
    n_figures = len(re.findall(r"^!\[", report, re.M))
    assert out.count('<figure class="figure">') == n_figures
    n_tables = len(re.findall(r"^\*Table [A-Z]?\d+\.", report, re.M))
    assert out.count('<figure class="table">') == n_tables


# ---------------------------------------------------------------- Chromium (skipped where it is not installed)
@pytest.fixture(scope="module")
def chromium() -> None:
    pw = pytest.importorskip("playwright.sync_api")
    try:
        with pw.sync_playwright() as p:
            p.chromium.launch().close()
    except Exception as e:  # browser not installed (`playwright install chromium`) or cannot start here
        pytest.skip(f"Playwright Chromium unavailable: {e}")


def test_print_pdf_writes_a_pdf(chromium: None, docs: Path, tmp_path: Path) -> None:
    pdf = tmp_path / "r.pdf"
    bp.print_pdf(bp.render_html(FIXTURE, (ROOT / "docs" / "report.css").read_text(), docs), pdf)
    assert pdf.read_bytes().startswith(b"%PDF")


def test_print_pdf_fails_on_a_table_wider_than_the_page(chromium: None, tmp_path: Path) -> None:
    wide = "| " + " | ".join(f"`{'x' * 30}{i}`" for i in range(8)) + " |\n|" + "---|" * 8 + "\n"
    page = bp.render_html(wide, (ROOT / "docs" / "report.css").read_text(), tmp_path)
    with pytest.raises(SystemExit, match="wider than the text width"):
        bp.print_pdf(page, tmp_path / "w.pdf")
