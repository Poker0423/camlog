"""Build docs/report.pdf from docs/report.md without TeX: Markdown -> standalone HTML -> PDF in headless Chromium.

The Markdown is what GitHub shows and what the tests check (generated tables, number markers, references); the PDF
is a print rendition of the same file, so it never needs its own edits. Steps:

1. markdown-it-py renders docs/report.md (CommonMark + tables). HTML comments (the number markers and the
   ``BEGIN``/``END`` table fences) are dropped first.
2. The HTML is shaped for print: headings get GitHub's anchor ids (so ``#ref-...`` and section links resolve),
   a generated table block (source note, table(s), ``*Table N. ...*`` line) becomes a ``<figure>`` with the caption
   above, an image with a ``Figure N. ...`` alt text becomes a ``<figure>`` with that caption, the SVG version of a
   figure is used when it exists, and every image is inlined as a data URI. Relative links to repository files are
   kept as plain monospace text, because a PDF has no repository around it (``--repo-url`` links them instead).
3. docs/report.css is inlined, and Playwright's Chromium prints the page to A4 with page numbers and a PDF outline.

Usage:
    python scripts/build_report_pdf.py                       # docs/report.md -> docs/report.pdf
    python scripts/build_report_pdf.py --html /tmp/r.html    # also write the standalone HTML
    python scripts/build_report_pdf.py --preview /tmp/pages  # also render each PDF page to PNG (needs pypdfium2)

Needs the ``report`` extra (``pip install -e ".[report]"``) and ``playwright install chromium``.
"""
from __future__ import annotations

import argparse
import base64
import html
import mimetypes
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_links import slug  # noqa: E402  (GitHub's heading anchors, the same rule the link checker uses)

COMMENT = re.compile(r"<!--.*?-->", re.S)
# a generated table block after rendering: its source note, one or more tables, then the "*Table N. ...*" line
TABLE_BLOCK = re.compile(
    r"<p>((?:(?!</p>).)*)</p>\n((?:<table>.*?</table>\n)+)<p><em>(Table [A-Z]?\d+\.)\s*((?:(?!</p>).)*?)</em></p>",
    re.S)
FIGURE = re.compile(r'<p><img src="([^"]+)" alt="(Figure [A-Z]?\d+\.)\s*([^"]*)" ?/?></p>')
REL_LINK = re.compile(r'<a href="(?!https?:|mailto:|#)([^"]+)">(.*?)</a>', re.S)
WIDE_COLUMNS = 7  # tables with at least this many columns get the smaller "wide" font


def _heading_ids(tokens: list) -> None:
    """Give each heading GitHub's anchor id (duplicates numbered -1, -2, ...) and a class for page breaks."""
    seen: dict[str, int] = {}
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        text = tokens[i + 1].content
        s = slug(text)
        n = seen.get(s, 0)
        seen[s] = n + 1
        tok.attrSet("id", s if n == 0 else f"{s}-{n}")
        if tok.tag == "h2" and text.startswith("Appendix"):
            tok.attrSet("class", "appendix first" if text.startswith("Appendix A") else "appendix")
        elif tok.tag == "h2" and text == "References":
            tok.attrSet("class", "references")


def _data_uri(src: str, base_dir: Path) -> str:
    """The image inlined as a data URI, preferring the SVG next to a PNG (vector figures print sharply)."""
    path = base_dir / src
    svg = path.with_suffix(".svg")
    if path.suffix == ".png" and svg.is_file():
        path = svg
    if not path.is_file():
        raise SystemExit(f"missing figure: {path}")
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _cell(m: re.Match) -> str:
    """A table cell whose bracketed CIs do not break inside: "0.200 [0.121, 0.313]" wraps only before the "["."""
    return re.sub(r"\[[^\]<]*\]", lambda b: b[0].replace(" ", "&nbsp;"), m[0])


def _table_figure(m: re.Match) -> str:
    note, tables, label, title = m.groups()
    tables = re.sub(r"<td>.*?</td>", _cell, tables, flags=re.S)
    tables = "".join(t.replace("<table>", '<table class="wide">', 1)
                     if t.split("</tr>", 1)[0].count("<th") >= WIDE_COLUMNS else t
                     for t in re.findall(r"<table>.*?</table>\n", tables, re.S))
    return (f'<figure class="table"><figcaption><strong>{label}</strong> {title} '
            f'<span class="source">{note}</span></figcaption>\n{tables}</figure>')


def render_html(markdown: str, css: str, base_dir: Path = DOCS, repo_url: str | None = None) -> str:
    """A standalone HTML page (CSS and images inlined) for printing ``markdown``; see the module docstring."""
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": True, "typographer": True}).enable(["table", "smartquotes"])
    tokens = md.parse(COMMENT.sub("", markdown))
    _heading_ids(tokens)
    body = md.renderer.render(tokens, md.options, {})

    body = TABLE_BLOCK.sub(_table_figure, body)
    body = FIGURE.sub(lambda m: (f'<figure class="figure"><img src="{_data_uri(html.unescape(m[1]), base_dir)}" '
                                 f'alt="{m[2]} {m[3]}">'
                                 f"<figcaption><strong>{m[2]}</strong> {m[3]}</figcaption></figure>"), body)
    if re.search(r'<img src="(?!data:)', body):
        raise SystemExit("an image without a 'Figure N.' caption: give it alt text 'Figure N. ...'")
    # the reference list: the <ul> that follows the References heading
    body = re.sub(r'(<h2 id="references" class="references">References</h2>\n)<ul>', r'\1<ul class="references">',
                  body)

    def link(m: re.Match) -> str:
        target, text = m.groups()
        if repo_url:
            return f'<a href="{repo_url.rstrip("/")}/blob/main/docs/{target}">{text}</a>'
        return f'<span class="repo-file">{text}</span>'

    body = REL_LINK.sub(link, body)
    # "80 %" and "384 × 216" do not break at their spaces
    body = re.sub(r"(?<=\d) (?=%|×)|(?<=×) (?=\d)", "&nbsp;", body)
    title = re.search(r"^# (.+)$", markdown, re.M)
    title_text = html.escape(title.group(1)) if title else "Report"
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title_text}</title>\n'
            f"<style>\n{css}</style>\n</head>\n<body>\n{body}</body>\n</html>\n")


# the text width of an A4 page with the 18 mm side margins of docs/report.css, in CSS pixels (96 per inch)
TEXT_WIDTH_PX = round((210 - 2 * 18) / 25.4 * 96)
OVERFLOW_JS = """w => [...document.querySelectorAll('table, figure, img, pre')]
  .filter(e => e.scrollWidth > w + 1 || e.getBoundingClientRect().right > w + 1)
  .map(e => e.tagName.toLowerCase() + ': ' + (e.closest('figure')?.querySelector('figcaption')?.textContent
                                               || e.textContent).trim().slice(0, 60))"""

FOOTER = ('<div style="width:100%;font-size:8pt;text-align:center;color:#555;font-family:serif;">'
          '<span class="pageNumber"></span></div>')


def print_pdf(page_html: str, pdf: Path) -> None:
    """Print a standalone HTML page to an A4 PDF with Playwright's Chromium (margins come from the CSS @page).

    Before printing, the page is laid out at the PDF's text width; a table or figure wider than that fails the
    build instead of being clipped at the page edge.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": TEXT_WIDTH_PX, "height": 1000})
            page.emulate_media(media="print")
            page.set_content(page_html, wait_until="load")
            wide = page.evaluate(OVERFLOW_JS, TEXT_WIDTH_PX)
            if wide:
                raise SystemExit("wider than the text width of the page:\n  " + "\n  ".join(wide))
            page.pdf(path=str(pdf), prefer_css_page_size=True, print_background=True, display_header_footer=True,
                     header_template="<span></span>", footer_template=FOOTER, outline=True, tagged=True)
        finally:
            browser.close()


def preview(pdf: Path, out_dir: Path, scale: float = 1.5) -> list[Path]:
    """Render every page of ``pdf`` to ``out_dir/page-NN.png`` (for looking at the layout); needs pypdfium2."""
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    paths = []
    for i, pg in enumerate(doc, 1):
        path = out_dir / f"page-{i:02d}.png"
        pg.render(scale=scale).to_pil().save(path)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", type=Path, default=DOCS / "report.md", help="Markdown source (default: %(default)s)")
    ap.add_argument("--css", type=Path, default=DOCS / "report.css", help="print stylesheet (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=DOCS / "report.pdf", help="PDF to write (default: %(default)s)")
    ap.add_argument("--html", type=Path, help="also write the standalone HTML here")
    ap.add_argument("--preview", type=Path, help="also render each page of the PDF to PNG in this directory")
    ap.add_argument("--repo-url", help="link repository files to <URL>/blob/main/docs/... instead of plain text")
    a = ap.parse_args(argv)
    page_html = render_html(a.report.read_text(encoding="utf-8"), a.css.read_text(encoding="utf-8"),
                            a.report.parent, a.repo_url)
    if a.html:
        a.html.write_text(page_html, encoding="utf-8")
    print_pdf(page_html, a.out)
    print(f"wrote {a.out}", file=sys.stderr)
    if a.preview:
        pages = preview(a.out, a.preview)
        print(f"{len(pages)} pages rendered to {a.preview}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
