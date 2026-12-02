"""Build the static project page docs/site/ from the generated results, so the page cannot drift from them.

The page is plain HTML + one CSS file: no framework, no CDN, no JavaScript, so it works from a file:// URL offline.
Nothing on it is hand-typed:

- every number in the prose is a ``{{num:<key>:<format>}}`` placeholder in ``scripts/site_template.html``,
  resolved through ``docs/numbers.yml`` (the same key map that ``tests/test_docs_numbers.py`` checks the prose docs
  with) to a value in ``docs/stats/*.json``;
- the headline table is ``docs/tables/report_main.md`` (written by ``scripts/make_report_tables.py``) turned into
  HTML cell by cell, with its source note as the caption;
- the headline figure is ``docs/figures/accuracy_ci.svg`` (written by ``camlog.figures``), copied to
  ``docs/site/assets/``;
- the BibTeX block is generated from ``CITATION.cff`` and the verified ``cameralogbench2026`` entry of
  ``docs/references.bib``.

Links point into the repository (``../report.pdf``, ``../demo/demo.mp4``, ...), so the page works in a checkout.
The GitHub Pages workflow (``.github/workflows/pages.yml``) deploys a copy of ``docs/`` with the page under
``site/`` and rebuilds it with ``--repo-url``, which sends the Markdown links (rendered by GitHub, not by Pages)
and the code link to the repository instead.

Usage:
    python scripts/build_site.py                 # write docs/site/index.html + docs/site/assets/
    python scripts/build_site.py --check         # exit 1 if docs/site/ is not what the generated files give
    python scripts/build_site.py --out _site/site --repo-url https://github.com/<owner>/camlog   # Pages build
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TEMPLATE = ROOT / "scripts" / "site_template.html"
SITE = DOCS / "site"
FIGURE = DOCS / "figures" / "accuracy_ci.svg"
TABLE = DOCS / "tables" / "report_main.md"
YEAR = 2026  # year of camlog's first version (CHANGELOG.md, 0.1.0); CITATION.cff has no release date yet

sys.path.insert(0, str(ROOT / "tests"))
from test_docs_numbers import resolve  # noqa: E402  (one resolver for the docs and the page)

PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")


# ---------------------------------------------------------------- numbers
def _triple(value: Any) -> list[float]:
    return value if isinstance(value, list) else [value]


def fmt(value: Any, style: str) -> str:
    """A statistic as the page shows it.

    ``est`` 3 decimals; ``ci`` estimate with its 95 % CI; ``sest`` / ``sci`` the same with an explicit sign (paired
    differences); ``pct`` a fraction in whole percent; ``int`` an integer with a thin space between thousands;
    ``p`` a p-value with its relation (``p < 0.001`` below that, else ``p = `` and 3 decimals).
    """
    v = _triple(value)
    if style == "est":
        return f"{v[0]:.3f}"
    if style == "sest":
        return f"{v[0]:+.3f}"
    if style == "ci":
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    if style == "sci":
        return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    if style == "pct":
        return f"{v[0] * 100:.0f}&#8239;%"
    if style == "int":
        if float(v[0]) != int(v[0]):
            raise ValueError(f"not an integer: {v[0]!r}")
        return f"{int(v[0]):,}".replace(",", "&#8239;")
    if style == "p":
        return "p&nbsp;&lt;&nbsp;0.001" if v[0] < 0.001 else f"p&nbsp;=&nbsp;{v[0]:.3f}"
    raise ValueError(f"unknown number format {style!r}")


# ---------------------------------------------------------------- table, BibTeX
def _cell(text: str) -> str:
    """One Markdown table cell as HTML: escaped, with `code` spans, and a CI set on its own line (narrower table)."""
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text.strip(), quote=False))
    return re.sub(r" (\[[^\]]+\])$", r' <span class="ci">\1</span>', out)


def table_html(md: str) -> str:
    """The first Markdown table of a generated table file as an HTML figure, its first paragraph as the caption."""
    lines = [ln for ln in md.splitlines() if not ln.startswith("<!--")]
    caption = next(ln for ln in lines if ln.strip() and not ln.startswith("|"))
    rows = [ln for ln in lines if ln.startswith("|")]
    if len(rows) < 3 or not set(rows[1]) <= set("|-: "):
        raise ValueError("no Markdown table found")
    split = [[c for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = split[0], split[2:]
    # the caption sits outside the scroll box, so it wraps to the screen width while a wide table scrolls
    out = ['<figure class="table">', f"<figcaption>{_cell(caption)}</figcaption>", '<div class="table-wrap"><table>',
           "<thead><tr>"]
    out += [f'<th scope="col">{_cell(c)}</th>' for c in head]
    out.append("</tr></thead><tbody>")
    for r in body:
        cells = [f'<th scope="row">{_cell(r[0])}</th>'] + [f"<td>{_cell(c)}</td>" for c in r[1:]]
        kind = "" if any("[" in c for c in r) else ' class="reference"'  # reference rows have no CI
        out.append(f"<tr{kind}>" + "".join(cells) + "</tr>")
    out.append("</tbody></table></div></figure>")
    return "\n".join(out)


def bib_entry(bib: str, key: str) -> str:
    """The entry ``key`` of a .bib file, verbatim."""
    m = re.search(rf"^@\w+\{{{re.escape(key)},.*?^\}}", bib, flags=re.S | re.M)
    if not m:
        raise KeyError(f"no BibTeX entry {key!r}")
    return m.group(0)


def bibtex(cff: dict[str, Any], references_bib: str, repo_url: str | None) -> str:
    """BibTeX for camlog (from CITATION.cff) followed by the benchmark's entry (from docs/references.bib)."""
    authors = " and ".join("{" + a["name"] + "}" if "name" in a else f"{a['family-names']}, {a['given-names']}"
                           for a in cff["authors"])
    fields = [("author", "{" + authors + "}"), ("title", "{" + cff["title"] + "}"),
              ("version", "{" + str(cff["version"]) + "}"), ("year", "{" + str(YEAR) + "}")]
    if repo_url:
        fields.append(("url", "{" + repo_url + "}"))
    fields.append(("note", "{Software, " + cff["license"] + " licence}"))
    width = max(len(k) for k, _ in fields)
    own = "@software{camlog" + str(YEAR) + ",\n" + ",\n".join(f"  {k:<{width}} = {v}" for k, v in fields) + "\n}"
    return own + "\n\n" + bib_entry(references_bib, "cameralogbench2026")


# ---------------------------------------------------------------- page
def links(repo_url: str | None) -> dict[str, str]:
    """Link targets, relative to docs/site/. Markdown files go to GitHub when the page is deployed to Pages."""
    def md(path: str) -> str:
        return f"{repo_url}/blob/main/docs/{path}" if repo_url else f"../{path}"
    return {
        "report_md": md("report.md"), "blog": md("blog.md"), "reproduce": md("REPRODUCE.md"),
        "architecture": md("architecture.md"), "findings": md("findings_test.md"),
        "code": repo_url or "../../README.md",
        "report_pdf": "../report.pdf", "demo_mp4": "../demo/demo.mp4", "figure": "assets/accuracy_ci.svg",
        # a media fragment, so browsers (also iOS Safari, which preloads nothing) show a frame before playback
        "demo_src": "../demo/demo.mp4#t=0.1",
    }


def render(template: str, key_map: dict[str, str], values: dict[str, Any], stats_dir: Path = DOCS / "stats") -> str:
    """Fill every ``{{...}}`` placeholder; an unknown name, key or format is an error, never left in the page."""
    def sub(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        if name.startswith("num:"):
            _, key, style = name.split(":")
            if key not in key_map:
                raise KeyError(f"{key!r} is not in docs/numbers.yml")
            return fmt(resolve(key_map[key], stats_dir), style)
        if name.startswith("link:"):
            return html.escape(values["links"][name[5:]])
        if name not in values:
            raise KeyError(f"unknown placeholder {{{{{name}}}}}")
        return values[name]
    return PLACEHOLDER.sub(sub, template)


def build(repo_url: str | None = None) -> dict[str, bytes]:
    """The generated files of the site (path relative to the site directory -> content).

    ``docs/site/style.css`` is a hand-written source file, not generated; it is copied when ``--out`` is elsewhere.
    """
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    values: dict[str, Any] = {
        "links": links(repo_url),
        "table": table_html(TABLE.read_text()),
        "bibtex": html.escape(bibtex(cff, (DOCS / "references.bib").read_text(), repo_url), quote=False),
        "title": html.escape(cff["title"]),
    }
    page = render(TEMPLATE.read_text(), yaml.safe_load((DOCS / "numbers.yml").read_text()), values)
    return {"index.html": page.encode(), "assets/accuracy_ci.svg": FIGURE.read_bytes()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=SITE, help="site directory (default: docs/site)")
    ap.add_argument("--repo-url", help="GitHub URL of the repository: link Markdown docs and code there (Pages)")
    ap.add_argument("--check", action="store_true", help="compare with --out instead of writing; exit 1 on a diff")
    args = ap.parse_args(argv)

    files = build(args.repo_url)
    if args.check:
        stale = [p for p, data in files.items()
                 if not (args.out / p).is_file() or (args.out / p).read_bytes() != data]
        for p in stale:
            print(f"{args.out / p}: out of date, run python scripts/build_site.py", file=sys.stderr)
        return 1 if stale else 0
    for p, data in files.items():
        dest = args.out / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    if args.out.resolve() != SITE.resolve():
        shutil.copy2(SITE / "style.css", args.out / "style.css")
    print(f"wrote {', '.join(sorted(files))} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
