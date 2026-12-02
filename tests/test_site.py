"""The project page (docs/site/) is generated from the recorded results, works offline, and deploys only by hand.

``scripts/build_site.py`` fills ``scripts/site_template.html`` from docs/stats (through docs/numbers.yml),
docs/tables/report_main.md, docs/figures/accuracy_ci.svg, CITATION.cff and docs/references.bib. These tests check
the builder on tiny fixtures, that the committed page equals a fresh build (so a regenerated statistic cannot leave
the page stale), that every link of the page resolves inside the repository, and the Pages workflow's trigger.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "site"
ATTR = re.compile(r"""\b(href|src)="([^"]+)\"""")


@pytest.fixture(scope="module")
def site() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the builder, on fixtures
@pytest.mark.parametrize(("value", "style", "shown"), [
    ([0.23018, 0.18485, 0.27924], "ci", "0.230 [0.185, 0.279]"),
    ([0.23018, 0.18485, 0.27924], "est", "0.230"),
    (0.1621, "est", "0.162"),
    ([0.126, 0.0698, 0.1811], "sci", "+0.126 [+0.070, +0.181]"),
    ([-0.0648, -0.1203, -0.0151], "sci", "-0.065 [-0.120, -0.015]"),
    ([0.0642, 0.01, 0.12], "sest", "+0.064"),
    (0.4509, "pct", "45&#8239;%"),
    (10000, "int", "10&#8239;000"),
    (530, "int", "530"),
    (0.00094, "p", "p&nbsp;&lt;&nbsp;0.001"),
    (0.0805, "p", "p&nbsp;=&nbsp;0.081"),
])
def test_fmt_writes_each_style(site: ModuleType, value: object, style: str, shown: str) -> None:
    assert site.fmt(value, style) == shown


def test_fmt_rejects_unknown_styles_and_non_integers(site: ModuleType) -> None:
    with pytest.raises(ValueError, match="unknown"):
        site.fmt(0.5, "nope")
    with pytest.raises(ValueError, match="integer"):
        site.fmt(0.5, "int")


def test_render_resolves_numbers_and_links_and_rejects_unknowns(site: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "t.json").write_text(json.dumps({"acc": [0.2301, 0.1849, 0.2792], "n": 265}))
    key_map = {"acc": "t.json#acc", "n": "t.json#n"}
    values = {"links": {"pdf": "../report.pdf"}, "table": "<table></table>"}
    page = site.render("{{num:acc:ci}} on {{num:n:int}} clips, <a href='{{link:pdf}}'>PDF</a> {{table}}",
                       key_map, values, tmp_path)
    assert page == "0.230 [0.185, 0.279] on 265 clips, <a href='../report.pdf'>PDF</a> <table></table>"
    for bad, err in [("{{num:missing:est}}", "numbers.yml"), ("{{nope}}", "unknown placeholder"),
                     ("{{link:nope}}", "nope"), ("{{num:acc:nope}}", "unknown number format")]:
        with pytest.raises((KeyError, ValueError), match=err):
            site.render(bad, key_map, values, tmp_path)


def test_table_html_keeps_every_cell_and_marks_reference_rows(site: ModuleType) -> None:
    md = ("<!-- BEGIN -->\nSource: `docs/stats/test.json`, 95 % CIs.\n\n"
          "| system | Log acc | answer |\n|---|---|---|\n"
          "| Always `dji_dlog` | 0.162 | - |\n| Specialist | 0.170 [0.133, 0.211] | `red_log3g10` 16% |\n")
    out = site.table_html(md)
    assert "<figcaption>Source: <code>docs/stats/test.json</code>, 95 % CIs.</figcaption>" in out
    assert '<th scope="col">Log acc</th>' in out
    assert '<tr class="reference"><th scope="row">Always <code>dji_dlog</code></th><td>0.162</td>' in out
    assert '<td>0.170 <span class="ci">[0.133, 0.211]</span></td>' in out
    assert "<td><code>red_log3g10</code> 16%</td>" in out
    with pytest.raises(ValueError, match="no Markdown table"):
        site.table_html("caption only\n")


def test_bibtex_cites_camlog_and_copies_the_benchmark_entry(site: ModuleType) -> None:
    cff = {"authors": [{"name": "camlog contributors"}], "title": "camlog: a title", "version": "0.1.0",
           "license": "Apache-2.0"}
    bench = "@misc{cameralogbench2026,\n  title = {{X}: y},\n  year = {2026}\n}"
    bib = "% comment\n@article{other,\n  title = {z}\n}\n\n" + bench + "\n"
    out = site.bibtex(cff, bib, None)
    assert out.startswith("@software{camlog2026,\n  author  = {{camlog contributors}},\n")
    assert out.endswith("\n\n" + bench) and "url" not in out.split("\n\n")[0]
    assert "  url     = {https://github.com/o/camlog},\n" in site.bibtex(cff, bib, "https://github.com/o/camlog")
    with pytest.raises(KeyError):
        site.bib_entry(bib, "missing")


# ---------------------------------------------------------------- the committed page
def test_committed_page_equals_a_fresh_build(site: ModuleType) -> None:
    """docs/site/ is what the generated files give: rerun `python scripts/build_site.py` after a regeneration."""
    assert site.main(["--check"]) == 0


def test_template_has_no_hand_typed_results() -> None:
    """Results enter the page only through placeholders: the template has no decimal number of its own."""
    text = (ROOT / "scripts" / "site_template.html").read_text()
    for name in ("Opus 5.5", "Apache-2.0", "CC BY-NC 4.0"):  # a model and two licences, not results
        text = text.replace(name, "")
    assert not re.findall(r"\d\.\d", text)


def test_page_links_resolve_and_load_nothing_from_the_network() -> None:
    page = (SITE / "index.html").read_text()
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    targets = ATTR.findall(page)
    assert len(targets) > 10
    for attr, target in targets:
        assert not re.match(r"[a-z]+:|//", target), f"{attr}={target}: the page must work offline"
        path, _, anchor = target.partition("#")
        if not path:
            assert anchor in ids, f"no element with id {anchor!r}"
        else:
            assert (SITE / path).exists(), f"{attr}={target} does not exist"
    assert {"report.pdf", "demo.mp4", "blog.md", "README.md"} <= {Path(t.partition("#")[0]).name for _, t in targets}


def test_pages_build_links_markdown_and_code_to_the_repository(site: ModuleType) -> None:
    repo = "https://github.com/o/camlog"
    page = site.build(repo)["index.html"].decode()
    hrefs = [t for a, t in ATTR.findall(page) if a == "href"]
    assert repo in hrefs and f"{repo}/blob/main/docs/report.md" in hrefs
    assert not [h for h in hrefs if h.endswith(".md") and not h.startswith(repo)]
    assert "../report.pdf" in hrefs  # the deployed copy of docs/ has the PDF next to site/


def test_pages_workflow_is_manual_only_and_deploys_the_built_site() -> None:
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "pages.yml").read_text())
    assert wf.get("on", wf.get(True)) == {"workflow_dispatch": None}
    runs = "\n".join(s.get("run", "") for s in wf["jobs"]["build"]["steps"])
    assert "scripts/build_site.py --check" in runs
    assert "scripts/build_site.py --out _site/site --repo-url" in runs
    assert wf["jobs"]["deploy"]["permissions"] == {"pages": "write", "id-token": "write"}
