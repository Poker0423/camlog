"""The project page (docs/site/) is generated from the recorded results, works offline, and deploys only by hand.

``scripts/build_site.py`` fills ``scripts/site_template.html`` from docs/stats (through docs/numbers.yml),
docs/tables/report_main.md, CITATION.cff and docs/references.bib, and writes ``data.json`` / ``data.js`` (the
charts' only input) from docs/stats, including the two files of ``scripts/site_extras.py``. These tests check the
builder on tiny fixtures, that the committed page and data.json equal a fresh build and carry the same values as
docs/stats (so a regenerated statistic cannot leave the page stale), that every link of the page resolves inside
the repository, that the page's script loads nothing from the network, and the Pages workflow's trigger.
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


STATS = ROOT / "docs" / "stats"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def site() -> ModuleType:
    return _script("build_site")


@pytest.fixture(scope="module")
def data() -> dict:
    return json.loads((SITE / "data.json").read_text())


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
    ([0.23018, 0.18485, 0.27924], "range", "[0.185, 0.279]"),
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


def test_bibtex_author_forms_follow_citation_cff(site: ModuleType) -> None:
    """A person by name, a person known only by a handle (the placeholder until names are filled in), an entity."""
    cff = {"authors": [{"family-names": "Doe", "given-names": "Jane"}, {"alias": "handle42"}, {"name": "Lab X"}],
           "title": "t", "version": "0.1.0", "license": "Apache-2.0"}
    out = site.bibtex(cff, "@misc{cameralogbench2026,\n}\n", None)
    assert "author  = {Doe, Jane and {handle42} and {Lab X}},\n" in out


# ---------------------------------------------------------------- the committed page
def test_committed_page_equals_a_fresh_build(site: ModuleType) -> None:
    """docs/site/ is what the generated files give: rerun `python scripts/build_site.py` after a regeneration."""
    assert site.main(["--check"]) == 0


def test_template_has_no_hand_typed_results() -> None:
    """Results enter the page only through placeholders: the template has no decimal number of its own."""
    text = (ROOT / "scripts" / "site_template.html").read_text()
    for name in ("Opus 5.5", "GPT-6.2 Sol", "Apache-2.0", "CC BY-NC 4.0"):  # two models and two licences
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


# ---------------------------------------------------------------- data.json, on fixtures
def test_split_data_keeps_known_systems_and_every_pair(site: ModuleType) -> None:
    ci = [0.2, 0.1, 0.3]
    sys = {"n_calls": 10, "macro_recall": 0.2, "rotation_consistency": None, "per_curve": {"sony_slog3": 0.5},
           "confusion": {"sony_slog3|sony_slog3": 1}, "bias": {"top": [["sony_slog3", 4]], "top_share": 0.4},
           "absent": {"n": 8, "abstain": 0.0, "chose_notlog": 0.125, "top_wrong": []},
           **{m: ci for m in ("log_acc", "log_top2", "log_family", "notlog_recall")}}
    stats = {"n_clips": 12, "n_log": 10, "n_notlog": 2, "B": 100,
             "systems": {"opus:view": sys, "unknown:arm": sys},
             "pairs": {"opus:view - formula:formula": {"diff": 0.1, "lo": 0.0, "hi": 0.2, "p": 0.04, "p_holm": 0.08,
                                                      "n": 10, "a_only": 3, "b_only": 2}}}
    out = site.split_data(stats, "x.json")
    assert list(out["systems"]) == ["opus:view"]  # only systems the page knows how to label
    v = out["systems"]["opus:view"]
    assert (v["model"], v["arm"], v["log_acc"], v["top_share"]) == ("opus", "view", ci, 0.4)
    assert v["absent"] == {"n": 8, "abstain": 0.0, "chose_notlog": 0.125}
    assert out["pairs"] == [{"a": "opus:view", "b": "formula:formula", "diff": 0.1, "lo": 0.0, "hi": 0.2, "p": 0.04,
                             "p_holm": 0.08, "n": 10, "a_only": 3, "b_only": 2}]


def test_thin_keeps_every_nth_point_and_the_last(site: ModuleType) -> None:
    curve = {"coverage": [i / 11 for i in range(1, 12)], "accuracy": list(range(11))}
    out = site._thin(curve, step=5)
    assert out["accuracy"] == [0, 5, 10] and out["coverage"][-1] == 1.0
    assert site._thin({"coverage": [0.5, 1.0], "accuracy": [1, 2]}, step=5)["accuracy"] == [1, 2]


def test_rounding_keeps_structure_and_three_shown_decimals(site: ModuleType) -> None:
    assert site._r({"a": [0.12345678, 2, None, "x"], "b": {"c": 1.0000001}}) == {"a": [0.123457, 2, None, "x"],
                                                                               "b": {"c": 1.0}}
    # no double rounding: the 3 decimals the page shows (JS toFixed) are those of the unrounded value
    for raw in (0.14150943, 0.18349, 0.0624528):
        assert f"{site._r(raw):.3f}" == f"{raw:.3f}"


# ---------------------------------------------------------------- data.json, committed
def test_data_json_carries_the_generated_stats(data: dict) -> None:
    """Spot-check data.json against docs/stats value by value (the --check test covers the whole file)."""
    for split in ("dev", "test"):
        stats = json.loads((STATS / f"{split}.json").read_text())
        d = data["splits"][split]
        assert (d["n_log"], d["n_notlog"], d["bootstrap"]) == (stats["n_log"], stats["n_notlog"], stats["B"])
        assert set(d["systems"]) == set(stats["systems"]) & set(data["systems"])
        for sid, v in d["systems"].items():
            for m in data["metrics"]:
                assert v[m] == pytest.approx(stats["systems"][sid][m], abs=5e-5), (split, sid, m)
            assert v["confusion"] == stats["systems"][sid]["confusion"]
        assert len(d["pairs"]) == len(stats["pairs"])
        for p in d["pairs"]:
            ref = stats["pairs"][f"{p['a']} - {p['b']}"]
            assert (p["diff"], p["p_holm"]) == pytest.approx((ref["diff"], ref["p_holm"]), abs=5e-5)
    assert "sol:expert" in data["splits"]["dev"]["systems"]
    sel = json.loads((STATS / "selective_test.json").read_text())
    assert data["selective"]["full_coverage"] == pytest.approx(sel["full_coverage"]["acc_ensemble"], abs=5e-5)
    assert data["traces"] == json.loads((STATS / "site_traces.json").read_text())


def test_data_js_holds_the_same_json_as_data_json() -> None:
    js = (SITE / "data.js").read_text()
    prefix = "window.CAMLOG_DATA = "
    body = js[js.index(prefix) + len(prefix):].rstrip().rstrip(";")
    assert json.loads(body) == json.loads((SITE / "data.json").read_text())


def test_page_script_loads_nothing_and_page_loads_data_before_it() -> None:
    js = (SITE / "app.js").read_text()
    for banned in ("fetch(", "XMLHttpRequest", "import(", "eval(", "innerHTML = D", "document.write"):
        assert banned not in js, banned
    assert set(re.findall(r"https?://[^\s\"'`]+", js)) == {"http://www.w3.org/2000/svg"}
    page = (SITE / "index.html").read_text()
    assert page.index('src="data.js"') < page.index('src="app.js"')


# ---------------------------------------------------------------- site_extras.py
def test_trace_excerpts_are_text_only_and_complete() -> None:
    traces = json.loads((STATS / "site_traces.json").read_text())
    assert 3 <= len(traces["cases"]) <= 4
    text = json.dumps(traces)
    assert not re.search(r"/mnt/|/home/|/root/|/tmp/|base64|data:image", text)
    for c in traces["cases"]:
        assert c["steps"] and c["answer"] and c["gold"] and c["pred"]
        frames = [st for st in c["steps"] if st["tool"] == "view_frame"]
        assert all(st["result"].startswith("[frame image") for st in frames)


def test_result_text_replaces_frames_and_summarises_tools() -> None:
    pytest.importorskip("cameralogbench")
    extras = _script("site_extras")
    eg = extras._gallery_module()
    assert extras._result_text("view_frame", [{"type": "image", "source": {"data": "AAAA"}}], eg) == extras.FRAME_NOTE
    payload = json.dumps({"result": json.dumps({"clip": {"sony_slog3": 0.7, "arri_logc3": 0.2, "not_log": 0.1}})})
    assert extras._result_text("specialist_model", [{"type": "text", "text": payload}], eg) == \
        "S-Log3 0.70, LogC3 0.20, not Log 0.10"
    doc = json.dumps({"result": json.dumps({"explanation": "long help", "pixels": 4})})
    assert extras._result_text("sample_region", [{"type": "text", "text": doc}], eg) == '{"pixels": 4}'


def test_curve_samples_are_in_sync_with_the_formulas() -> None:
    """docs/stats/site_curves.json is what the official formulas give: rerun `python scripts/site_extras.py`."""
    pytest.importorskip("cameralogbench")
    assert _script("site_extras").main(["--check"]) == 0
