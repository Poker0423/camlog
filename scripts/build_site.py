"""Build the static project page docs/site/ from the generated results, so the page cannot drift from them.

The page is plain HTML, one CSS file and one vanilla-JS file (``docs/site/style.css`` and ``docs/site/app.js``, both
hand-written sources): no framework, no CDN, no network request, so it works from a file:// URL offline and on
GitHub Pages. Nothing on it is hand-typed:

- every number in the prose is a ``{{num:<key>:<format>}}`` placeholder in ``scripts/site_template.html``,
  resolved through ``docs/numbers.yml`` (the same key map that ``tests/test_docs_numbers.py`` checks the prose docs
  with) to a value in ``docs/stats/*.json``;
- the headline table is ``docs/tables/report_main.md`` (written by ``scripts/make_report_tables.py``) turned into
  HTML cell by cell, with its source note as the caption;
- every chart is drawn by ``app.js`` from ``docs/site/data.json``, which this script assembles from
  ``docs/stats/*.json`` (per-split systems with CIs, per-curve recall, confusion counts, paired tests, selective
  prediction, robustness, ablations) and the two files of ``scripts/site_extras.py`` (curve samples from the
  official formulas, text excerpts of recorded agent traces). ``data.js`` holds the same JSON as a script, because
  browsers do not let a file:// page fetch ``data.json``;
- the BibTeX block is generated from ``CITATION.cff`` and the verified ``cameralogbench2026`` entry of
  ``docs/references.bib``.

Links point into the repository (``../report.pdf``, ``../demo/demo.mp4``, ...), so the page works in a checkout.
The GitHub Pages workflow (``.github/workflows/pages.yml``) deploys a copy of ``docs/`` with the page under
``site/`` and rebuilds it with ``--repo-url``, which sends the Markdown links (rendered by GitHub, not by Pages)
and the code link to the repository instead.

Usage:
    python scripts/build_site.py                 # write docs/site/index.html, data.json, data.js
    python scripts/build_site.py --check         # exit 1 if docs/site/ is not what the generated files give
    python scripts/build_site.py --out _site/site --repo-url https://github.com/<owner>/camlog   # Pages build
"""
from __future__ import annotations

import argparse
import html
import json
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
STATS = DOCS / "stats"
SOURCES = ("style.css", "app.js")  # hand-written files of the page, copied when --out is elsewhere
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

    ``est`` 3 decimals; ``ci`` estimate with its 95 % CI; ``range`` the CI alone; ``sest`` / ``sci`` the same with
    an explicit sign (paired differences); ``pct`` a fraction in whole percent; ``int`` an integer with a thin
    space between thousands; ``p`` a p-value with its relation (``p < 0.001`` below that, else ``p = `` and 3 decimals);
    ``ratio`` 2 decimals (a cost or token ratio).
    """
    v = _triple(value)
    if style == "est":
        return f"{v[0]:.3f}"
    if style == "ratio":
        return f"{v[0]:.2f}"
    if style == "sest":
        return f"{v[0]:+.3f}"
    if style == "ci":
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    if style == "range":
        return f"[{v[1]:.3f}, {v[2]:.3f}]"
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
    def author(a: dict[str, str]) -> str:
        if "family-names" in a:
            return f"{a['family-names']}, {a['given-names']}" if "given-names" in a else a["family-names"]
        return "{" + (a.get("name") or a["alias"]) + "}"  # an entity, or a person known only by a handle

    authors = " and ".join(author(a) for a in cff["authors"])
    fields = [("author", "{" + authors + "}"), ("title", "{" + cff["title"] + "}"),
              ("version", "{" + str(cff["version"]) + "}"), ("year", "{" + str(YEAR) + "}")]
    if repo_url:
        fields.append(("url", "{" + repo_url + "}"))
    fields.append(("note", "{Software, " + cff["license"] + " licence}"))
    width = max(len(k) for k, _ in fields)
    own = "@software{camlog" + str(YEAR) + ",\n" + ",\n".join(f"  {k:<{width}} = {v}" for k, v in fields) + "\n}"
    return own + "\n\n" + bib_entry(references_bib, "cameralogbench2026")


# ---------------------------------------------------------------- data.json (the charts' only input)
MODELS = {  # model -> (label, its systems as arm -> system id in docs/stats/{dev,test}.json)
    "formula": ("Formula baseline", {"formula": "formula:formula"}),
    "specialist": ("Specialist", {"seeds": "specialist:seeds", "seed0": "specialist:camera_both",
                                  "seed1": "specialist:camera_both_s1", "seed2": "specialist:camera_both_s2"}),
    "opus": ("Claude Opus 5.5", {"view": "opus:view", "full": "opus:full", "expert": "opus:expert"}),
    "sol": ("GPT-6.2 Sol", {"view": "sol:view", "full": "sol:full", "expert": "sol:expert"}),
}
ARMS = {"formula": "training-free formula fit", "seeds": "3 seeds pooled", "seed0": "seed 0", "seed1": "seed 1",
        "seed2": "seed 2", "view": "frames only", "full": "+ measurement tools", "expert": "+ tools + specialist"}
METRICS = {"log_acc": "Log accuracy", "log_top2": "Log top-2 accuracy", "log_family": "brand accuracy",
           "notlog_recall": "not-Log recall"}
SYSTEM_KEYS = ("n_calls", "macro_recall", "rotation_consistency", "per_curve", "confusion") + tuple(METRICS)


def _r(x: Any, nd: int = 6) -> Any:
    """Round every float in a JSON value to ``nd`` decimals, so data.json stays small.

    The page shows 3 decimals; storing only 4 rounded twice (0.14151 -> 0.1415 -> "0.141" instead of the "0.142"
    the report shows), so 6 are kept.
    """
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_r(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    return x


def _load_json(name: str, stats_dir: Path) -> Any:
    return json.loads((stats_dir / name).read_text())


def split_data(stats: dict[str, Any], source: str) -> dict[str, Any]:
    """One split (dev or test): every system of ``MODELS`` that it has, and its paired tests."""
    systems = {}
    for model, (_, arms) in MODELS.items():
        for arm, sid in arms.items():
            if sid not in stats["systems"]:
                continue
            st = stats["systems"][sid]
            d = {k: st.get(k) for k in SYSTEM_KEYS}
            d.update(model=model, arm=arm, top=st["bias"]["top"], top_share=st["bias"]["top_share"])
            if "absent" in st:
                d["absent"] = {k: st["absent"][k] for k in ("n", "abstain", "chose_notlog")}
            systems[sid] = d
    pairs = [dict(a=k.split(" - ")[0], b=k.split(" - ")[1], **{f: v[f] for f in
             ("diff", "lo", "hi", "p", "p_holm", "n", "a_only", "b_only")}) for k, v in stats["pairs"].items()]
    return {"source": source, "n_clips": stats["n_clips"], "n_log": stats["n_log"], "n_notlog": stats["n_notlog"],
            "bootstrap": stats["B"], "systems": systems, "pairs": pairs}


def _thin(curve: dict[str, list[float]], step: int = 5) -> dict[str, list[float]]:
    """Every ``step``-th point of a risk-coverage curve (and always the last, full coverage)."""
    idx = list(range(0, len(curve["coverage"]), step))
    if idx[-1] != len(curve["coverage"]) - 1:
        idx.append(len(curve["coverage"]) - 1)
    return {k: [v[i] for i in idx] for k, v in curve.items()}


def selective_data(sel: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
    """Specialist reject option (risk-coverage per confidence score, dev-calibrated targets) and agent abstention."""
    scores = {"msp": "max softmax", "margin": "top-1 minus top-2", "neg_vote_entropy": "seed agreement",
              "neg_mutual_info": "mutual information"}
    rc = {k: {"label": lab, "curve": _thin(sel["risk_coverage"][k]["curve"]),
              **{m: sel["risk_coverage"][k][m] for m in ("aurc", "aurc_random", "aurc_oracle", "aurc_minus_random")}}
          for k, lab in scores.items()}
    targets = [{"score": k, "label": scores[k], "target": t, **{m: v[m] for m in
                ("dev_coverage", "test_coverage_all", "test_coverage_log", "test_coverage_notlog", "test_sel_acc_log")}}
               for k in scores for t, v in sel["selective"][k].items()]
    agents = {sid: test["systems"][sid]["absent"] for sid in ("opus:view", "opus:full", "opus:expert")}
    return {"source": "docs/stats/selective_test.json, docs/stats/test.json (absent)", "n_test_log": sel["n_test_log"],
            "n_dev": sel["n_dev"], "bootstrap": sel["B"], "full_coverage": sel["full_coverage"]["acc_ensemble"],
            "risk_coverage": rc, "targets": targets, "agents": agents,
            "conformal": {k: {a: {m: v[m] for m in ("coverage", "mean_size")} for a, v in sel["conformal"][k].items()}
                          for k in sel["conformal"]}}


def robustness_data(rob: dict[str, Any]) -> dict[str, Any]:
    """Specialist accuracy under each delivery degradation: 5-seed mean and range per level, per evaluation set."""
    sets = {}
    for name, st in rob["sets"].items():
        kinds = {kind: [{"label": lv["label"], "level": lv["level"],
                         **{m: lv["acc"][m] for m in ("mean", "min", "max")},
                         "said_not_log": lv["said_not_log"]["mean"]} for lv in levels]
                 for kind, levels in st["kinds"].items()}
        sets[name] = {"n_log": st["n_log"], "n_not_log": st["n_not_log"], "kinds": kinds}
    return {"source": "docs/stats/robustness.json", "seeds": len(rob["seeds"]), "sets": sets}


def ablation_data(stats_dir: Path) -> dict[str, Any]:
    """Dev-only design checks of the specialist, and the agents' effort level (the follow-up run on the test slice)."""
    abl = _load_json("report_ablations.json", stats_dir)
    scale = _load_json("data_scaling.json", stats_dir)
    effort = _load_json("effort_test.json", stats_dir)
    calib = _load_json("calibration.json", stats_dir)
    seeds = _load_json("seed_spread.json", stats_dir)
    v2 = _load_json("v2_dev.json", stats_dir)
    return {
        "source": "docs/stats/{report_ablations,data_scaling,effort_test,calibration,seed_spread,v2_dev}.json",
        "n_log_dev": abl["n_log_dev"],
        "runs": [{"run": r["run"], "arm": r["arm"], "branches": r["branches"], "steps": r["steps"],
                  "acc": r["real_dev"]["acc"], "synth": r["synth_scene"]["acc"]} for r in abl["runs"]],
        "scaling": [{"fraction": r["fraction"], "panoramas": r["n_panoramas"], "acc": r["real_dev"]["acc"],
                     "synth": r["synth_scene"]["acc"]} for r in scale["rows"]],
        # the follow-up low- and high-effort runs on the test slice (python -m camlog.followup effort), paired with
        # medium; "answered" is the share of questions with a valid answer (a failed one is scored as wrong)
        "effort": {"split": "test", "n_log": effort["n_log"], "levels": effort["levels"],
                   "systems": {k: v["log_acc"] for k, v in effort["systems"].items()},
                   "cost": {k: _r(u["cost_usd"]["mean"]) for k, u in effort["usage"].items()},
                   "answered": {k: _r(c["answered_share"]) for k, c in effort["coverage"].items()},
                   "pairs": [dict(name=k, **{f: v[f] for f in ("diff", "lo", "hi", "p_holm")})
                             for k, v in effort["pairs"].items()]},
        "seed_spread": {k: seeds["sets"][k]["acc"]["values"] for k in ("real_dev", "real_test")},
        "calibration": {k: {"before": v["before"]["mean"], "after": v["after"]["mean"], "n": v["n"]}
                        for k, v in calib["summary"].items()},
        "v2": {"selected": v2["selected"], "v1_band": v2["v1_band"]["composite"],
               "variants": {k: {"composite": v["score"]["composite"], "flags": v["flags"]}
                            for k, v in v2["v2"].items()}},
    }


def site_data(stats_dir: Path = STATS) -> dict[str, Any]:
    """Everything the page's charts show, from docs/stats only (see the module docstring)."""
    test = _load_json("test.json", stats_dir)
    dev = _load_json("dev.json", stats_dir)
    curves = _load_json("site_curves.json", stats_dir)
    data = {
        "generated_by": "scripts/build_site.py",
        "models": {m: {"label": lab, "arms": list(arms)} for m, (lab, arms) in MODELS.items()},
        "systems": {sid: {"model": m, "arm": a} for m, (_, arms) in MODELS.items() for a, sid in arms.items()},
        "arms": ARMS, "metrics": METRICS, "names": curves["names"],
        "curves": {k: curves[k] for k in ("source", "stops", "shown", "curves")},
        "splits": {"dev": split_data(dev, "docs/stats/dev.json"), "test": split_data(test, "docs/stats/test.json")},
        "reference": _load_json("report_reference.json", stats_dir),
        "selective": selective_data(_load_json("selective_test.json", stats_dir), test),
        "robustness": robustness_data(_load_json("robustness.json", stats_dir)),
        "ablations": ablation_data(stats_dir),
        "traces": _load_json("site_traces.json", stats_dir),
    }
    return _r(data)


def data_files(data: dict[str, Any]) -> dict[str, bytes]:
    """data.json, and data.js with the same JSON for file:// pages (which may not fetch data.json)."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    return {"data.json": (text + "\n").encode(),
            "data.js": ("// Generated by scripts/build_site.py: the same JSON as data.json.\n"
                        f"window.CAMLOG_DATA = {text};\n").encode()}


# ---------------------------------------------------------------- page
def links(repo_url: str | None) -> dict[str, str]:
    """Link targets, relative to docs/site/. Markdown files go to GitHub when the page is deployed to Pages."""
    def md(path: str) -> str:
        return f"{repo_url}/blob/main/docs/{path}" if repo_url else f"../{path}"
    return {
        "report_md": md("report.md"), "blog": md("blog.md"), "reproduce": md("REPRODUCE.md"),
        "architecture": md("architecture.md"), "findings": md("findings_test.md"),
        "code": repo_url or "../../README.md",
        "report_pdf": "../report.pdf", "demo_mp4": "../demo/demo.mp4",
        "selective": md("findings_selective.md"), "robustness": md("findings_robustness.md"),
        "ablations": md("findings_ablations.md"), "errors": md("error_analysis.md"),
        "generalisation": md("findings_generalisation.md"),
        "license": f"{repo_url}/blob/main/LICENSE" if repo_url else "../../LICENSE",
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

    ``docs/site/style.css`` and ``docs/site/app.js`` are hand-written sources, not generated; they are copied when
    ``--out`` is elsewhere.
    """
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    values: dict[str, Any] = {
        "links": links(repo_url),
        "table": table_html(TABLE.read_text()),
        "bibtex": html.escape(bibtex(cff, (DOCS / "references.bib").read_text(), repo_url), quote=False),
        "title": html.escape(cff["title"]),
    }
    page = render(TEMPLATE.read_text(), yaml.safe_load((DOCS / "numbers.yml").read_text()), values)
    return {"index.html": page.encode(), **data_files(site_data())}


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
        for name in SOURCES:
            shutil.copy2(SITE / name, args.out / name)
    print(f"wrote {', '.join(sorted(files))} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
