"""camlog.figures: the report figures render from an analysis JSON (matplotlib is an optional dependency)."""
import json

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from camlog import analysis, figures  # noqa: E402


def stats(tmp_path):
    rng = np.random.default_rng(0)
    golds = ["sony_slog3", "arri_logc3", "dji_dlog", "not_log"] * 5
    curve = {}
    for name, p in (("formula:formula", 0.2), ("specialist:seeds", 0.5), ("opus:view", 0.3), ("opus:full", 0.7)):
        curve[name] = [dict(clip=f"c{i}", gold=g, accept=[g], pred=g if rng.random() < p else "apple_log",
                            top2=[], err=False, rot=0) for i, g in enumerate(golds)]
    res = analysis.analyse(curve, {}, 200, 0, analysis.DEFAULT_PAIRS)
    path = tmp_path / "test.json"
    path.write_text(json.dumps(res))
    return path


def test_main_writes_every_figure_as_png_and_svg(tmp_path):
    out = tmp_path / "figs"
    figures.main([str(stats(tmp_path)), "--out", str(out)])
    names = {p.name for p in out.iterdir()}
    figs = ("accuracy_ci", "paired_differences", "confusions")
    assert names == {f"{n}.{ext}" for n in figs for ext in ("png", "svg")}
    assert all((out / n).stat().st_size > 1000 for n in names)


def test_paired_differences_also_renders_stats_without_holm_values(tmp_path):
    """Stats files written before `p_holm` existed still render (raw p, filled = CI excludes 0)."""
    res = json.loads(stats(tmp_path).read_text())
    assert all("p_holm" in d for d in res["pairs"].values())
    for d in res["pairs"].values():
        del d["p_holm"]
    figures.differences(res, tmp_path)
    assert (tmp_path / "paired_differences.png").stat().st_size > 1000


def test_prefix_split_and_usage_panel(tmp_path):
    """A stats file with `usage` (camlog.analysis --usage) also gets the usage figure; names take the prefix."""
    res = json.loads(stats(tmp_path).read_text())
    d = dict(n=4, median=10.0, q25=8.0, q75=12.0, p90=14.0, mean=10.0, max=15.0, total=40.0)
    res["usage"] = {"opus:view": {"latency_s": d, "tool_calls": d, "input_tokens": {**d, "median": 9e3}},
                    "opus:full": {"latency_s": None, "tool_calls": d, "input_tokens": d}}
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(res))
    out = tmp_path / "figs"
    figures.main([str(path), "--out", str(out), "--prefix", "dev_", "--split", "dev"])
    names = {p.name for p in out.iterdir()}
    assert names == {f"dev_{n}.{ext}" for n in ("accuracy_ci", "paired_differences", "confusions", "usage")
                     for ext in ("png", "svg")}
    assert "Real dev slice" in (out / "dev_accuracy_ci.svg").read_text()


def test_overview_figure_script_writes_the_readme_figure(tmp_path):
    """scripts/overview_figure.py draws docs/figures/overview.png from the clip counts in a stats dir."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("overview_figure", root / "scripts" / "overview_figure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    for split, n in (("dev", 7), ("test", 11)):
        (stats_dir / f"{split}.json").write_text(json.dumps({"n_clips": n}))
    texts = [t.get_text() for t in mod.draw(7, 11, mod.FRAMES).axes[0].texts]
    assert any("7 dev clips" in t and "11 test clips" in t for t in texts)
    mod.main(["--stats-dir", str(stats_dir), "--out", str(tmp_path / "figs")])
    assert [p.name for p in (tmp_path / "figs").iterdir()] == ["overview.png"]
    assert (tmp_path / "figs" / "overview.png").stat().st_size > 10_000
