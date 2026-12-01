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
