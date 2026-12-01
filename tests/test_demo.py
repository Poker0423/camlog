"""`camlog demo`: the views (no gradio needed), the CLI entry and a headless smoke test of the app (`demo` marker).

Everything runs on tiny synthetic frames with a randomly initialised checkpoint, on the CPU, without network.
"""
import json
import socket
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from cameralogbench import curves

from camlog import cli
from camlog.demo import EXAMPLES_DIR, examples, views
from camlog.measure import CURVE_IDS
from camlog.model import Net
from camlog.synth import render

H, W = 72, 128


@pytest.fixture(scope="module")
def clip_u8() -> np.ndarray:
    """Three S-Log3 renders of a random textured scene, [3, H, W, 3] uint8 RGB (formula arm, no noise)."""
    g = torch.Generator().manual_seed(0)
    tex = torch.nn.functional.avg_pool2d(torch.randn(3, 1, H, W, generator=g), 9, 1, 4) * 6
    lin = 0.18 * torch.pow(2.0, tex.repeat(1, 3, 1, 1))
    q = render.Renderer("cpu", "formula")(lin, torch.full((3,), render.CLASSES.index("sony_slog3")), g)
    return q.permute(0, 2, 3, 1).numpy().astype(np.uint8)


@pytest.fixture()
def frames(clip_u8) -> list[cli.Frame]:
    return [cli.Frame(f"f{i}", f) for i, f in enumerate(clip_u8)]


@pytest.fixture()
def ckpt(tmp_path) -> Path:
    """A tiny untrained checkpoint in camlog.train's format (histogram branch only)."""
    torch.manual_seed(0)
    path = tmp_path / "a.pt"
    torch.save({"model": Net(len(render.CLASSES), "hist").state_dict(), "classes": render.CLASSES,
                "branches": "hist"}, path)
    return path


# ---------------------------------------------------------------- examples


def test_examples_are_shipped_with_licence():
    exs = examples()
    assert len(exs) == 3
    for e in exs:
        assert e["licence"] == "CC0 1.0" and e["source"].startswith("https://polyhaven.com/a/")
        assert e["curve"] in render.CLASSES and len(e["paths"]) == 3
        for p in e["paths"]:
            assert Path(p).is_file() and Path(p).stat().st_size < 600_000
    licence = (EXAMPLES_DIR / "LICENSE.md").read_text()
    assert "CC0" in licence and "not" in licence and "CameraLogBench" in licence


def test_example_files_are_declared_package_data():
    tomllib = pytest.importorskip("tomllib")  # Python >= 3.11; skip (not error) on the 3.10 CI job

    pp = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    globs = pp["tool"]["setuptools"]["package-data"]["camlog.demo"]
    shipped = {p.name for p in EXAMPLES_DIR.iterdir() if p.is_file()}
    assert all(any(Path(n).match(g.split("/", 1)[1]) for g in globs) for n in shipped)


# ---------------------------------------------------------------- views


def test_decode_linear_inverts_the_published_curve():
    grey = 0.18 * np.power(2.0, np.linspace(-5, 5, 64))
    lin = np.repeat(grey[None, :, None], 3, 2)                         # neutral: same in every D65 gamut
    code = np.rint(np.asarray(curves.encode("sony_slog3", lin)) * 65535).astype(np.uint16)
    back = views.decode_linear(code, "sony_slog3")
    np.testing.assert_allclose(back, lin, rtol=2e-3)


def test_not_log_decodes_with_the_inverse_rec709_oetf():
    x = np.linspace(0, 1, 101)
    v = np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099)
    np.testing.assert_allclose(views.bt709_inverse_oetf(v), x, atol=1e-9)


def test_decode_preview_and_display(clip_u8):
    img, neg = views.decode_preview(clip_u8[0], "sony_slog3")
    assert img.dtype == np.uint8 and img.shape == clip_u8[0].shape and 0.0 <= neg <= 100.0
    assert views.display_recorded(clip_u8[0].astype(np.uint16) << 8).dtype == np.uint8


def test_formula_details_and_evidence_rows(frames):
    det = views.formula_details(frames)
    assert list(det) == CURVE_IDS
    assert all(d["n_frames"] == 3 and 0 <= d["ruled_out_frames"] <= 3 for d in det.values())
    # the frames are S-Log3 renders: the formulas must not rule S-Log3 out
    assert det["sony_slog3"]["ruled_out_frames"] == 0
    rows = views.evidence_rows(None, det)                             # formula-only mode: no probabilities
    assert {r[0] for r in rows} == set(CURVE_IDS) and all(r[1] is None for r in rows)
    assert all(len(r) == len(views.EVIDENCE_HEADERS) for r in rows)


def test_materialise_writes_frames_without_a_path(frames, tmp_path):
    out = views.materialise(frames, tmp_path)
    assert all(f.path and Path(f.path).is_file() for f in out)


def test_figures(frames, ckpt, tmp_path):
    pytest.importorskip("matplotlib")
    res = cli.analyse(views.materialise(frames, tmp_path), [ckpt], 3, 0.5, "test", check=True)
    fig = views.probability_figure(res, {"red_log3g10": 2}, 3)
    assert len(fig.axes) == 1 and len(fig.axes[0].patches) == len(render.CLASSES)
    fig = views.waveform_figure([f.rgb for f in frames], "sony_slog3")
    assert len(fig.axes) == 2
    assert views.curve_levels("not_log") is None and views.curve_levels("sony_slog3")["black"] == 95


# ---------------------------------------------------------------- CLI


def test_demo_help(capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["demo", "--help"])
    assert ex.value.code == 0
    out = capsys.readouterr().out
    assert "--ckpt" in out and "--port" in out and "share" in out


def test_demo_missing_explicit_checkpoint_is_an_error(capsys, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setattr("camlog.demo.app.launch", lambda *a, **k: pytest.fail("must not launch"))
    assert cli.main(["demo", "--ckpt", "/nonexistent/x.pt"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err


# ---------------------------------------------------------------- app (headless)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.demo
def test_app_builds_and_analyses_an_example(ckpt, monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from camlog.demo import app

    blocks = app.build_app([ckpt], 0.5, "test")
    ids = {c.get("props", {}).get("elem_id") for c in blocks.get_config_file()["components"]}
    assert {"files", "analyse", "decision", "probs", "evidence", "waveform", "preview", "frames"} <= ids
    ex = examples()[0]
    decision, probs, rows, wave, gallery, shown = app.make_analyse([ckpt], 0.5, "test")(ex["paths"])
    assert "Decision" in decision and ex["curve"] in decision          # the example's true curve is disclosed
    assert probs is not None and wave is not None and len(shown) == 3
    assert len(gallery) == 4 and gallery[0][1].startswith("as recorded")
    # one decoded preview per top-3 curve (the table's p is rounded, so compare against its 3rd-largest value)
    p_of = {r[0]: r[1] for r in rows}
    shown_curves = [cap.split(" · ")[0] for _, cap in gallery[1:]]
    assert len(set(shown_curves)) == 3 and all(p_of[c] >= rows[2][1] for c in shown_curves)
    assert len(rows) == len(set(render.CLASSES) | set(CURVE_IDS))
    assert rows[0][1] == max(r[1] for r in rows if r[1] is not None)  # sorted by specialist probability


@pytest.mark.demo
def test_app_formula_only_mode_and_launch(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from camlog.demo import app

    decision, probs, rows, *_ = app.make_analyse(None, None, None)(examples()[2]["paths"])
    assert "Formula check only" in decision and probs is None
    port = _free_port()
    blocks = app.launch(None, None, None, port=port, block=False)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/config", timeout=20) as r:
            assert json.loads(r.read())["title"] == "camlog demo"
    finally:
        blocks.close()
