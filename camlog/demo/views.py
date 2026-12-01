"""What the demo shows, computed without any UI library (so it is testable without gradio).

* ``formula_details``: the per-curve numbers behind the formula check (``camlog.measure.candidate_check``);
* ``probability_figure``: specialist probabilities, ruled-out curves greyed, the abstain threshold as a line;
* ``waveform_figure``: luma waveform + RGB histogram in 10-bit code values, with the black / 18 % grey / 90 %
  white levels a candidate curve predicts at nominal exposure;
* ``decode_preview``: a frame decoded with a candidate curve's published formula to linear light, converted to
  Rec.709 primaries and shown through one fixed display transform, so differences between candidates come only
  from the curve.

Matplotlib is imported lazily (it is part of the ``demo`` extra, not of the core install).
"""
from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from camlog.cli import NOT_LOG, Frame

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Reference palette (dataviz skill): one series hue, muted grey for ruled-out curves, text inks.
BLUE, GREY, INK, INK2, GRID = "#257de0", "#c4c4c4", "#191919", "#666666", "#e6e6e6"
LUMA = np.array([0.2126, 0.7152, 0.0722])       # Rec.709 weights, applied to code values as a waveform monitor does
PREVIEW_LONG_SIDE = 640


def materialise(frames: Sequence[Frame], tmpdir: str | Path) -> list[Frame]:
    """Give every frame a lossless PNG on disk (video frames have none) so the path-based measurements can read it.

    ``camlog.measure`` caches its results per path, so each call must use a fresh ``tmpdir``.
    """
    out = []
    for i, f in enumerate(frames):
        if f.path is None:
            path = str(Path(tmpdir) / f"frame{i}.png")
            if not cv2.imwrite(path, np.ascontiguousarray(f.rgb[..., ::-1])):
                raise OSError(f"cannot write {path}")
            f = Frame(f.name, f.rgb, path)
        out.append(f)
    return out


def formula_details(frames: Sequence[Frame]) -> dict[str, dict]:
    """Per curve: frames that rule it out, and the median over frames of the check's three 'must be ~0' numbers.

    ``black_violation_cv``: how far the averaged shadows sit below the curve's black level (10-bit code values);
    ``negative_pct`` / ``imaginary_pct``: share of blocks decoding to negative light / outside the spectral locus.
    """
    from camlog import measure

    with tempfile.TemporaryDirectory(prefix="camlog-demo-") as tmp:
        checks = [measure.candidate_check(f.path or "") for f in materialise(frames, tmp)]
    out: dict[str, dict] = {}
    for cid in measure.CURVE_IDS:
        rows = [c["candidates"].get(cid) or {} for c in checks]

        def med(key: str, rows: list[dict] = rows) -> float | None:
            v = [r[key] for r in rows if r.get(key) is not None]
            return float(np.median(v)) if v else None
        neg, imag = med("decoded_negative_fraction"), med("imaginary_fraction")
        out[cid] = {"ruled_out_frames": sum(cid in c["ruled_out"] for c in checks), "n_frames": len(checks),
                    "black_violation_cv": med("black_violation_cv"),
                    "negative_pct": None if neg is None else 100 * neg,
                    "imaginary_pct": None if imag is None else 100 * imag}
    return out


def evidence_rows(res: dict | None, details: dict[str, dict]) -> list[list]:
    """One table row per option: curve, specialist p, formula verdict and its numbers (sorted by p)."""
    probs = (res or {}).get("probs", {})
    ids = list(dict.fromkeys([*probs, *details]))
    rows = []
    for cid in ids:
        d = details.get(cid)
        p = probs.get(cid)
        if d is None:
            verdict = "n/a (no formula)" if cid == NOT_LOG else "n/a"
            nums: list = [None, None, None]
        else:
            k, n = d["ruled_out_frames"], d["n_frames"]
            verdict = "not excluded" if k == 0 else f"ruled out ({k}/{n})"
            nums = [_r(d["black_violation_cv"], 1), _r(d["negative_pct"], 1), _r(d["imaginary_pct"], 1)]
        rows.append([cid, _r(p, 3), verdict, *nums])
    rows.sort(key=lambda r: (-(r[1] if r[1] is not None else -1.0), r[0]))
    return rows


# black gap: averaged shadows below the curve's black level (10-bit code values); neg % / locus %: share of blocks
# that decode to negative light / to colours outside the spectral locus. All three must be ~0 for a valid curve.
EVIDENCE_HEADERS = ["curve", "p", "formula check", "black gap", "neg %", "locus %"]


def _r(x: float | None, n: int) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), n)


# --------------------------------------------------------------------------- figures


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def probability_figure(res: dict, ruled_out: dict[str, int] | None = None, n_frames: int = 0) -> Figure:
    """Horizontal bars of the clip probabilities; curves the formulas rule out are grey and labelled."""
    from matplotlib.figure import Figure

    ruled_out = ruled_out or {}
    items = sorted(res["probs"].items(), key=lambda kv: kv[1])
    fig = Figure(figsize=(6.4, 4.6), dpi=110, layout="constrained")
    ax = fig.add_subplot()
    y = np.arange(len(items))
    colors = [GREY if ruled_out.get(c) else BLUE for c, _ in items]
    ax.barh(y, [p for _, p in items], color=colors, height=0.7, edgecolor="white", linewidth=1)
    ax.set_yticks(y, [c for c, _ in items], fontsize=9, color=INK)
    top = {c for c, _ in items[-3:]}
    for yi, (c, p) in zip(y, items, strict=True):
        note = f"ruled out {ruled_out[c]}/{n_frames}" if ruled_out.get(c) else ""
        text = " ".join(t for t in (f"{p:.2f}" if c in top else "", note) if t)
        if text:
            ax.text(p + 0.01, yi, text, va="center", fontsize=8, color=INK2)
    t = res.get("abstain_threshold")
    if t is not None:
        ax.axvline(t, color=INK, linestyle=(0, (4, 3)), linewidth=1)
        ax.text(t, len(items) - 0.4, f" abstain below {t:.2f}", fontsize=8, color=INK, va="bottom")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("specialist clip probability", fontsize=9, color=INK2)
    ax.set_title("specialist probabilities (grey = ruled out by the published formulas)", fontsize=10, color=INK,
                 loc="left", pad=14)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    return fig


def _cv10(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8/uint16 -> float 10-bit code values."""
    return rgb.astype(np.float64) * (1023.0 / (65535.0 if rgb.dtype == np.uint16 else 255.0))


def curve_levels(cid: str) -> dict[str, float] | None:
    """10-bit code values of black, 18 % grey and 90 % white for a Log curve at nominal exposure (None otherwise)."""
    if cid == NOT_LOG:
        return None
    from cameralogbench import curves
    try:
        cv = curves.expected_code_values(cid)["cv10"]
    except Exception:  # noqa: BLE001 - a curve without a published formula
        return None
    return {"black": cv["black"], "18 % grey": cv["grey18"], "90 % white": cv["white90"]}


def waveform_figure(frames: Sequence[np.ndarray], curve: str | None = None) -> Figure:
    """Luma waveform of the frames side by side and their RGB histogram, both in 10-bit code values.

    ``curve``'s expected black / grey / white levels are drawn as reference lines: on a correctly identified Log
    clip, true blacks sit on the black line and a grey card near the grey line (exposure shifts the latter).
    """
    from matplotlib.figure import Figure

    cols, bins = 160, 128
    wf, hist = [], np.zeros((3, 256))
    for rgb in frames:
        cv = _cv10(rgb)
        # area-average to `cols` columns (and at most 432 rows) so the waveform stays fast on 4K frames
        y = cv2.resize((cv @ LUMA).astype(np.float32), (cols, min(cv.shape[0], 432)), interpolation=cv2.INTER_AREA)
        xs = np.broadcast_to(np.arange(cols), y.shape)
        h2, _, _ = np.histogram2d(xs.ravel(), y.ravel(), bins=[cols, bins], range=[[0, cols], [0, 1024]])
        wf.append(h2.T)
        for c in range(3):
            hist[c] += np.histogram(cv[..., c], bins=256, range=(0, 1024))[0]
    img = np.concatenate(wf, 1)
    fig = Figure(figsize=(9.6, 3.6), dpi=110, layout="constrained")
    ax, axh = fig.subplots(1, 2, width_ratios=[3, 1], sharey=True)
    ax.imshow(np.log1p(img), origin="lower", aspect="auto", cmap="Greens", extent=(0, len(frames), 0, 1024))
    for k in range(1, len(frames)):
        ax.axvline(k, color="white", linewidth=2)
    ax.set_xticks([k + 0.5 for k in range(len(frames))], [f"frame {k + 1}" for k in range(len(frames))])
    ax.set_ylabel("code value (10-bit)", fontsize=9, color=INK2)
    ax.set_title("luma waveform", fontsize=10, color=INK, loc="left")
    centers = np.arange(256) * 4 + 2
    for c, col in enumerate(("#ec4647", "#008a17", "#257de0")):
        axh.plot(hist[c] / hist[c].sum() * 100, centers, color=col, linewidth=1.2)
    axh.set_xlabel("% of pixels", fontsize=9, color=INK2)
    axh.set_title("RGB histogram", fontsize=10, color=INK, loc="left")
    levels = curve_levels(curve) if curve else None
    if levels:
        for name, v in levels.items():
            for a in (ax, axh):
                a.axhline(v, color=INK, linestyle=(0, (4, 3)), linewidth=0.9)
            axh.text(axh.get_xlim()[1], v, f" {name}", fontsize=8, color=INK, va="center")
        ax.text(0.01, 0.98, f"dashed: {curve} levels at nominal exposure", transform=ax.transAxes, fontsize=8,
                color=INK, va="top", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax.set_ylim(0, 1023)
    for a in (ax, axh):
        _style(a)
    return fig


# --------------------------------------------------------------------------- decode preview


def bt709_inverse_oetf(v: np.ndarray) -> np.ndarray:
    """Rec.709 code value (0..1, full range) -> scene linear: how a display-referred ('not Log') frame decodes."""
    return np.where(v < 0.081, v / 4.5, np.power(np.clip((v + 0.099) / 1.099, 0, None), 1 / 0.45))


def decode_linear(rgb: np.ndarray, curve: str) -> np.ndarray:
    """RGB uint8/uint16 -> scene-linear Rec.709 RGB (float, may be negative) under the candidate curve."""
    from cameralogbench import curves

    code = rgb.astype(np.float64) / (65535.0 if rgb.dtype == np.uint16 else 255.0)
    if curve == NOT_LOG:
        return bt709_inverse_oetf(code)
    lin = np.asarray(curves.decode(curve, code), dtype=np.float64)
    gamut = curves.curve_gamut(curve)
    if gamut and gamut != "rec709":
        m = curves.xyz_to_gamut("rec709") @ curves.gamut_to_xyz(gamut)
        lin = lin @ m.T
    return np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0)


def display(lin: np.ndarray) -> np.ndarray:
    """One fixed display transform for every candidate: log-average to 18 % grey, Reinhard shoulder, sRGB OETF."""
    y = np.clip(lin @ LUMA, 1e-6, None)
    x = np.clip(lin, 0, None) * (0.18 / math.exp(float(np.log(y).mean())))
    white = 8.0
    x = x * (1 + x / white ** 2) / (1 + x)
    v = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.rint(v * 255), 0, 255).astype(np.uint8)


def _shrink(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = PREVIEW_LONG_SIDE / max(h, w)
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb


def display_recorded(rgb: np.ndarray) -> np.ndarray:
    """The frame as stored (no decoding), 8-bit and at most PREVIEW_LONG_SIDE pixels long, for display."""
    small = _shrink(rgb)
    return (small >> 8).astype(np.uint8) if small.dtype == np.uint16 else small


def decode_preview(rgb: np.ndarray, curve: str) -> tuple[np.ndarray, float]:
    """(preview image uint8 RGB, % of pixels that decode to negative light in some channel) for one candidate."""
    lin = decode_linear(_shrink(rgb), curve)
    return display(lin), float(100 * (lin.min(-1) < 0).mean())
