"""The repository's social preview image (GitHub: Settings -> General -> Social preview), 1280 x 640 px.

    python scripts/social_preview.py                                  # -> docs/figures/social_preview.png
    python scripts/social_preview.py --out /tmp/preview.png

A dark card with the project name, a one-line description and four Log transfer curves. The curves are the
samples in ``docs/stats/site_curves.json`` (written by ``scripts/site_extras.py`` from the official formulas,
``cameralogbench.curves.encode``), so nothing in the image is drawn by hand. It quotes no result numbers, so it
cannot drift from ``docs/stats/``. The four colours are the dark-mode series colours of the project page
(``docs/site/style.css``), each curve is labelled directly, and the text stays in the text inks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "docs" / "stats" / "site_curves.json"
OUT = ROOT / "docs" / "figures" / "social_preview.png"
SIZE = (1280, 640)  # GitHub's recommended social preview size
DPI = 100
SURFACE, INK, INK2, GRID = "#15181c", "#e8eaed", "#a3acb6", "#2a2e33"
# curve id -> dark-mode series colour of the project page (validated for colour-vision deficiency there)
X_MAX = 6.0  # the curves end here, before the steepest ones clip at 1023
LABEL_GAP = 70  # minimum vertical distance between two curve labels, in code values
SHOWN = {"sony_slog3": "#338ced", "arri_logc3": "#e76624", "red_log3g10": "#00a888", "dji_dlogm": "#d28e05"}


def label_heights(ends: list[float], gap: float = LABEL_GAP) -> list[float]:
    """Label heights for curve ends sorted from high to low: each at its curve's end, pushed down to keep ``gap``."""
    out: list[float] = []
    for y in ends:
        out.append(min(y, out[-1] - gap) if out else y)
    return out


def draw(curves: dict, out: Path) -> Path:
    """Render the card to ``out`` (PNG, exactly ``SIZE`` pixels) and return the path."""
    fig = plt.figure(figsize=(SIZE[0] / DPI, SIZE[1] / DPI), dpi=DPI, facecolor=SURFACE)
    fig.text(0.06, 0.80, "camlog", color=INK, fontsize=64, fontweight="bold", va="center")
    fig.text(0.06, 0.66, "Which Log curve did this camera record?", color=INK, fontsize=22, va="center")
    for i, line in enumerate(["3 frames in, 1 of 17 answers out (CameraLogBench)",
                              "a specialist trained only on synthetic renders",
                              "tool-calling LLM agents that measure the frames",
                              "clip-bootstrap CIs on held-out real footage"]):
        fig.text(0.06, 0.50 - 0.075 * i, "\u2022  " + line, color=INK2, fontsize=16, va="center")

    ax = fig.add_axes((0.66, 0.16, 0.24, 0.68), facecolor=SURFACE)
    stops = curves["stops"]
    end = stops.index(X_MAX)
    ends = {cid: curves["curves"][cid]["code"][end] for cid in SHOWN}
    order = sorted(ends, key=ends.get, reverse=True)
    for cid, y in zip(order, label_heights([ends[cid] for cid in order]), strict=True):
        c = curves["curves"][cid]
        ax.plot(stops[:end + 1], c["code"][:end + 1], color=SHOWN[cid], lw=3.2, solid_capstyle="round")
        ax.annotate(c["name"], (X_MAX, ends[cid]), xytext=(X_MAX + 0.5, y), textcoords="data", color=INK,
                    fontsize=15, va="center", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": SHOWN[cid], "lw": 1.5, "shrinkA": 0, "shrinkB": 2})
    ax.set_xlim(stops[0], X_MAX)
    ax.set_xticks([-8, -4, 0, 4])
    ax.set_ylim(0, 1023)
    ax.set_xlabel("stops from 18 % grey", color=INK2, fontsize=13)
    ax.set_ylabel("10-bit code value", color=INK2, fontsize=13)
    ax.tick_params(colors=INK2, labelsize=11, length=0)
    ax.grid(color=GRID, lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--curves", type=Path, default=CURVES, help="curve samples (default: docs/stats/site_curves.json)")
    ap.add_argument("--out", type=Path, default=OUT, help="output PNG (default: docs/figures/social_preview.png)")
    a = ap.parse_args(argv)
    print("wrote", draw(json.loads(a.curves.read_text()), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
