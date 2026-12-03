"""The README's overview figure: what goes in, the two tracks, what comes out and how it is scored.

    python scripts/overview_figure.py                       # -> docs/figures/overview.png
    python scripts/overview_figure.py --out /tmp/figs       # somewhere else

A box-and-arrow diagram drawn with matplotlib, in the palette of ``camlog.figures`` (blue = the specialist,
orange = the LLM agents). The input frames are the demo's example clip (a CC0 scene that camlog rendered with
S-Log3, ``camlog/demo/examples``), not benchmark data, so the figure can be redistributed. The only numbers in
it, the clip counts of the two slices, are read from ``docs/stats/{dev,test}.json`` (written by
``camlog.analysis``), so the figure follows a regenerated split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, BLUE_FILL = "#2a78d6", "#eaf2fc"
ORANGE, ORANGE_FILL = "#e2601f", "#fdf0e8"
FRAMES = [ROOT / "camlog" / "demo" / "examples" / f"piazza_slog3_{i}.webp" for i in (1, 2, 3)]


def _box(ax, x0: float, y0: float, x1: float, y1: float, title: str, body: str,
         edge: str = GRID, fill: str = SURFACE) -> None:
    """A rounded box with a bold title line and a smaller body, centred."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.4, edgecolor=edge, facecolor=fill))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.text(cx, cy + 1.3, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(cx, cy + 0.9, body, ha="center", va="top", fontsize=8, color=INK2, linespacing=1.35)


def _arrow(ax, start: tuple[float, float], end: tuple[float, float], color: str = INK2, label: str = "",
           dashed: bool = False, both: bool = False, label_xy: tuple[float, float] | None = None) -> None:
    """A straight arrow, optionally dashed / double-headed, with a small label next to its midpoint."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11,
                                 linewidth=1.4, color=color, linestyle=(0, (4, 3)) if dashed else "-",
                                 shrinkA=0, shrinkB=0))
    if label:
        x, y = label_xy or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.8)
        ax.text(x, y, label, ha="center", va="bottom", fontsize=7.5, color=color, style="italic")


def draw(n_dev: int, n_test: int, frames: list[Path]) -> plt.Figure:
    """The overview diagram on a 100 x 40 canvas (1 unit = 0.1 in, so the text stays legible at README width)."""
    fig = plt.figure(figsize=(10, 4), facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # input: three frames of one clip
    ax.text(9, 37.6, "3 frames, no metadata", ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=INK)
    w, gap, top = 15.0, 0.9, 35.6
    for i, path in enumerate(frames):
        img = Image.open(path).convert("RGB")
        h = w * img.height / img.width
        y1 = top - i * (h + gap)
        ax.imshow(img, extent=(1.5, 1.5 + w, y1 - h, y1), zorder=2)
    ax.text(9, 3.2, f"CameraLogBench real footage\n{n_dev} dev clips (all tuning)\n{n_test} test clips (run once)",
            ha="center", va="center", fontsize=8, color=INK2, linespacing=1.35)

    # track 1: the specialist, trained offline on synthetic renders only
    ax.text(24, 38.6, "Track 1 · specialist (no LLM)", ha="left", va="center", fontsize=8.5, color=BLUE,
            fontweight="bold")
    _box(ax, 24, 29.5, 47, 37, "Vendor Log formulas", "official cameralogbench code\n× CC0 HDR panoramas",
         BLUE, BLUE_FILL)
    _box(ax, 53, 29.5, 75, 37, "Synthetic renders", "GPU renderer + camera model\n(exposure, WB, clipping, noise)",
         BLUE, BLUE_FILL)
    _arrow(ax, (47, 33.25), (53, 33.25), BLUE)
    _box(ax, 53, 17, 75, 25, "Specialist", "ResNet-18 + histogram MLP\nCPU, seconds per clip", BLUE, BLUE_FILL)
    _arrow(ax, (64, 29.5), (64, 25), BLUE, "train", label_xy=(66.3, 26.6))

    # track 2: tool-calling LLM agents
    ax.text(24, 13.2, "Track 2 · LLM agents", ha="left", va="center", fontsize=8.5, color=ORANGE,
            fontweight="bold")
    _box(ax, 24, 2.5, 47, 11.5, "Hermetic MCP server", "the question's frames\n+ measurement tools",
         ORANGE, ORANGE_FILL)
    _box(ax, 53, 2.5, 75, 11.5, "LLM agent", "Claude Opus 5.5 · GPT-6.2 Sol\nframes / tools / + specialist",
         ORANGE, ORANGE_FILL)
    _arrow(ax, (47, 7), (53, 7), ORANGE, "tool calls", both=True, label_xy=(50, 11.9))
    _arrow(ax, (53, 17), (40, 11.5), BLUE, "as a tool", dashed=True, label_xy=(45.0, 15.2))

    # frames into both tracks
    _arrow(ax, (17, 21), (53, 21), INK2)
    _arrow(ax, (17, 7), (24, 7), INK2)

    # output and evaluation
    _box(ax, 81, 17, 99, 31, "Answer", "one of 17 options:\n15 Log curves,\nnot_log, undetermined")
    _box(ax, 81, 2.5, 99, 12.5, "Evaluation", "official scorer,\nclip-bootstrap 95 % CIs,\npaired tests (Holm)")
    _arrow(ax, (75, 21), (81, 21), BLUE)
    ax.plot([75, 78, 78], [7, 7, 19], color=ORANGE, linewidth=1.4, solid_joinstyle="miter")
    _arrow(ax, (78, 19), (81, 19), ORANGE)
    _arrow(ax, (90, 17), (90, 12.5), INK2)
    return fig


def main(argv: list[str] | None = None) -> None:
    """Write overview.png (PNG only: the embedded frames would make an SVG as large as the PNG)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats-dir", type=Path, default=ROOT / "docs" / "stats",
                    help="directory with dev.json and test.json from camlog.analysis (clip counts)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = ap.parse_args(argv)
    n_dev, n_test = (json.loads((args.stats_dir / f"{s}.json").read_text())["n_clips"] for s in ("dev", "test"))
    fig = draw(n_dev, n_test, FRAMES)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "overview.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
