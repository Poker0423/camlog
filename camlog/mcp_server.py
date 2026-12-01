"""MCP (stdio) server that gives a model access to the frames of ONE question and nothing else.

Environment:
  CAMLOG_FRAMES  frame paths joined by '|', in clip order
  CAMLOG_ARM     view     : view_frame only (the no-tools control)
                 measure  : + frame_stats, sample_region, find_patches
                 full     : + curve_table, candidate_check, decode_region
                 expert   : + specialist_model (needs CAMLOG_CKPT)

The model addresses frames by number (1..N); it never sees a file path.
"""
from __future__ import annotations

import json
import os

from mcp.server.fastmcp import FastMCP, Image

from camlog import measure

FRAMES = [p for p in os.environ.get("CAMLOG_FRAMES", "").split("|") if p]
ARM = os.environ.get("CAMLOG_ARM", "view")
ARMS = ("view", "measure", "full", "expert")
CKPT = os.environ.get("CAMLOG_CKPT", "")
if ARM not in ARMS:
    raise SystemExit(f"CAMLOG_ARM must be one of {ARMS}")
LEVEL = ARMS.index(ARM)

mcp = FastMCP("camlog")


def _path(frame: int) -> str:
    if not 1 <= int(frame) <= len(FRAMES):
        raise ValueError(f"frame must be between 1 and {len(FRAMES)}")
    return FRAMES[int(frame) - 1]


def _js(o) -> str:
    return json.dumps(o, separators=(",", ":"))


def _safe(fn, *args):
    """Run a measurement; errors are reported without file paths (the model must never learn them)."""
    try:
        return fn(*args)
    except ValueError:
        raise
    except Exception as ex:
        raise RuntimeError(f"measurement failed ({type(ex).__name__})") from None


@mcp.tool()
def view_frame(frame: int) -> Image:
    """Show a frame of the clip as an image. `frame` is 1-based."""
    return Image(data=_safe(measure.view_png, _path(frame)), format="png")


if LEVEL >= 1:
    @mcp.tool()
    def frame_stats(frame: int) -> str:
        """Whole-frame measurements in 10-bit code values (0-1023): per-channel percentiles, black floor,
        highlight maximum / clip plateau, luma histogram and the levels of flat neutral patches."""
        return _js(_safe(measure.frame_stats, _path(frame)))

    @mcp.tool()
    def sample_region(frame: int, x: float, y: float, w: float, h: float) -> str:
        """Eyedropper: mean / spread of R, G, B code values (10-bit) inside a rectangle. x, y, w, h are
        fractions of the frame (0-1), origin at the top-left corner."""
        return _js(_safe(measure.sample_region, _path(frame), x, y, w, h))

    @mcp.tool()
    def find_patches(frame: int) -> str:
        """Automatically found flat (low-texture) patches across the brightness range and the most saturated
        patches, each with its region and mean R, G, B code values (10-bit)."""
        return _js(_safe(measure.patches, _path(frame)))

if LEVEL >= 2:
    @mcp.tool()
    def curve_table() -> str:
        """Published key code values (10-bit) of every candidate Log curve: black, 18 % grey, 90 % white,
        sensor clip and code values per stop."""
        return _js(measure.curve_table())

    @mcp.tool()
    def candidate_check(frame: int) -> str:
        """Decode the frame with every candidate curve's published formula and report physical consistency:
        shadows below the curve's black level, negative decoded light, colours outside the spectral locus,
        implied exposure. Lists the curves that are physically ruled out."""
        return _js(_safe(measure.candidate_check, _path(frame)))

    @mcp.tool()
    def decode_region(frame: int, x: float, y: float, w: float, h: float, curve: str) -> str:
        """Decode the mean colour of a rectangle (fractions of the frame) to scene-linear light with one
        candidate curve (`curve` is an id from curve_table, e.g. sony_slog3) and give its level in stops
        relative to 18 % grey."""
        return _js(_safe(measure.decode_region, _path(frame), x, y, w, h, curve))

if LEVEL >= 3:
    @mcp.tool()
    def specialist_model() -> str:
        """A small classifier trained ONLY on synthetic renders of the published formulas (it has never seen
        real footage). Returns its top class probabilities for the clip and for each frame. It can be wrong
        on real footage: treat it as one more piece of evidence to cross-check against your measurements."""
        return _js(_safe(measure.specialist, tuple(FRAMES), CKPT))


if __name__ == "__main__":
    mcp.run()
