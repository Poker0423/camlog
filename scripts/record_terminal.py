"""Terminal demo GIF of `camlog predict`, rendered with Pillow from the command's real output.

asciinema's GIF renderer (agg) is not pip-installable, so this script runs the commands itself and draws a
scripted terminal: the command is "typed", then its captured stdout appears line by line. The commands run in a
scratch directory where ``examples/`` and the checkpoints are symlinked under short names, so the command shown
is the command that ran (``python -m camlog`` is the same program as ``camlog``; the frame glob is expanded as
a shell would expand it).

    python scripts/record_terminal.py --ckpt runs/model/camera_both{,_s1,_s2}/ckpt.pt

Writes ``docs/demo/terminal.gif`` (override with ``--out``).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "camlog" / "demo" / "examples"
FONT = os.environ.get("CAMLOG_MONO_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
COLS, ROWS, SIZE, PAD = 112, 24, 15, 16
BG, FG, PROMPT, DIM = (25, 25, 25), (230, 230, 230), (90, 200, 120), (150, 150, 150)
CLIPS = ("piazza_slog3", "pines_display")


def run(cmd: list[str], cwd: Path) -> list[str]:
    """Run `camlog <cmd>` from this checkout and return its stdout lines, wrapped to the terminal width."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "COLUMNS": str(COLS)}
    out = subprocess.run([sys.executable, "-m", "camlog", *cmd], cwd=cwd, env=env, check=True, text=True,
                         capture_output=True).stdout
    lines: list[str] = []
    for line in out.rstrip("\n").splitlines():
        lines.extend(textwrap.wrap(line, COLS, subsequent_indent="  ") or [""])
    return lines


class Terminal:
    """A fixed-size character screen drawn into GIF frames."""

    def __init__(self) -> None:
        self.font = ImageFont.truetype(FONT, SIZE)
        box = self.font.getbbox("M")
        self.cw, self.ch = box[2] - box[0], round(SIZE * 1.35)
        self.size = (COLS * self.cw + 2 * PAD, ROWS * self.ch + 2 * PAD)
        self.lines: list[tuple[str, tuple]] = []
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []

    def frame(self, ms: int, cursor: bool = False) -> None:
        img = Image.new("RGB", self.size, BG)
        d = ImageDraw.Draw(img)
        visible = self.lines[-ROWS:]
        for i, (text, color) in enumerate(visible):
            y = PAD + i * self.ch
            if text.startswith("$ "):
                d.text((PAD, y), "$", font=self.font, fill=PROMPT)
                d.text((PAD + 2 * self.cw, y), text[2:], font=self.font, fill=FG)
            else:
                d.text((PAD, y), text, font=self.font, fill=color)
        if cursor:
            last = visible[-1][0] if visible else ""
            x, y = PAD + len(last) * self.cw, PAD + (len(visible) - 1) * self.ch
            d.rectangle([x, y + 2, x + self.cw - 1, y + self.ch - 2], fill=FG)
        self.frames.append(img)
        self.durations.append(ms)

    def type(self, command: str) -> None:
        self.lines.append(("$ ", FG))
        for k in range(0, len(command) + 1, 3):
            self.lines[-1] = ("$ " + command[:k], FG)
            self.frame(40, cursor=True)
        self.lines[-1] = ("$ " + command, FG)
        self.frame(500, cursor=True)

    def output(self, lines: list[str], hold_ms: int) -> None:
        for line in lines:
            color = DIM if line.startswith(("Note", "  (see", "Abstain")) else FG
            self.lines.append((line, color))
            self.frame(70)
        self.lines.append(("$ ", FG))
        self.frame(hold_ms, cursor=True)
        self.lines.pop()

    def save(self, path: Path) -> None:
        pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=16) for f in self.frames]
        pal[0].save(path, save_all=True, append_images=pal[1:], duration=self.durations, loop=0, optimize=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="specialist checkpoint(s), shown by their run name")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "terminal.gif")
    a = ap.parse_args(argv)
    term = Terminal()
    with tempfile.TemporaryDirectory(prefix="camlog-term-") as tmp:
        cwd = Path(tmp)
        (cwd / "examples").symlink_to(EXAMPLES)
        names = []
        for c in a.ckpt:
            p = Path(c).resolve()
            name = f"{p.parent.name}.pt" if p.name == "ckpt.pt" else p.name
            (cwd / name).symlink_to(p)
            names.append(name)
        for clip in CLIPS:
            # shown with shell globs; run with them expanded the way a shell would (sorted matches)
            shown = ["predict", f"examples/{clip}_*.webp", "--ckpt", *names, "--top", "4"]
            cmd = [w for arg in shown for w in (sorted(str(p.relative_to(cwd)) for p in cwd.glob(arg))
                                                 if "*" in arg else [arg])]
            term.type("camlog " + " ".join(shown))
            term.output(run(cmd, cwd), 6000)
            term.lines.append(("", FG))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    term.save(a.out)
    print(f"{a.out}: {len(term.frames)} frames, {sum(term.durations) / 1000:.1f} s, "
          f"{a.out.stat().st_size / 2**20:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
