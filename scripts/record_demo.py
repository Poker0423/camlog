"""Record the demo video: film `camlog demo` and the project page in headless Chromium, encode docs/demo/demo.mp4.

    pip install 'camlog[model,demo,record]' && playwright install chromium
    python scripts/build_site.py      # the results part films docs/site/index.html as it is on disk
    python scripts/record_demo.py --ckpt runs/model/camera_both{,_s1,_s2}/ckpt.pt

The video has two parts. (1) The app: it is started in-process on a free local port and Playwright clicks
through the shipped example clips. (2) The results: Playwright opens the static project page
(``docs/site/index.html``, a file:// URL, no network) and films the approach diagram, the test-slice chart and
table, a recorded agent transcript and the Opus vs GPT-6.2 Sol comparison. Screenshots are 1920x960 (a 1280x640
viewport at device scale 1.5, so the text stays readable); each shot is held for a few seconds and scrolls are
rendered as short sequences of screenshots. ffmpeg then joins the frames, pads them to 1920x1080 with a caption
band below the page (so captions never hide the page) and burns in one caption per shot with ``drawtext``.

Nothing on screen is typed in by hand: captions that quote an example's result (a decision, a count of ruled-out
curves) are filled in from the app's own output, captions that quote a benchmark number are
``{{num:<key>:<format>}}`` placeholders resolved through ``docs/numbers.yml`` to ``docs/stats/*.json`` (the same
resolver as the project page), and the transcript caption comes from ``docs/stats/site_traces.json``.

Outputs (overwritten): ``demo.mp4`` (H.264, 1080p, at most 150 s), ``demo.gif`` (the first example only, 960 px
wide, under 8 MB) and ``demo_manifest.json`` (shot list with times and captions, the numbers quoted and their
keys, and the app's decisions), all in ``--out`` (default docs/demo). ``tests/test_demo_media.py`` checks the
manifest against the current statistics.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # record the code of this checkout, not whatever camlog is installed

sys.path.insert(0, str(ROOT / "scripts"))
import build_site  # noqa: E402  (the project page's number formatting and placeholder resolver)
import yaml  # noqa: E402

from camlog import cli  # noqa: E402
from camlog.demo import examples, views  # noqa: E402

FFMPEG = os.environ.get("FFMPEG", shutil.which("ffmpeg") or "/bin/ffmpeg")
FONT = os.environ.get("CAMLOG_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
VIEW_W, VIEW_H, SCALE = 1280, 640, 1.5            # screenshots are 1920x960
OUT_W, OUT_H = 1920, 1080                         # + a 120 px caption band
FPS = 25
MAX_SECONDS = 150.0                               # + terminal.gif and an end card stays under 3 minutes
GIF_MAX_BYTES = 8 * 1024 * 1024
MP4_MAX_BYTES = 10 * 1024 * 1024                  # the video is committed; keep the repository light
CRF = 30                                          # x264 quality: page text stays sharp at 1080p
CAPTION_SIZE = 34
CAPTION_MAX_W = OUT_W - 80                        # px; a longer caption would run off the frame
SITE = ROOT / "docs" / "site" / "index.html"
TRACES = ROOT / "docs" / "stats" / "site_traces.json"
NAV_H, FILTERS_H = 60, 150                        # CSS px hidden under the page's sticky nav / results filters
TRACE_CASE = "expert_win"                         # the transcript shown: the agent overrides the specialist


@dataclass
class Shot:
    caption: str
    numbers: dict[str, str] = field(default_factory=dict)               # "key:format" -> text quoted
    frames: list[tuple[Path, float]] = field(default_factory=list)      # (png, seconds on screen)

    @property
    def seconds(self) -> float:
        return sum(d for _, d in self.frames)


class Recorder:
    """Screenshots of one Playwright page, grouped into captioned shots."""

    def __init__(self, page, workdir: Path):
        self.page, self.dir, self.shots, self.n = page, workdir, [], 0

    def _snap(self) -> Path:
        self.n += 1
        path = self.dir / f"f{self.n:05d}.png"
        self.page.screenshot(path=str(path))
        return path

    def shot(self, caption: str, hold: float) -> None:
        """A new captioned shot showing the page as it is now for `hold` seconds.

        ``{{num:<key>:<format>}}`` placeholders in the caption are filled in from docs/stats (see `fill`).
        """
        text, numbers = fill(caption)
        self.shots.append(Shot(text, numbers, [(self._snap(), hold)]))

    def hold(self, seconds: float) -> None:
        """Extend the current shot with a fresh screenshot (e.g. after the page changed)."""
        self.shots[-1].frames.append((self._snap(), seconds))

    def scroll_to(self, selector: str | None, steps: int = 12, offset: int = 40) -> None:
        """Smoothly scroll so `selector` is at the top of the viewport (None = page top), recording each step."""
        start = self.page.evaluate("window.scrollY")
        if selector is None:
            target = 0
        else:
            box = self.page.locator(selector).first.bounding_box()
            target = max(0, start + box["y"] - offset)
        target = min(target, self.page.evaluate("document.documentElement.scrollHeight - window.innerHeight"))
        for k in range(1, steps + 1):
            t = k / steps
            ease = t * t * (3 - 2 * t)
            self.page.evaluate(f"window.scrollTo(0, {start + (target - start) * ease})")
            self.shots[-1].frames.append((self._snap(), 1.0 / FPS * 2))


NUM = build_site.PLACEHOLDER


def fill(template: str) -> tuple[str, dict[str, str]]:
    """A caption with its ``{{num:<key>:<format>}}`` placeholders resolved, and the numbers it quotes.

    The key map is docs/numbers.yml and the formats are those of the project page (`build_site.fmt`), so the video
    shows the same digits as the README and the page. The text is plain (no HTML entities) and must fit the frame.
    """
    key_map = yaml.safe_load((ROOT / "docs" / "numbers.yml").read_text())
    numbers: dict[str, str] = {}

    def sub(m) -> str:
        name = m.group(1).strip()
        if not name.startswith("num:"):
            raise KeyError(f"caption placeholder {name!r}: only {{{{num:<key>:<format>}}}} is supported")
        numbers[name[4:]] = html.unescape(build_site.render(m.group(0), key_map, {}))
        return numbers[name[4:]]

    text = NUM.sub(sub, template)
    width = caption_width(text)
    if width > CAPTION_MAX_W:
        raise ValueError(f"caption is {width} px wide, more than {CAPTION_MAX_W} px: {text!r}")
    return text, numbers


def caption_width(text: str) -> int:
    """Width in pixels of a caption as drawtext renders it (same font and size)."""
    from PIL import ImageFont

    return int(ImageFont.truetype(FONT, CAPTION_SIZE).getlength(text))


def trace_case(category: str = TRACE_CASE) -> tuple[int, dict]:
    """Index (= tab of the page's trace viewer) and record of the recorded transcript shown in the video."""
    cases = json.loads(TRACES.read_text())["cases"]
    for i, c in enumerate(cases):
        if c["category"] == category:
            return i, c
    raise KeyError(f"no {category!r} case in {TRACES}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_example(page, name: str, timeout_ms: int = 120_000) -> None:
    """Click an example button and wait until the decision for that example is on the page."""
    page.click(f"#ex-{name}")
    page.locator("#decision").filter(has_text=f"Shipped example {name}").wait_for(timeout=timeout_ms)
    page.locator("#preview img").first.wait_for(timeout=timeout_ms)
    page.wait_for_timeout(800)                    # let the plots finish drawing


def verdict(r: dict) -> str:
    """'correct' / 'wrong' / 'abstained' for one example, from the app's decision line."""
    if "undetermined" in r["decision"]:
        return "abstained"
    return "correct" if r["decision"].split()[1] == r["curve"] else "wrong"


def summarise(res_md: str) -> str:
    """'Decision: X' line of the app's decision markdown, without markdown syntax."""
    for line in res_md.splitlines():
        if line.startswith("### "):
            return line[4:].replace("**", "").strip()
    return ""


def top3(gallery: list[tuple]) -> list[list]:
    """[[curve, probability], ...] of the app's decoded previews (labels ``"<curve> · p 0.42 · ..."``)."""
    out = []
    for _, label in gallery[1:]:                    # the first image is the frame as recorded
        curve, prob, *_ = label.split(" · ")
        out.append([curve, float(prob.removeprefix("p "))])
    return out


def record(url: str, analyse, workdir: Path, site: Path = SITE) -> tuple[list[Shot], dict]:
    """Drive the app, then the project page; return the captioned shots plus the app's results for the examples."""
    from playwright.sync_api import sync_playwright

    exs = {e["name"]: e for e in examples()}
    results = {}
    for name, e in exs.items():                     # the same handler the page calls: captions quote its output
        decision, _, rows, _, gallery, _ = analyse(e["paths"])
        verdicts = [str(r[views.EVIDENCE_HEADERS.index("formula check")]) for r in rows]
        ruled = sum(1 for v in verdicts if v.startswith("ruled out"))
        results[name] = {"curve": e["curve"], "decision": summarise(decision), "top3": top3(gallery),
                         "ruled_out_curves": ruled,
                         "curves_checked": sum(1 for v in verdicts if not v.startswith("n/a"))}
    a, b, c = "piazza_slog3", "cafe_logc3", "pines_display"
    tab, case = trace_case()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=SCALE)
        page.goto(url)
        page.locator("#analyse").wait_for()
        page.wait_for_timeout(1500)
        rec = Recorder(page, workdir)
        # ---- part 1: the app on the three shipped examples
        rec.shot("camlog: which Log curve did this camera record? 1-3 frames in, evidence out. CPU only, no LLM.", 5)
        rec.shot("Upload frames or a clip, or pick an example: CC0 scenes rendered by camlog, not benchmark data.", 3)
        run_example(page, a)
        rec.hold(4)
        r = results[a]
        rec.shot(f"Rendered with {r['curve']}. {r['decision']}: {verdict(r)}.", 5)
        rec.scroll_to("#decision")
        rec.hold(4)
        rec.shot("Specialist probabilities; the table lists the formula check for every curve.", 1)
        rec.scroll_to("#probs")
        rec.hold(6)
        rec.shot("Waveform and histogram in 10-bit code values, with the top curve's black / grey / white levels.", 1)
        rec.scroll_to("#waveform")
        rec.hold(6)
        rec.shot("Decode the middle frame with each top-3 curve, through the same display transform.", 1)
        rec.scroll_to("#preview")
        rec.hold(7)
        r = results[c]
        rec.shot(f"A display-referred clip: the published formulas rule out {r['ruled_out_curves']} of "
                 f"{r['curves_checked']} Log curves.", 1)
        rec.scroll_to(None)
        run_example(page, c)
        rec.hold(3)
        rec.scroll_to("#probs")
        rec.hold(6)
        r = results[b]
        rec.shot(f"Rendered with {r['curve']}. {r['decision']}: {verdict(r)}. The specialist is only a hint.", 1)
        rec.scroll_to(None)
        run_example(page, b)
        rec.hold(3)
        rec.scroll_to("#decision")
        rec.hold(5)
        rec.scroll_to("#preview")
        rec.hold(5)
        # ---- part 2: the benchmark results, on the project page (numbers from docs/stats)
        rec.page = page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=SCALE)
        page.goto(site.resolve().as_uri())
        page.locator("#bars-chart svg").first.wait_for()
        page.locator(f"#trace-tab-{tab}").click()
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(800)
        rec.shot("Results on {{num:test_n_log:int}} real Log clips of the held-out test slice, run once. "
                 "[ ] = 95 % CI.", 5)
        rec.shot("Two tracks: a specialist trained only on synthetic renders, and LLM agents with measurement tools.",
                 1)
        rec.scroll_to("#approach .diagram", offset=NAV_H)
        rec.hold(8)
        rec.shot("Specialist alone {{num:acc_specialist:ci}}, training-free formula baseline "
                 "{{num:acc_formula:est}}.", 1)
        rec.scroll_to("#bars-fig", offset=FILTERS_H)
        rec.hold(7)
        rec.shot("Claude Opus 5.5: frames only {{num:acc_opus_view:est}}, + tools {{num:acc_opus_full:est}}, "
                 "+ specialist tool {{num:acc_opus_expert:ci}}.", 1)
        rec.scroll_to("#results figure.table thead", offset=FILTERS_H)
        rec.hold(7)
        rec.shot("GPT-6.2 Sol + specialist {{num:acc_sol_expert:ci}}. Sol minus Opus, same prompts: "
                 "{{num:r0_pair_sol_opus_expert:sci}}.", 1)
        rec.scroll_to("#results figure.table tbody tr:nth-child(5)", offset=FILTERS_H)
        rec.hold(7)
        spec, verdict_word = case["specialist"], "correct" if case["correct"] else "wrong"
        rec.shot(f"Recorded Opus transcript: the specialist tool said {spec}; Opus measured, answered "
                 f"{case['pred']}: {verdict_word}.", 1)
        rec.scroll_to("#traces", offset=NAV_H)
        rec.hold(4)
        rec.scroll_to("#trace-panel .steps li:nth-child(3)", offset=60)
        rec.hold(6)
        rec.shot("No system is right on even a quarter of Log clips (best: {{num:acc_sol_view:est}}): far from "
                 "solved, and the report says why.", 1)
        rec.scroll_to("#results .findings", offset=FILTERS_H + 50)
        rec.hold(6)
        rec.scroll_to(None)
        rec.shot("pip install -e '.[model,demo]'   then   camlog demo      Report, code, how to reproduce: in the repo",
                 4)
        browser.close()
    return rec.shots, results


def _esc(path: Path) -> str:
    """A path inside an ffmpeg filter argument."""
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def encode(shots: list[Shot], workdir: Path, mp4: Path) -> list[dict]:
    """Concatenate the screenshots and burn in one caption per shot (drawtext). Returns the shot list with times."""
    lines, timeline, t = [], [], 0.0
    filters = [f"fps={FPS}", f"scale={OUT_W}:-2", f"pad={OUT_W}:{OUT_H}:0:0:color=0x191919", "format=yuv420p"]
    last = None
    for i, s in enumerate(shots):
        txt = workdir / f"caption{i:02d}.txt"
        txt.write_text(s.caption)
        for png, dur in s.frames:
            lines += [f"file '{png}'", f"duration {dur:.4f}"]
            last = png
        filters.append(f"drawtext=fontfile='{_esc(Path(FONT))}':textfile='{_esc(txt)}':fontcolor=white:"
                       f"fontsize={CAPTION_SIZE}:expansion=none:"
                       f"x=(w-text_w)/2:y=h-60-text_h/2:enable='between(t,{t:.3f},{t + s.seconds:.3f})'")
        timeline.append({"start_s": round(t, 2), "end_s": round(t + s.seconds, 2), "caption": s.caption,
                         **({"numbers": s.numbers} if s.numbers else {})})
        t += s.seconds
    lines.append(f"file '{last}'")                    # the concat demuxer ignores the last duration otherwise
    lst = workdir / "frames.txt"
    lst.write_text("\n".join(lines) + "\n")
    script = workdir / "filters.txt"
    script.write_text(",\n".join(filters))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-filter_script:v", str(script), "-t", f"{t:.3f}", "-c:v", "libx264", "-preset", "slow",
                    "-crf", str(CRF), "-tune", "stillimage", "-movflags", "+faststart", "-r", str(FPS), str(mp4)],
                   check=True)
    return timeline


def make_gif(mp4: Path, gif: Path, start: float, end: float) -> None:
    """A short 960 px GIF of [start, end] of the video, shrunk until it is under GIF_MAX_BYTES."""
    for width, fps in ((960, 8), (800, 6), (640, 5)):
        vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
              f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}",
                        "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
        if gif.stat().st_size < GIF_MAX_BYTES:
            return
    raise SystemExit(f"{gif} is still {gif.stat().st_size / 2**20:.1f} MB")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", help="specialist checkpoint(s) (default: $CAMLOG_CKPT / cache, as the CLI)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo")
    a = ap.parse_args(argv)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    from camlog.demo import app

    ckpts = cli.resolve_checkpoints(a.ckpt)
    threshold, source = cli.resolve_threshold("auto", ckpts)
    port = free_port()
    blocks = app.launch(ckpts, threshold, source, port=port, block=False)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="camlog-rec-") as tmp:
            t0 = time.time()
            shots, results = record(f"http://127.0.0.1:{port}/", app.make_analyse(ckpts, threshold, source),
                                    Path(tmp))
            print(f"recorded {sum(len(s.frames) for s in shots)} screenshots in {time.time() - t0:.0f} s", flush=True)
            total = sum(s.seconds for s in shots)
            if total > MAX_SECONDS:
                raise SystemExit(f"the shot list runs {total:.1f} s > {MAX_SECONDS} s")
            timeline = encode(shots, Path(tmp), a.out / "demo.mp4")
    finally:
        blocks.close()
    if (a.out / "demo.mp4").stat().st_size > MP4_MAX_BYTES:
        raise SystemExit(f"demo.mp4 is {(a.out / 'demo.mp4').stat().st_size / 2**20:.1f} MB > "
                         f"{MP4_MAX_BYTES / 2**20:.0f} MB; raise CRF or shorten the shot list")
    gif_end = timeline[6]["start_s"]                  # the first example: upload -> decision -> evidence -> decode
    make_gif(a.out / "demo.mp4", a.out / "demo.gif", timeline[1]["start_s"], gif_end)
    manifest = {"video": "demo.mp4", "gif": "demo.gif", "gif_range_s": [timeline[1]["start_s"], gif_end],
                "duration_s": timeline[-1]["end_s"], "resolution": [OUT_W, OUT_H],
                "checkpoints": [p.name if p.name != "ckpt.pt" else p.parent.name for p in ckpts],
                "abstain_threshold": threshold, "threshold_source": source, "shots": timeline, "examples": results,
                "trace_case": TRACE_CASE, "site": "docs/site/index.html"}
    (a.out / "demo_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for f in ("demo.mp4", "demo.gif"):
        print(f"{a.out / f}: {(a.out / f).stat().st_size / 2**20:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
