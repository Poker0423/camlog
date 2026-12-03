"""Screenshot the project page (docs/site/index.html) at desktop and mobile widths, light and dark, in Chromium.

A visual check of the generated page: one full-page PNG per viewport and colour scheme, plus a report of any
console error or warning, any uncaught script error, any element wider than the viewport (horizontal scrolling on
a phone), any failed request (the CSS, a script), any image that did not decode, any video whose metadata did not
load and any chart container the script left empty. Exits 1 if anything is found. Chromium aborts a video's
request once it has the metadata (``net::ERR_ABORTED``), so media requests are judged by the video element instead.

Usage:
    python scripts/screenshot_site.py --out runs/site   # {desktop (1440 px), mobile (390 px)}-{light,dark}.png
    python scripts/screenshot_site.py --page _site/site/index.html --out /tmp/shots

Needs Playwright and its Chromium (``pip install -e ".[report]"`` then ``playwright install chromium``).
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = {"desktop": (1440, 900), "mobile": (390, 844)}
SCHEMES = ("light", "dark")

# elements whose right edge passes the viewport; scrollable table wrappers clip their content, so skip those
OVERFLOW_JS = """() => {
  const w = document.documentElement.clientWidth;
  const out = [];
  for (const el of document.querySelectorAll('body *')) {
    if (el.closest('.table-wrap, pre, .scroll-x, .table-view, .toc, .tabs')) continue;
    const r = el.getBoundingClientRect();
    const cls = el.getAttribute('class');
    if (r.right > w + 1) out.push(el.tagName.toLowerCase() + (cls ? '.' + cls : '')
      + (el.tagName.toLowerCase() === 'text' ? ' "' + el.textContent + '"' : ''));
  }
  return out;
}"""
BROKEN_MEDIA_JS = """() => [
  ...[...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => 'image ' + i.src),
  ...[...document.querySelectorAll('video')].filter(v => v.readyState < 1 || v.error).map(v => 'video ' + v.src),
]"""
# chart containers app.js must fill (an empty one means the script failed silently)
EMPTY_CHARTS_JS = """() => [...document.querySelectorAll('.chart, .multiples, #trace-panel')]
  .filter(el => !el.querySelector('svg, ol, figure')).map(el => '#' + el.id)"""


def _record_failure(problems: list[str], viewport: str, request: Any) -> None:
    """Note a failed request, except media: Chromium aborts a video's request on purpose after the metadata."""
    if request.resource_type != "media":
        problems.append(f"{viewport}: request failed: {request.url} ({request.failure})")


def _console(problems: list[str], name: str, msg: Any) -> None:
    """Note a console error or warning (the page logs nothing when it works)."""
    if msg.type in ("error", "warning"):
        problems.append(f"{name}: console {msg.type}: {msg.text}")


def _script_error(problems: list[str], name: str, err: Any) -> None:
    """Note an uncaught exception of the page's script."""
    problems.append(f"{name}: script error: {err}")


def shoot(page_path: Path, out_dir: Path) -> list[str]:
    """Write one full-page PNG per viewport and colour scheme; return the problems found."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for view, (width, height) in VIEWPORTS.items():
            for scheme in SCHEMES:
                name = f"{view}-{scheme}"
                page = browser.new_page(viewport={"width": width, "height": height}, color_scheme=scheme)
                page.on("requestfailed", partial(_record_failure, problems, name))
                page.on("console", partial(_console, problems, name))
                page.on("pageerror", partial(_script_error, problems, name))
                page.goto(page_path.resolve().as_uri(), wait_until="load")
                try:  # give the video time to decode its first frame, so the screenshot shows it
                    page.wait_for_function("[...document.querySelectorAll('video')].every(v => v.readyState >= 2)",
                                           timeout=10_000)
                except PlaywrightTimeout:
                    pass  # reported below
                problems += [f"{name}: did not load: {m}" for m in page.evaluate(BROKEN_MEDIA_JS)]
                problems += [f"{name}: wider than the viewport: {el}" for el in page.evaluate(OVERFLOW_JS)]
                problems += [f"{name}: empty chart: {el}" for el in page.evaluate(EMPTY_CHARTS_JS)]
                page.screenshot(path=str(out_dir / f"{name}.png"), full_page=True)
                page.close()
        browser.close()
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--page", type=Path, default=ROOT / "docs" / "site" / "index.html")
    ap.add_argument("--out", type=Path, required=True, help="directory for the PNGs (desktop-light.png, ...)")
    args = ap.parse_args(argv)
    problems = shoot(args.page, args.out)
    for p in problems:
        print(p)
    print("screenshots: " + ", ".join(str(args.out / f"{v}-{c}.png") for v in VIEWPORTS for c in SCHEMES))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
