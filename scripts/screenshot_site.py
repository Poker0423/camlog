"""Screenshot the project page (docs/site/index.html) at desktop and mobile widths with headless Chromium.

A visual check of the generated page: full-page PNGs per viewport, plus a report of any element wider than the
viewport (horizontal scrolling on a phone), any failed request (the CSS, a script), any image that did not decode
and any video whose metadata did not load. Exits 1 if anything is found. Chromium aborts a video's request once it
has the metadata (``net::ERR_ABORTED``), so media requests are judged by the video element instead.

Usage:
    python scripts/screenshot_site.py --out runs/site            # desktop.png (1280 px) and mobile.png (390 px)
    python scripts/screenshot_site.py --page _site/site/index.html --out /tmp/shots

Needs Playwright and its Chromium (``pip install -e ".[report]"`` then ``playwright install chromium``).
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = {"desktop": (1280, 800), "mobile": (390, 844)}

# elements whose right edge passes the viewport; scrollable table wrappers clip their content, so skip those
OVERFLOW_JS = """() => {
  const w = document.documentElement.clientWidth;
  const out = [];
  for (const el of document.querySelectorAll('body *')) {
    if (el.closest('.table-wrap, pre')) continue;
    const r = el.getBoundingClientRect();
    if (r.right > w + 1) out.push(el.tagName.toLowerCase() + (el.className ? '.' + el.className : ''));
  }
  return out;
}"""
BROKEN_MEDIA_JS = """() => [
  ...[...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => 'image ' + i.src),
  ...[...document.querySelectorAll('video')].filter(v => v.readyState < 1 || v.error).map(v => 'video ' + v.src),
]"""


def _record_failure(problems: list[str], viewport: str, request: Any) -> None:
    """Note a failed request, except media: Chromium aborts a video's request on purpose after the metadata."""
    if request.resource_type != "media":
        problems.append(f"{viewport}: request failed: {request.url} ({request.failure})")


def shoot(page_path: Path, out_dir: Path) -> list[str]:
    """Write one full-page PNG per viewport; return the problems found (overflow, failed requests)."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, (width, height) in VIEWPORTS.items():
            page = browser.new_page(viewport={"width": width, "height": height})
            page.on("requestfailed", partial(_record_failure, problems, name))
            page.goto(page_path.resolve().as_uri(), wait_until="load")
            try:  # give the video time to decode its first frame, so the screenshot shows it
                page.wait_for_function("[...document.querySelectorAll('video')].every(v => v.readyState >= 2)",
                                       timeout=10_000)
            except PlaywrightTimeout:
                pass  # reported below
            problems += [f"{name}: did not load: {m}" for m in page.evaluate(BROKEN_MEDIA_JS)]
            problems += [f"{name}: wider than the viewport: {el}" for el in page.evaluate(OVERFLOW_JS)]
            page.screenshot(path=str(out_dir / f"{name}.png"), full_page=True)
            page.close()
        browser.close()
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--page", type=Path, default=ROOT / "docs" / "site" / "index.html")
    ap.add_argument("--out", type=Path, required=True, help="directory for desktop.png and mobile.png")
    args = ap.parse_args(argv)
    problems = shoot(args.page, args.out)
    for p in problems:
        print(p)
    print(f"screenshots: {', '.join(str(args.out / f'{n}.png') for n in VIEWPORTS)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
