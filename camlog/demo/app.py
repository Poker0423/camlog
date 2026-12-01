"""The gradio app behind `camlog demo` (optional extra: ``pip install 'camlog[demo]'``).

Upload 1-3 frames or one short clip and the page shows, for that clip:

1. the decision: the specialist's top curve, or ``undetermined`` when its confidence is below the abstain
   threshold (the same rule and threshold as ``camlog predict``);
2. the specialist's probabilities, with the curves the published formulas rule out greyed;
3. the formula evidence per curve (``camlog.measure.candidate_check``);
4. a luma waveform and RGB histogram with the top curve's expected black / grey / white levels;
5. the middle frame decoded with each of the top-3 candidate curves.

The app binds to 127.0.0.1 by default and never creates a public share link.
"""
from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import gradio as gr

from camlog import cli
from camlog.demo import EXAMPLES_DIR, examples, views

TITLE = "camlog: which Log curve did this camera record?"
INTRO = (
    "Upload **1-3 frames** (PNG / JPEG / WebP / TIFF) or **one short clip**; all inputs are treated as one clip "
    "from one camera. Two independent checks run on your CPU, with no LLM: a specialist classifier trained "
    "only on synthetic renders of the vendors' formulas, and a formula check that rules out curves which cannot "
    "have produced the pixels. The specialist is often wrong on real footage (docs/findings_test.md): read its "
    "ranking as a hint and the formula check as hard evidence."
)
MAX_IMAGES = 3


def _example_truth(paths: Sequence[str]) -> dict | None:
    """The shipped example these files are (matched by file name), if any."""
    names = {Path(p).name for p in paths}
    for ex in examples():
        if names and names <= set(ex["files"]):
            return ex
    return None


def _decision_md(res: dict | None, details: dict[str, dict], truth: dict | None) -> str:
    lines = []
    if res is None:
        lines.append("### Formula check only\nNo specialist checkpoint was found (start the demo with `--ckpt`), "
                     "so there is no ranking and no abstention decision.")
    else:
        best, label = res["top_class"], cli._curve_info(res["top_class"])[1]
        if res["abstained"]:
            lines.append(f"### Decision: **undetermined** (abstained)\nBest guess `{best}` ({label}) with "
                         f"p = {res['confidence']:.2f}, below the abstain threshold {res['abstain_threshold']:.2f}.")
        else:
            thr = res["abstain_threshold"]
            why = f" ≥ abstain threshold {thr:.2f}" if thr is not None else " (abstention off)"
            lines.append(f"### Decision: **{best}** ({label})\np = {res['confidence']:.2f}{why}.")
        if res["threshold_source"]:
            lines.append(f"Threshold: {res['threshold_source']}.")
    out = sorted((c for c, d in details.items() if d["ruled_out_frames"]),
                 key=lambda c: -details[c]["ruled_out_frames"])
    keep = [c for c, d in details.items() if not d["ruled_out_frames"]]
    n = next(iter(details.values()))["n_frames"] if details else 0
    lines.append(f"**Ruled out by the published formulas:** {', '.join(f'`{c}`' for c in out) or 'none'}  \n"
                 f"**Not excluded** (passing proves nothing): {', '.join(f'`{c}`' for c in keep) or 'none'}  \n"
                 f"({n} frame(s); a curve counts as ruled out if any frame rules it out.)")
    if truth:
        lines.append(f"*Shipped example `{truth['name']}`: rendered with **`{truth['curve']}`** by "
                     f"`camlog.synth.render` from a CC0 Poly Haven panorama ([source]({truth['source']})).*")
    return "\n\n".join(lines)


def make_analyse(ckpts: list[Path] | None, threshold: float | None, source: str | None):
    """The upload handler: files -> (decision, probability plot, evidence table, waveform, previews, frames)."""

    def analyse(files: list[str] | str | None):
        paths = [files] if isinstance(files, str) else list(files or [])
        if not paths:
            raise gr.Error("Upload 1-3 frames or one clip first.")
        try:
            frames = cli.read_inputs(paths)
        except cli.CLIError as ex:
            raise gr.Error(str(ex)) from ex
        if len(frames) > MAX_IMAGES:
            raise gr.Error(f"Upload at most {MAX_IMAGES} frames (or one clip); got {len(frames)} frames.")
        with tempfile.TemporaryDirectory(prefix="camlog-demo-") as tmp:
            frames = views.materialise(frames, tmp)
            try:
                res = cli.analyse(frames, ckpts, 3, threshold, source, check=True) if ckpts else None
            except cli.CLIError as ex:
                raise gr.Error(str(ex)) from ex
            details = views.formula_details(frames)
        ruled = {c: d["ruled_out_frames"] for c, d in details.items()}
        n = len(frames)
        prob_fig = views.probability_figure(res, ruled, n) if res else None
        if res:
            cands = [r["curve"] for r in res["top"]]
        else:                                       # formula-only: the first three curves not excluded
            cands = [c for c, k in ruled.items() if not k][:3]
        mid = frames[n // 2].rgb
        gallery = [(views.display_recorded(mid), "as recorded (no decoding)")]
        for c in cands:
            img, neg = views.decode_preview(mid, c)
            p = f"p {res['probs'][c]:.2f} · " if res else ""
            k = ruled.get(c)
            verdict = "no formula check" if k is None else "not excluded" if k == 0 else f"ruled out {k}/{n}"
            gallery.append((img, f"{c} · {p}{verdict} · {neg:.1f} % px < 0"))
        wave = views.waveform_figure([f.rgb for f in frames], cands[0] if cands else None)
        rows = views.evidence_rows(res, details)
        frame_gallery = [(views.display_recorded(f.rgb), Path(f.name).name) for f in frames]
        return (_decision_md(res, details, _example_truth(paths)), prob_fig, rows, wave, gallery, frame_gallery)

    return analyse


def build_app(ckpts: list[Path] | None, threshold: float | None, source: str | None) -> gr.Blocks:
    """The demo page. ``ckpts`` None = formula check only (no specialist weights available)."""
    analyse = make_analyse(ckpts, threshold, source)
    exs = examples()
    with gr.Blocks(title="camlog demo") as app:
        gr.Markdown(f"# {TITLE}\n{INTRO}")
        if not ckpts:
            gr.Markdown("> **No specialist checkpoint found**: running the formula check only. "
                        "Start with `camlog demo --ckpt camera_both.pt` (or set `CAMLOG_CKPT`).")
        with gr.Row():
            with gr.Column(scale=2):
                files = gr.File(label="frames or clip", file_count="multiple",
                                file_types=["image", "video", ".webp", ".tif", ".tiff", ".mxf"], elem_id="files")
                run = gr.Button("Analyse", variant="primary", elem_id="analyse")
                gr.Markdown("**Examples** (camlog renders of CC0 Poly Haven panoramas, not benchmark data):")
                with gr.Row():
                    ex_btns = [gr.Button(e["name"], size="sm", elem_id=f"ex-{e['name']}") for e in exs]
            with gr.Column(scale=3):
                shown = gr.Gallery(label="input frames", columns=3, height=220, elem_id="frames")
        decision = gr.Markdown(elem_id="decision")
        with gr.Row():
            probs = gr.Plot(show_label=False, elem_id="probs", scale=4)
            table = gr.Dataframe(headers=views.EVIDENCE_HEADERS, interactive=False, elem_id="evidence", scale=5,
                                 label="formula evidence per curve (black gap: shadows below the curve's black "
                                       "level, 10-bit; neg % / locus %: blocks decoding to negative light / "
                                       "outside the spectral locus; each must be ~0)")
        wave = gr.Plot(show_label=False, elem_id="waveform")
        preview = gr.Gallery(label="decode with candidate curve (middle frame, same display transform for all)",
                             columns=4, height=300, elem_id="preview")
        outputs = [decision, probs, table, wave, preview, shown]
        run.click(analyse, files, outputs)
        for btn, e in zip(ex_btns, exs, strict=True):
            btn.click(lambda p=e["paths"]: p, None, files).then(analyse, files, outputs)
        gr.Markdown("Example licence: renders of CC0 1.0 panoramas from polyhaven.com "
                    "(camlog/demo/examples/LICENSE.md). Uploaded files stay on this machine.")
    return app


def launch(ckpts: list[Path] | None, threshold: float | None, source: str | None, host: str = "127.0.0.1",
           port: int = 7860, block: bool = True) -> gr.Blocks:
    """Build and serve the app (no share link). ``block=False`` returns once the server is up (for recording)."""
    app = build_app(ckpts, threshold, source)
    app.launch(server_name=host, server_port=port, share=False, allowed_paths=[str(EXAMPLES_DIR)],
               prevent_thread_lock=not block, quiet=not block, footer_links=[], theme=gr.themes.Soft())
    return app
