"""`camlog`: identify a camera's Log curve from a few frames, without any LLM.

    camlog predict FRAME [FRAME ...] [--ckpt PATH ...] [--top K] [--json] [--abstain-threshold T]
    camlog predict FRAME [FRAME ...] --formula-only [--json]   (no checkpoint: the formula check alone)
    camlog curves [--json]
    camlog demo [--ckpt PATH ...] [--host H] [--port N]   (local web app; needs the `demo` extra)
    camlog fetch-weights [--all] [--dest DIR]   (download the published checkpoints, verified by sha256)
    camlog agent | analyse | train ...      (the module CLIs camlog.agent_cli / camlog.analysis / camlog.train)

`predict` combines two independent sources of evidence:

* the specialist classifier (``camlog.model``) trained only on synthetic renders of the vendors' formulas;
  several checkpoints form a seed ensemble (mean of the per-checkpoint clip probabilities, as in
  ``camlog.selective``), and a clip's probability is the softmax of the mean per-frame log-probability (as in
  ``camlog.train``);
* the formula check (``camlog.measure.candidate_check``): decoding each frame with each curve's published formula
  and ruling out curves that would put shadows below their black level or decode to negative / imaginary light.

Frames may be PNG / JPEG / WebP / TIFF (8- or 16-bit) or a video file, from which the frames at 25 / 50 / 75 % of
the duration are taken (the benchmark's p25 / p50 / p75 positions).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402  (the env var must be set before OpenCV is imported)

from camlog import __version__  # noqa: E402

# The specialist weights are assets of the GitHub release v0.1.0 (Apache-2.0); `camlog fetch-weights` downloads them.
WEIGHTS_URL = "https://github.com/Poker0423/camlog/releases/download/v0.1.0/"
# sha256 of each asset, the same keys as tests/expected/specialist_dev.json; a download must match exactly.
WEIGHTS_SHA256: dict[str, str] = {
    "camera_both.pt": "69098e5e67e174f13d218bf8c1d32bef1638e2ce08438f432f39e518b88cfe37",       # seed 0
    "camera_both_s1.pt": "089c9ba38ee0eccf92b2f8ad7547c0f236018e37fd40ea1c48376aaa71706097",
    "camera_both_s2.pt": "8fcd85bd1fd4c24bc6535109d25512c041cc715daf840ef1f3511af2b07fb85c",
}
DEFAULT_CKPT_NAME = "camera_both"
CKPT_ENV = "CAMLOG_CKPT"
# The `auto` abstain threshold and the sha256 set of the ensemble it was calibrated on (shipped in the wheel).
WEIGHTS_META = Path(__file__).resolve().parent / "weights.json"
VIDEO_POSITIONS = (0.25, 0.50, 0.75)
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mxf", ".webm", ".mts", ".m2ts"}
UNDETERMINED = "undetermined"
NOT_LOG = "not_log"
MODEL_H, MODEL_W = 216, 384                      # camlog.model.H, W (not imported: it would pull in torch)
MIN_SIDE = 32                                    # smaller frames break the formula check's block statistics


class CLIError(Exception):
    """A user-facing error: printed as ``camlog: error: ...`` with exit status 2, no traceback."""


# --------------------------------------------------------------------------- frames


@dataclass
class Frame:
    """One input frame: where it came from, and its pixels as RGB uint8 or uint16 (H, W, 3)."""

    name: str
    rgb: np.ndarray
    path: str | None = None          # a file that `measure.candidate_check` can read directly, if any


def _to_rgb(img: np.ndarray, source: str) -> np.ndarray:
    """OpenCV BGR(A)/grey image -> RGB uint8/uint16. Float images (TIFF/EXR) are clipped to 0..1 -> 16-bit."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] < 3:
        raise CLIError(f"{source}: unsupported image layout {img.shape}")
    img = img[..., :3]
    if img.dtype.kind == "f":
        img = np.rint(np.clip(np.nan_to_num(img), 0.0, 1.0) * 65535.0).astype(np.uint16)
    elif img.dtype not in (np.uint8, np.uint16):
        raise CLIError(f"{source}: unsupported pixel type {img.dtype} (expected 8-bit, 16-bit or float)")
    return np.ascontiguousarray(img[..., ::-1])


def read_video(path: Path, positions: Sequence[float] = VIDEO_POSITIONS) -> list[Frame]:
    """Frames at the given fractions of a video's length (OpenCV decodes to 8-bit)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CLIError(f"{path}: OpenCV cannot open this video")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out: list[Frame] = []
        if n > 0:
            for pos in positions:
                idx = min(n - 1, int(pos * n))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok:
                    out.append(Frame(f"{path}@{round(pos * 100)}%", _to_rgb(bgr, str(path))))
        if len(out) < len(positions):          # unknown length or seeking unsupported: decode everything once
            frames = []
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(bgr)
            if not frames:
                raise CLIError(f"{path}: no decodable frames")
            out = [Frame(f"{path}@{round(p * 100)}%", _to_rgb(frames[min(len(frames) - 1, int(p * len(frames)))],
                                                              str(path))) for p in positions]
        return out
    finally:
        cap.release()


def read_inputs(paths: Sequence[str]) -> list[Frame]:
    """Image files -> one Frame each; video files -> the frames at VIDEO_POSITIONS."""
    frames: list[Frame] = []
    for s in paths:
        p = Path(s)
        if p.is_dir():
            raise CLIError(f"{s}: is a directory; pass image files (or one video file)")
        if not p.is_file():
            raise CLIError(f"{s}: no such file")
        if p.suffix.lower() in VIDEO_EXTS:
            frames.extend(read_video(p))
            continue
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise CLIError(f"{s}: not a readable image (PNG, JPEG, WebP, TIFF) or known video type "
                           f"({', '.join(sorted(VIDEO_EXTS))})")
        rgb = _to_rgb(img, s)
        if min(rgb.shape[:2]) < MIN_SIDE:
            raise CLIError(f"{s}: {rgb.shape[1]}x{rgb.shape[0]} px is too small (at least {MIN_SIDE} px per side)")
        # candidate_check reads 8/16-bit files itself; anything converted here goes through a temporary PNG
        direct = img.dtype in (np.uint8, np.uint16) and img.ndim in (2, 3)
        frames.append(Frame(s, rgb, str(p) if direct else None))
    return frames


def model_input(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8/uint16 -> the specialist's input: [3, H, W] uint8, area-averaged to 384x216.

    16-bit values are reduced to 8 bits by dropping the low byte, which is how the benchmark frames and the
    training renders (``camlog.synth.render.quantise``) were quantised. For 8-bit files this is the same
    array as ``camlog.model.load_frame``.
    """
    if rgb.dtype == np.uint16:
        rgb = (rgb >> 8).astype(np.uint8)
    small = cv2.resize(rgb, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small.transpose(2, 0, 1))


# --------------------------------------------------------------------------- checkpoints and threshold


def cache_dir() -> Path:
    """Where `camlog` keeps downloaded weights: $XDG_CACHE_HOME/camlog, default ~/.cache/camlog."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "camlog"


def cached_checkpoints() -> list[Path]:
    """The checkpoints `predict` uses when none is named: the 3-seed ensemble if `fetch-weights --all` put all
    three in the cache (the ensemble the `auto` threshold belongs to), else seed 0 alone if present, else []."""
    every = [cache_dir() / n for n in WEIGHTS_SHA256]
    if all(p.is_file() for p in every):
        return every
    seed0 = cache_dir() / f"{DEFAULT_CKPT_NAME}.pt"
    return [seed0] if seed0.is_file() else []


def resolve_checkpoints(cli: Sequence[str] | None) -> list[Path]:
    """--ckpt, else $CAMLOG_CKPT (os.pathsep-separated for an ensemble), else the cache (`cached_checkpoints`)."""
    if cli:
        paths, origin = [Path(c) for c in cli], "--ckpt"
    elif os.environ.get(CKPT_ENV):
        paths, origin = [Path(c) for c in os.environ[CKPT_ENV].split(os.pathsep) if c], f"${CKPT_ENV}"
    else:
        cached = cached_checkpoints()
        if cached:
            return cached
        default = cache_dir() / f"{DEFAULT_CKPT_NAME}.pt"
        raise CLIError(f"no specialist checkpoint found. Run `camlog fetch-weights` to download the published "
                       f"weights to {cache_dir()}, or pass --ckpt PATH, or set {CKPT_ENV}=PATH (looked for {default}).")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise CLIError(f"checkpoint not found ({origin}): {', '.join(missing)}")
    return paths


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MiB chunks (a checkpoint is about 47 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def default_abstain_threshold(ckpts: Sequence[Path], meta: Path | None = None) -> tuple[float | None, str]:
    """What `--abstain-threshold auto` means for these checkpoints: (threshold or None, why).

    The shipped threshold (``meta``, default WEIGHTS_META) was calibrated on real_dev for one specific ensemble,
    the three published seeds. It applies only when the loaded checkpoints are exactly that set (compared by
    sha256): any other set, including a single published seed, is more or less confident than the ensemble mean
    and would abstain at a different rate than calibrated, so `auto` then never abstains and says why.
    """
    meta = WEIGHTS_META if meta is None else meta
    try:
        ab = json.loads(meta.read_text())["abstain"]
        t, want, runs = float(ab["threshold"]), sorted(ab["checkpoints_sha256"]), list(ab["runs"])
        target = float(ab["target_dev_coverage"])
    except FileNotFoundError:
        return None, f"auto: never abstains ({meta.name} is missing)"
    except (KeyError, TypeError, ValueError) as ex:
        raise CLIError(f"{meta}: malformed abstain entry ({ex!r})") from ex
    if sorted(sha256_file(p) for p in ckpts) != want:
        return None, (f"auto: never abstains, because the calibrated threshold belongs to the {len(want)}-seed "
                      f"ensemble ({', '.join(runs)}) and the loaded {len(ckpts)} checkpoint(s) are not exactly "
                      "that set (`camlog fetch-weights --all` downloads it)")
    return t, (f"camlog/{meta.name}: max softmax of the {len(want)}-checkpoint ensemble ({', '.join(runs)}), "
               f"{target:.0%} dev coverage")


def resolve_threshold(arg: float | str | None, ckpts: Sequence[Path]) -> tuple[float | None, str | None]:
    """--abstain-threshold value -> (threshold or None, source text or None): 'auto' depends on the checkpoints."""
    if arg == "auto":
        return default_abstain_threshold(ckpts)
    if arg is None:
        return None, None
    return float(arg), "--abstain-threshold"


# --------------------------------------------------------------------------- fetch-weights


def _download(url: str, target: Path, expected: str) -> None:
    """Stream ``url`` to a temporary file next to ``target``, check its sha256, then rename it into place.

    Nothing is left behind on failure: an interrupted or corrupted download never appears under the final name.
    """
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        h = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as r:
                while chunk := r.read(1 << 20):
                    h.update(chunk)
                    out.write(chunk)
        except (OSError, http.client.HTTPException) as ex:  # URLError, timeouts; IncompleteRead (cut transfer)
            reason = (f"HTTP {ex.code} {ex.reason}" if isinstance(ex, urllib.error.HTTPError)
                      else str(ex.reason) if isinstance(ex, urllib.error.URLError) else f"{type(ex).__name__}: {ex}")
            raise CLIError(f"could not download {url} ({reason}). If you are offline, download the file by hand "
                           f"later, check that its sha256 is {expected}, and save it as {target}.") from None
        got = h.hexdigest()
        if got != expected:
            raise CLIError(f"{url}: sha256 mismatch (got {got}, expected {expected}); the download was deleted. "
                           "Try again; if it persists, the release asset differs from what this camlog "
                           "version pins.")
        tmp.chmod(0o644)                 # mkstemp creates 0600; the cache may be shared (e.g. a Docker mount)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def fetch_weights(all_seeds: bool = False, dest: Path | None = None,
                  log: Callable[[str], None] = print) -> list[Path]:
    """Download the published specialist checkpoint(s) into ``dest`` (default `cache_dir()`), verified by sha256.

    Seed 0 alone by default; ``all_seeds`` adds seeds 1 and 2 (the ensemble the `auto` abstain threshold was
    calibrated on). Files already present with the right hash are kept; anything else is downloaded again.
    """
    dest = cache_dir() if dest is None else dest
    dest.mkdir(parents=True, exist_ok=True)
    names = list(WEIGHTS_SHA256) if all_seeds else [f"{DEFAULT_CKPT_NAME}.pt"]
    out = []
    for name in names:
        target, expected = dest / name, WEIGHTS_SHA256[name]
        if target.is_file():
            if sha256_file(target) == expected:
                log(f"{target}: already present (sha256 ok)")
                out.append(target)
                continue
            log(f"{target}: sha256 differs from the published file; downloading it again")
        log(f"downloading {WEIGHTS_URL}{name} ...")
        _download(WEIGHTS_URL + name, target, expected)
        log(f"{target}: sha256 ok")
        out.append(target)
    return out


def parse_threshold(text: str) -> float | str | None:
    """argparse type for --abstain-threshold: a probability, 'none' (never abstain) or 'auto'."""
    low = text.strip().lower()
    if low in ("none", "off"):
        return None
    if low == "auto":
        return "auto"
    try:
        t = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a probability, 'auto' or 'none', got {text!r}") from None
    if not 0.0 <= t <= 1.0:
        raise argparse.ArgumentTypeError(f"threshold must be in [0, 1], got {t}")
    return t


# --------------------------------------------------------------------------- inference


def _import_torch():
    try:
        import torch
    except ImportError:
        raise CLIError("the specialist needs PyTorch: pip install -e '.[model]'") from None
    return torch


def specialist(frames: Sequence[np.ndarray], ckpts: Sequence[Path]) -> dict:
    """Seed-ensemble probabilities for a clip.

    Returns ``classes``, ``clip`` (C,) = mean over checkpoints of softmax(mean over frames of log p), and
    ``per_frame`` (N, C) = mean over checkpoints of each frame's probabilities.
    """
    torch = _import_torch()
    from camlog.model import load_checkpoint

    q = torch.from_numpy(np.stack(frames)).float()
    classes: list[str] | None = None
    clip, per = [], []
    for path in ckpts:
        try:
            net, cls = load_checkpoint(path, "cpu")
        except Exception as ex:
            raise CLIError(f"{path}: not a camlog specialist checkpoint ({type(ex).__name__}: {ex})") from ex
        if classes is None:
            classes = list(cls)
        elif list(cls) != classes:
            raise CLIError(f"{path}: its classes differ from {ckpts[0]}; an ensemble needs identical class lists")
        with torch.no_grad():
            logp = torch.log_softmax(net(q).float(), 1)
        clip.append(torch.softmax(logp.mean(0), 0).numpy())
        per.append(logp.exp().numpy())
    return {"classes": classes, "clip": np.mean(clip, 0), "per_frame": np.mean(per, 0)}


def formula_check(frames: Sequence[Frame]) -> dict:
    """`measure.candidate_check` on every frame; a curve is reported with the number of frames that rule it out."""
    from camlog import measure

    per: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="camlog-") as tmp:
        for i, f in enumerate(frames):
            path = f.path
            if path is None:          # video frame or float image: hand it over as a lossless 16/8-bit PNG
                path = str(Path(tmp) / f"frame{i}.png")
                cv2.imwrite(path, np.ascontiguousarray(f.rgb[..., ::-1]))
            per.append(measure.candidate_check(path))
    counts: dict[str, int] = {}
    for r in per:
        for cid in r["ruled_out"]:
            counts[cid] = counts.get(cid, 0) + 1
    return {"n_frames": len(frames),
            "ruled_out": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "per_frame_ruled_out": [list(r["ruled_out"]) for r in per],
            "flat_true_black_found": [bool(r["flat_true_black_found"]) for r in per],
            "explanation": per[0]["explanation"] if per else ""}


def _curve_info(cid: str) -> tuple[str, str]:
    """(vendor, label) of an option id, from the benchmark taxonomy."""
    from cameralogbench import taxonomy

    c = taxonomy.CURVES.get(cid)
    if c is None:
        return "", cid
    return taxonomy.BRANDS.get(c.brand or "", "-"), c.name


def predict(paths: Sequence[str], ckpts: Sequence[Path], top: int, threshold: float | None,
            threshold_source: str | None, check: bool = True) -> dict:
    """The full `camlog predict` result as a JSON-serialisable dict (the --json output)."""
    return analyse(read_inputs(paths), ckpts, top, threshold, threshold_source, check)


def analyse(frames: Sequence[Frame], ckpts: Sequence[Path], top: int, threshold: float | None,
            threshold_source: str | None, check: bool = True) -> dict:
    """`predict` on frames already in memory (also used by `camlog demo`); same dict as the --json output."""
    if not frames:
        raise CLIError("no frames")
    sp = specialist([model_input(f.rgb) for f in frames], ckpts)
    classes, clip, per = sp["classes"], sp["clip"], sp["per_frame"]
    fc = formula_check(frames) if check else None
    order = np.argsort(-clip)
    best, conf = classes[order[0]], float(clip[order[0]])
    abstained = threshold is not None and conf < threshold
    rows = []
    for i in order[:max(1, top)]:
        cid = classes[i]
        vendor, label = _curve_info(cid)
        ruled = None
        if fc is not None and cid != NOT_LOG:
            ruled = fc["ruled_out"].get(cid, 0)
        rows.append({"curve": cid, "vendor": vendor, "label": label, "p": round(float(clip[i]), 4),
                     "per_frame": [round(float(x), 4) for x in per[:, i]], "ruled_out_frames": ruled})
    return {"prediction": UNDETERMINED if abstained else best, "top_class": best, "confidence": round(conf, 4),
            "abstained": bool(abstained), "abstain_threshold": threshold, "threshold_source": threshold_source,
            "frames": [f.name for f in frames], "checkpoints": [str(c) for c in ckpts],
            "top": rows, "probs": {c: round(float(p), 4) for c, p in zip(classes, clip, strict=True)},
            "formula_check": fc}


def analyse_formula_only(frames: Sequence[Frame]) -> dict:
    """`predict --formula-only`: the formula check alone, for when no specialist checkpoint is available.

    The formula check can only rule curves out; it cannot rank the survivors, so the prediction is always
    ``undetermined`` and the useful output is the list of curves the frames are still consistent with.
    """
    from camlog.measure import CURVE_IDS

    if not frames:
        raise CLIError("no frames")
    fc = formula_check(frames)
    return {"mode": "formula_only", "prediction": UNDETERMINED, "frames": [f.name for f in frames],
            "checkpoints": [], "not_excluded": [c for c in CURVE_IDS if c not in fc["ruled_out"]],
            "formula_check": fc}


def render_formula_only(res: dict) -> str:
    """Human-readable output of `camlog predict --formula-only`."""
    fc, n = res["formula_check"], len(res["frames"])
    lines = [f"{n} frame(s), formula check only (no specialist checkpoint)",
             f"Prediction: {UNDETERMINED}  (the formula check rules curves out but cannot rank the rest)", ""]
    if fc["ruled_out"]:
        lines.append("Ruled out by the published formulas (frames): "
                     + ", ".join(f"{c} ({m}/{n})" for c, m in fc["ruled_out"].items()))
    else:
        lines.append("No curve is ruled out by the published formulas.")
    lines.append("Not excluded (passing proves nothing): " + (", ".join(res["not_excluded"]) or "none"))
    lines.append("For a ranking, pass a specialist checkpoint with --ckpt (see docs/cli.md).")
    return "\n".join(lines)


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    """Left-aligned plain-text columns (no dependency on a table library)."""
    widths = [max(len(h), *(len(r[j]) for r in rows)) for j, h in enumerate(head)]
    return ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in [head, *rows]]


def render_predict(res: dict) -> str:
    """Human-readable table for `camlog predict`."""
    n, k = len(res["frames"]), len(res["checkpoints"])
    lines = [f"{n} frame(s), specialist ensemble of {k} checkpoint(s)"]
    best = res["top_class"]
    label = _curve_info(best)[1]
    if res["abstained"]:
        lines.append(f"Prediction: {UNDETERMINED}  (best guess {best}, p = {res['confidence']:.3f} "
                     f"< abstain threshold {res['abstain_threshold']:.3f})")
    else:
        lines.append(f"Prediction: {best}  ({label}), p = {res['confidence']:.3f}")
    if res["threshold_source"]:
        lines.append(f"Abstain threshold from {res['threshold_source']}" if res["abstain_threshold"] is not None
                     else f"Abstention off: {res['threshold_source']}")
    fc = res["formula_check"]
    head = ["rank", "curve", "vendor", "p(clip)", "per frame"] + (["formula check"] if fc else [])
    table = []
    for r, row in enumerate(res["top"], 1):
        cells = [str(r), row["curve"], row["vendor"] or "-", f"{row['p']:.3f}",
                 " ".join(f"{x:.2f}" for x in row["per_frame"])]
        if fc:
            rf = row["ruled_out_frames"]
            cells.append("n/a" if rf is None else "pass" if rf == 0 else f"ruled out ({rf}/{fc['n_frames']})")
        table.append(cells)
    lines.append("")
    lines.extend(_table(head, table))
    if fc:
        lines.append("")
        if fc["ruled_out"]:
            ro = ", ".join(f"{c} ({m}/{fc['n_frames']})" for c, m in fc["ruled_out"].items())
            lines.append(f"Ruled out by the published formulas (frames): {ro}")
        else:
            lines.append("No curve is ruled out by the published formulas (passing proves nothing).")
    lines.append("Note: the specialist is trained on synthetic renders only and is often wrong on real footage "
                 "(see docs/findings_test.md); treat its ranking as a hint.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- curves


def curve_rows() -> list[dict]:
    """Every curve with a formula: vendor and the 10-bit code values of black, 18 % grey and 90 % white."""
    from cameralogbench import curves

    from camlog.measure import CURVE_IDS

    rows = []
    for cid in CURVE_IDS:
        vendor, label = _curve_info(cid)
        e = curves.expected_code_values(cid)
        rows.append({"curve": cid, "vendor": vendor, "name": label, **e["cv10"], "ei": e.get("ei"),
                     "formula_status": e.get("confidence")})
    return rows


def render_curves(rows: list[dict]) -> str:
    """Human-readable table for `camlog curves`."""
    head = ["curve", "vendor", "name", "black", "grey18", "white90", "formula"]
    table = [[r["curve"], r["vendor"], r["name"] + (f" (EI {r['ei']})" if r["ei"] else ""), str(r["black"]),
              str(r["grey18"]), str(r["white90"]), str(r["formula_status"])] for r in rows]
    out = _table(head, table)
    out.append("")
    out.append("10-bit code values (0-1023) of zero light, 18 % grey and 90 % white at nominal exposure, from the "
               "vendors' published formulas (cameralogbench.curves).")
    return "\n".join(out)


# --------------------------------------------------------------------------- entry point


def _alias(module: str) -> Callable[[list[str]], int]:
    """Run `python -m camlog.<module>` in-process (imported lazily: the agent CLI needs the benchmark runner)."""
    def run(argv: list[str]) -> int:
        import importlib

        try:
            mod = importlib.import_module(f"camlog.{module}")
        except ImportError as ex:          # e.g. `camlog train` without the `model` extra (PyTorch)
            raise CLIError(f"camlog.{module} needs a missing package ({ex.name or ex}): "
                           "pip install -e '.[model]' (see the README for cameralogbench)") from None
        rc = mod.main(argv)
        return int(rc or 0)
    return run


ALIASES: dict[str, tuple[str, Callable[[list[str]], int]]] = {
    "agent": ("run the tool-calling LLM agents (camlog.agent_cli)", _alias("agent_cli")),
    "analyse": ("bootstrap analysis of recorded runs (camlog.analysis)", _alias("analysis")),
    "train": ("train / evaluate the specialist on synthetic renders (camlog.train)", _alias("train")),
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="camlog", description=__doc__.split("\n\n")[0],
                                 epilog="Run `camlog <command> --help` for a command's options.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="command", required=True)

    p = sub.add_parser("predict", help="likely Log curve of a few frames or a video (no LLM)",
                       description="Specialist probabilities + formula-based evidence for one clip. All frames "
                                   "are treated as one clip from the same camera.")
    p.add_argument("frames", nargs="+", metavar="FRAME", help="image files (PNG/JPEG/WebP/TIFF) or a video file")
    p.add_argument("--ckpt", action="extend", nargs="+", metavar="PATH",
                   help=f"specialist checkpoint(s); several = seed ensemble. Default: ${CKPT_ENV}, else the "
                        "checkpoints `camlog fetch-weights` put in ~/.cache/camlog (all 3 seeds if present)")
    p.add_argument("--top", type=int, default=5, metavar="K", help="rows to show (default 5)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--abstain-threshold", type=parse_threshold, default="auto", metavar="T",
                   help="answer 'undetermined' when the top probability is below T. 'auto' (default) = the "
                        "threshold calibrated on real_dev for the 3 published seeds (camlog/weights.json), applied "
                        "only when exactly those checkpoints are loaded, else never; 'none' = never abstain")
    p.add_argument("--no-check", action="store_true", help="skip the formula check (candidate_check)")
    p.add_argument("--formula-only", action="store_true",
                   help="run the formula check alone, without the specialist (no checkpoint or PyTorch needed); "
                        "it lists the curves the frames rule out and always answers 'undetermined'")

    c = sub.add_parser("curves", help="supported curves with their black / grey / white code values")
    c.add_argument("--json", action="store_true", help="machine-readable output")

    d = sub.add_parser("demo", help="local web app: upload frames, see the evidence (needs camlog[demo])",
                       description="Serve the camlog demo (gradio) on this machine. Upload 1-3 frames or a clip "
                                   "and see the specialist probabilities, the abstain decision, the formula "
                                   "evidence, a waveform and the frame decoded with the top-3 curves. No public "
                                   "share link is ever created. Without a checkpoint, only the formula check runs.")
    d.add_argument("--ckpt", action="extend", nargs="+", metavar="PATH",
                   help=f"specialist checkpoint(s), as for predict. Default: ${CKPT_ENV}, else the cache "
                        "(see predict), else formula check only")
    d.add_argument("--abstain-threshold", type=parse_threshold, default="auto", metavar="T",
                   help="as for predict (default auto)")
    d.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (default 127.0.0.1; use 0.0.0.0 inside a container)")
    d.add_argument("--port", type=int, default=7860, help="port (default 7860)")

    f = sub.add_parser("fetch-weights", help="download the published specialist checkpoints (sha256-verified)",
                       description=f"Download the specialist weights (Apache-2.0) from the v0.1.0 GitHub release "
                                   f"({WEIGHTS_URL}) and verify each file's sha256. Files already present with the "
                                   "right hash are not downloaded again.")
    f.add_argument("--all", action="store_true",
                   help="all three seeds (the ensemble the 'auto' abstain threshold belongs to); default: seed 0")
    f.add_argument("--dest", type=Path, default=None, metavar="DIR",
                   help="target directory (default: $XDG_CACHE_HOME/camlog, else ~/.cache/camlog, where predict "
                        "and demo look)")

    for name, (help_text, _) in ALIASES.items():
        sub.add_parser(name, help=help_text, add_help=False)
    return ap


def run_demo(a: argparse.Namespace) -> int:
    """`camlog demo`: serve the gradio app until interrupted (formula check only if no checkpoint is found)."""
    try:
        from camlog.demo.app import launch
    except ImportError as ex:
        raise CLIError(f"the demo needs gradio and matplotlib: pip install -e '.[demo]' ({ex})") from None
    try:
        ckpts: list[Path] | None = resolve_checkpoints(a.ckpt)
    except CLIError as ex:
        if a.ckpt or os.environ.get(CKPT_ENV):         # an explicit checkpoint that is missing is an error
            raise
        print(f"camlog demo: {ex}\ncamlog demo: running the formula check only.", file=sys.stderr)
        ckpts = None
    threshold, source = resolve_threshold(a.abstain_threshold, ckpts) if ckpts else (None, None)
    launch(ckpts, threshold, source, host=a.host, port=a.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point (`camlog`). Returns the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] in ALIASES:        # pass everything through untouched, including --help
            return ALIASES[argv[0]][1](argv[1:])
        a = build_parser().parse_args(argv)
        if a.command == "curves":
            rows = curve_rows()
            print(json.dumps(rows, indent=1) if a.json else render_curves(rows))
            return 0
        if a.command == "fetch-weights":
            paths = fetch_weights(a.all, a.dest)
            if a.dest is not None and a.dest.resolve() != cache_dir().resolve():
                print(f"Use them with: camlog predict FRAME ... --ckpt {' '.join(map(str, paths))}")
            else:
                print("camlog predict / demo now find them without --ckpt.")
            return 0
        if a.command == "demo":
            return run_demo(a)
        if a.top < 1:
            raise CLIError("--top must be at least 1")
        if a.formula_only:
            if a.ckpt or a.no_check:
                raise CLIError("--formula-only runs no specialist and only the formula check; "
                               "it cannot be combined with --ckpt or --no-check")
            res = analyse_formula_only(read_inputs(a.frames))
            print(json.dumps(res, indent=1, allow_nan=False) if a.json else render_formula_only(res))
            return 0
        try:
            ckpts = resolve_checkpoints(a.ckpt)
        except CLIError as ex:
            raise CLIError(f"{str(ex).rstrip('.')}. To run the formula check alone, use --formula-only.") from None
        threshold, source = resolve_threshold(a.abstain_threshold, ckpts)
        res = predict(a.frames, ckpts, a.top, threshold, source, check=not a.no_check)
        print(json.dumps(res, indent=1, allow_nan=False) if a.json else render_predict(res))
        return 0
    except CLIError as ex:
        print(f"camlog: error: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
