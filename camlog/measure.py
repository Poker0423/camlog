"""Measurement primitives over one frame. Everything is reported as 10-bit code values (0-1023).

These are the functions behind the agent's tools (see ``mcp_server``). They are option-agnostic: they
never see the question, the option list or any label, only pixels and the published vendor formulas
(``cameralogbench.curves``).
"""
from __future__ import annotations

import functools
import math
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from cameralogbench import curves, evidence, taxonomy

CURVE_IDS = [o for o in taxonomy.OPTION_SET_CURVE_EXT2 if o not in (taxonomy.NOT_LOG, taxonomy.UNDETERMINED)]
VIEW_LONG_SIDE = 1568  # the API downsizes anything larger, so send this size ourselves


def _round(o, n=1):
    if isinstance(o, dict):
        return {k: _round(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, n) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else round(float(o), n)
    if isinstance(o, np.integer):
        return int(o)
    return o


@functools.lru_cache(maxsize=8)
def _cv10(path: str) -> np.ndarray:
    """RGB float32 image in 10-bit code values."""
    bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    scale = 1023.0 / (65535.0 if bgr.dtype == np.uint16 else 255.0)
    return bgr[..., 2::-1].astype(np.float32) * scale


@functools.lru_cache(maxsize=8)
def _evidence(path: str) -> dict:
    evidence.set_candidates(CURVE_IDS)
    return evidence.compute_evidence(path, "frame")


def _box(img: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    H, W = img.shape[:2]
    x0 = int(min(max(x, 0.0), 1.0) * W)
    y0 = int(min(max(y, 0.0), 1.0) * H)
    x1 = int(min(max(x + w, 0.0), 1.0) * W)
    y1 = int(min(max(y + h, 0.0), 1.0) * H)
    x1, y1 = max(x1, min(x0 + 2, W)), max(y1, min(y0 + 2, H))
    x0, y0 = min(x0, x1 - 2), min(y0, y1 - 2)
    return img[max(y0, 0):y1, max(x0, 0):x1]


def view_png(path: str) -> bytes:
    """The frame as PNG, long side at most VIEW_LONG_SIDE (area-averaged), pixel values untouched otherwise."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    s = VIEW_LONG_SIDE / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def frame_stats(path: str) -> dict:
    e = _evidence(path)
    img = _cv10(path)
    y = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    hist, _ = np.histogram(y, bins=16, range=(0, 1024))
    b, hl = e["black"], e["highlight"]
    return _round({
        "size": [e["width"], e["height"]],
        "scale": "10-bit code values (0-1023); the file is 8-bit, so values move in steps of about 4",
        "percentiles": {c: {k: v for k, v in s.items()} for c, s in e["channel_stats"].items()},
        "black_floor": {"block_estimate": b["estimate_cv"], "fine_floor": b["fine_floor_cv"],
                        "pixel_p0_1": b["pixel_p0_1_cv"], "noise_at_floor": b["noise_at_floor_cv"],
                        "flat_true_black_found": b["has_true_black"]},
        "highlights": {"max": hl["max_cv"], "robust_max": hl["robust_max_cv"], "plateau": hl["plateau_cv"],
                       "clipped_fraction": hl["clipped_fraction"]},
        "luma_histogram_percent": {f"{i * 64}-{i * 64 + 63}": 100.0 * n / y.size for i, n in enumerate(hist)},
        "neutral_patch_levels": e["neutral_candidates_cv"],
    })


def patches(path: str) -> dict:
    e = _evidence(path)
    W, H = e["width"], e["height"]

    def conv(p):
        x, y, w, h = p["bbox"]
        return {"region": [round(x / W, 3), round(y / H, 3), round(w / W, 3), round(h / H, 3)],
                "mean_rgb": _round(p["mean_rgb_cv"]), "std": _round(p["std_cv"]), "chroma": _round(p["chroma"])}
    return {"region_format": "[x, y, w, h] as fractions of the frame, origin top-left",
            "flat_patches": [conv(p) for p in e["flat_patches"]],
            "saturated_patches": [conv(p) for p in e["saturated_patches"]]}


def sample_region(path: str, x: float, y: float, w: float, h: float) -> dict:
    box = _box(_cv10(path), x, y, w, h)
    px = box.reshape(-1, 3)
    luma = px @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return _round({"pixels": int(px.shape[0]), "mean_rgb": px.mean(0).tolist(), "std_rgb": px.std(0).tolist(),
                   "min_rgb": px.min(0).tolist(), "max_rgb": px.max(0).tolist(),
                   "luma_p5_p50_p95": np.percentile(luma, [5, 50, 95]).tolist()})


def curve_table() -> dict:
    rows = {}
    for cid in CURVE_IDS:
        try:
            r = curves.expected_table_row(cid)
        except Exception as ex:  # a curve without a published formula
            rows[cid] = {"name": taxonomy.option_label(cid), "note": f"no formula: {ex}"}
            continue
        rows[cid] = {"name": taxonomy.option_label(cid), **_round({k: r.get(k) for k in
                     ("black", "grey18", "white90", "clip", "slope_per_stop", "ei")})}
    return {"scale": "10-bit code values; black = zero light, grey18 = 18 % reflectance at nominal exposure, "
                     "white90 = 90 % reflectance, clip = sensor clip, slope_per_stop = code values per stop at grey",
            "curves": rows}


_CHECK_KEYS = ("black_expected", "black_violation_cv", "decoded_negative_fraction", "imaginary_fraction",
               "exposure_offset_stops", "max_stops_above_grey", "plateau_minus_clip_cv")


def candidate_check(path: str) -> dict:
    e = _evidence(path)
    cc = e["curve_consistency"]
    return {
        "explanation": "For each candidate curve the frame is decoded with that curve's formula and paired gamut. "
                       "black_violation_cv: how far averaged shadows sit below the curve's black level (must be ~0). "
                       "decoded_negative_fraction / imaginary_fraction: share of blocks decoding to negative light / "
                       "to colours outside the spectral locus (must be ~0). exposure_offset_stops: log-average scene "
                       "luminance relative to 18 % grey under that curve (a weak cue: exposure is free). "
                       "A curve that fails a 'must be ~0' test is physically ruled out; passing proves nothing.",
        "flat_true_black_found": e["black"]["has_true_black"],
        "ruled_out": e["classical_prediction"]["ruled_out"],
        "candidates": {cid: _round({k: cc[cid].get(k) for k in _CHECK_KEYS}, 3) for cid in cc},
    }


def decode_region(path: str, x: float, y: float, w: float, h: float, curve: str) -> dict:
    if curve not in CURVE_IDS:
        return {"error": f"unknown curve id {curve!r}", "valid_ids": CURVE_IDS}
    mean = _box(_cv10(path), x, y, w, h).reshape(-1, 3).mean(0).astype(np.float64)
    lin = np.asarray(curves.decode(curve, mean / 1023.0), dtype=np.float64)
    out = {"curve": curve, "mean_rgb_code": mean.tolist(), "linear_rgb": lin.tolist()}
    gam = curves.curve_gamut(curve)
    if gam:
        Y = float(curves.gamut_to_xyz(gam)[1] @ lin)
        out["gamut"] = gam
        out["luminance"] = Y
        out["stops_vs_18pct_grey"] = math.log2(Y / 0.18) if Y > 0 else None
    return _round(out, 4)


@functools.lru_cache(maxsize=1)
def _specialist(ckpt: str):
    import torch

    from camlog.model import load_checkpoint
    torch.set_num_threads(2)
    return load_checkpoint(ckpt, "cpu")


def specialist(paths: tuple[str, ...], ckpt: str, top: int = 5) -> dict:
    """Class probabilities of the trained specialist for each frame and for the clip (mean log-probability)."""
    import torch

    from camlog.model import load_frame
    net, classes = _specialist(ckpt)
    with torch.no_grad():
        q = torch.from_numpy(np.stack([load_frame(p) for p in paths])).float()
        logp = torch.log_softmax(net(q), 1)
        clip = torch.softmax(logp.mean(0), 0).numpy()
        per = torch.exp(logp).numpy()

    def rank(p):
        return {classes[i]: round(float(p[i]), 3) for i in np.argsort(-p)[:top]}
    return {"clip": rank(clip), "per_frame": [rank(p) for p in per]}
