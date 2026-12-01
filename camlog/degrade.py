"""Controlled delivery degradations of an 8-bit RGB frame, for the specialist robustness study.

Each function takes an ``H x W x 3`` uint8 RGB frame (the benchmark's full-resolution frame, before the model's
own resize) and returns a uint8 RGB frame. Each function also has a neutral parameter (``None``, factor 1,
sigma 0, 0 EV, strength 0) that returns an unchanged copy, so level 0 of every sweep is exactly the clean
input. What each one models, and what it leaves out:

* ``jpeg``      re-saving as JPEG (OpenCV/libjpeg, 4:2:0 chroma) at a quality setting.
* ``h264``      one intra-coded H.264 frame (libx264 via the ``ffmpeg`` binary, yuv420p, BT.601 limited range,
                which is ffmpeg's default for RGB input), at a CRF. A stand-in for a streaming or messenger
                re-encode. It has no inter-frame prediction, which only lowers quality further at a given CRF.
* ``downscale`` delivery at a lower resolution (area averaging). The model resizes every input to 384x216
                anyway, so only factors that go below that size remove information the model would see.
* ``noise``     white Gaussian noise in code values, per channel. Real sensor noise is added before the curve,
                so after a Log encode it is stronger in the shadows; this is the simpler code-value version.
* ``exposure``  an exposure shift in scene light: decode with the clip's own transfer function (the gold curve,
                or the BT.709 OETF for display-referred clips), scale by 2**EV, re-encode. Highlights that were
                clipped stay clipped (a -1 EV shot would have resolved them; that cannot be undone).
* ``contrast``  a mild display-style S-curve on every channel (the "graded" confound): a blend of the identity
                and a tanh contrast curve around mid code value, so ``strength`` 1 raises mid-tone contrast
                1.66x and keeps black and white where they were.
"""
from __future__ import annotations

import shutil
import subprocess
from functools import cache

import cv2
import numpy as np

# Levels of every sweep, mild to strong; the clean frame (neutral parameter) is level 0 of each.
LEVELS: dict[str, tuple[float, ...]] = {
    "jpeg": (90, 70, 50, 30),             # JPEG quality
    "h264": (23, 30, 37, 44),             # x264 CRF (23 is libx264's default)
    "downscale": (2, 4, 8),               # 1/2, 1/4, 1/8 of the width (1920 -> 960, 480, 240 px)
    "noise": (1, 2, 4, 8),                # sd in 8-bit code values
    "exposure": (-1, -0.5, 0.5, 1),       # EV
    "contrast": (0.25, 0.5, 0.75, 1.0),   # blend weight of the S-curve
}
NEUTRAL: dict[str, float | None] = {"jpeg": None, "h264": None, "downscale": 1, "noise": 0, "exposure": 0,
                                    "contrast": 0}
_CONTRAST_K = 3.0          # tanh slope of the S-curve; mid-tone gain 0.5 * k / tanh(k / 2) = 1.66 at strength 1


def _check(img: np.ndarray) -> None:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 uint8 frame, got {img.dtype} {img.shape}")


def jpeg(img: np.ndarray, quality: int | None) -> np.ndarray:
    """Round trip through JPEG at ``quality`` (1-100) with 4:2:0 chroma subsampling; None = unchanged."""
    _check(img)
    if quality is None:
        return img.copy()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):          # OpenCV >= 4.5.5; libjpeg's default is 4:2:0 too
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], params)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


def has_ffmpeg() -> bool:
    """Whether an ``ffmpeg`` binary with libx264 is on PATH (needed by :func:`h264`)."""
    return _ffmpeg_x264()


@cache
def _ffmpeg_x264() -> bool:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return False
    out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False).stdout
    return "libx264" in out


def h264(img: np.ndarray, crf: int | None) -> np.ndarray:
    """Round trip through one intra-coded H.264 frame (libx264, yuv420p) at ``crf`` (0-51); None = unchanged.

    yuv420p needs even dimensions, so an odd-sized frame is edge-padded by one pixel and cropped back.
    ``-threads 1`` keeps the output deterministic (callers parallelise over frames instead).
    """
    _check(img)
    if crf is None:
        return img.copy()
    if not _ffmpeg_x264():
        raise RuntimeError("h264 needs an ffmpeg binary with libx264 on PATH")
    h, w = img.shape[:2]
    pad = np.pad(img, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    H, W = pad.shape[:2]
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1"]
    enc = subprocess.run(base + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-",
                                 "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-threads", "1",
                                 "-pix_fmt", "yuv420p", "-frames:v", "1", "-f", "h264", "-"],
                         input=np.ascontiguousarray(pad).tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(base + ["-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc, capture_output=True, check=True).stdout
    return np.frombuffer(dec, np.uint8)[:H * W * 3].reshape(H, W, 3)[:h, :w].copy()


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    """Area-average to 1/``factor`` of the size (at least 1 px per side); factor 1 = unchanged."""
    _check(img)
    if factor == 1:
        return img.copy()
    if factor < 1:
        raise ValueError(f"downscale factor must be >= 1, got {factor}")
    h, w = img.shape[:2]
    size = (max(1, round(w / factor)), max(1, round(h / factor)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise of sd ``sigma`` (8-bit code values) per channel, round and clip; 0 = unchanged."""
    _check(img)
    if sigma == 0:
        return img.copy()
    out = img.astype(np.float32) + rng.standard_normal(img.shape, dtype=np.float32) * np.float32(sigma)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _bt709_decode(v: np.ndarray) -> np.ndarray:
    return np.where(v < 0.081, v / 4.5, np.power(np.clip((v + 0.099) / 1.099, 0, None), 1 / 0.45))


def _bt709_encode(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(np.clip(x, 0, None), 0.45) - 0.099)


@cache
def exposure_lut(curve: str, ev: float) -> np.ndarray:
    """256-entry uint8 table: 8-bit code value -> the code value after an ``ev`` stop shift in scene light.

    ``curve`` is a curve id of ``cameralogbench.curves`` or ``"not_log"`` (BT.709 OETF). An 8-bit value p is
    read as the centre of its bin, (p + 0.5) / 256 of full range, the inverse of how the benchmark frames were
    quantised (16-bit >> 8, ``camlog.synth.render.quantise``), so a 0 EV table is the identity below the clip
    point. Scene light is clipped at the curve's clip point (``clip_linear``) where the formula table gives one,
    else at full range, so code values above the clip code (e.g. 8-bit 245-255 for LogC3) count as clipped.
    """
    code = (np.arange(256) + 0.5) / 256.0
    if curve == "not_log":
        out = _bt709_encode(np.clip(_bt709_decode(code) * 2.0 ** ev, 0, 1))
    else:
        from cameralogbench import curves

        lin = np.asarray(curves.decode(curve, code), dtype=np.float64) * 2.0 ** ev
        clip = curves.expected_table_row(curve).get("clip_linear")
        if clip:
            lin = np.minimum(lin, clip)
        with np.errstate(invalid="ignore"):
            out = np.asarray(curves.encode(curve, lin), dtype=np.float64)
    out = np.nan_to_num(out, nan=0.0)
    return np.clip(np.floor(np.clip(out, 0, 1) * (65535.0 / 256.0)), 0, 255).astype(np.uint8)


@cache
def exposure_curves() -> frozenset[str]:
    """The answer options :func:`exposure` can decode: every curve option ``cameralogbench`` has a formula for
    (aliases such as ``fuji_flog2c`` included) plus ``not_log``."""
    from cameralogbench import curves, taxonomy

    ok = {"not_log"}
    for c in taxonomy.OPTION_SET_CURVE_EXT2:
        try:
            curves.decode(c, np.array([0.5]))
        except (KeyError, ValueError):
            continue
        ok.add(c)
    return frozenset(ok)


def exposure(img: np.ndarray, ev: float, curve: str) -> np.ndarray:
    """Shift exposure by ``ev`` stops in scene light through ``curve`` (see :func:`exposure_lut`); 0 = unchanged."""
    _check(img)
    if ev == 0:
        return img.copy()
    if curve not in exposure_curves():
        raise ValueError(f"no transfer function for {curve!r}")
    return exposure_lut(curve, float(ev))[img]


@cache
def contrast_lut(strength: float) -> np.ndarray:
    """256-entry uint8 table of the S-curve blended with the identity by ``strength`` (0 = identity)."""
    x = np.arange(256) / 255.0
    s = 0.5 + 0.5 * np.tanh(_CONTRAST_K * (x - 0.5)) / np.tanh(_CONTRAST_K / 2)
    return np.clip(np.rint(255.0 * ((1 - strength) * x + strength * s)), 0, 255).astype(np.uint8)


def contrast(img: np.ndarray, strength: float) -> np.ndarray:
    """Apply the display-style S-curve of :func:`contrast_lut` to every channel; 0 = unchanged."""
    _check(img)
    if strength == 0:
        return img.copy()
    if not 0 < strength <= 1:
        raise ValueError(f"contrast strength must be in [0, 1], got {strength}")
    return contrast_lut(float(strength))[img]


def apply(img: np.ndarray, kind: str, level: float | None, *, curve: str | None = None,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """Dispatch one degradation by name. ``curve`` is needed by ``exposure``, ``rng`` by ``noise``."""
    if kind == "jpeg":
        return jpeg(img, None if level is None else int(level))
    if kind == "h264":
        return h264(img, None if level is None else int(level))
    if kind == "downscale":
        return downscale(img, level)
    if kind == "noise":
        if rng is None:
            raise ValueError("noise needs an rng")
        return noise(img, level, rng)
    if kind == "exposure":
        if curve is None:
            raise ValueError("exposure needs the clip's curve")
        return exposure(img, level, curve)
    if kind == "contrast":
        return contrast(img, level)
    raise ValueError(f"unknown degradation {kind!r}; expected one of {sorted(LEVELS)}")
