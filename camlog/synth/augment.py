"""Optional training-data changes of specialist v2 (all off by default, so v1 renders are unchanged).

Each change targets a failure of the v1 specialist documented in ``docs/findings_robustness.md`` and
``docs/error_analysis.md``; whether it helps is measured on the dev slice (``docs/findings_v2_dev.md``).
Every change is applied per image with a probability, so a batch mixes clean and changed renders.

* ``codec``  (8-bit, all classes) a delivery re-encode at the model's resolution: RGB -> Y'CbCr (BT.601 or BT.709
  matrix, full or limited range, rounded to 8 bits), 4:2:0 chroma subsampling, and JPEG-style quantisation of
  8x8 DCT blocks (IJG tables at a random quality), then back to 8-bit RGB. Motivation: v1 never saw a codec, and
  even JPEG q90 changes about a quarter of its real_dev answers. The real re-encodes happen at 1920 px, five
  times the model's resolution, so this is a stronger and coarser version of the same kinds of change.
* ``optics`` (scene light, all classes, before the curve) lens effects the HDR panoramas lack: defocus blur
  (Gaussian, sigma up to 2 px at the model's resolution), vignetting (radial fall-off up to 50 % in the corners)
  and veiling glare (up to 5 % of the frame's mean luminance added everywhere, which lifts the shadows as haze
  and flare do in real footage). Motivation: the most frequent v1 error is a real Log clip called "not Log".
* ``graded`` (the "not Log" class only) harder negatives: a share of the display renderings gets a matte /
  faded grade, i.e. lifted blacks (2-12 % of full range, with a small per-channel tint) and lowered whites, the
  flat look of graded footage that a lifted black level alone would make look like Log.

The random draws of a change are made only when its probability is above zero, so with every probability at
zero the renderer consumes the generator exactly as v1 did and reproduces v1's training stream.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Augment:
    """Per-image probabilities of the three v2 changes (0 = off)."""

    codec: float = 0.0
    optics: float = 0.0
    graded: float = 0.0

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"augment probability {k} must be in [0, 1], got {v}")

    def active(self) -> bool:
        """Whether any change is switched on."""
        return any(v > 0 for v in asdict(self).values())

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


# IJG (libjpeg) base quantisation tables, ITU-T T.81 Annex K, tables K.1 (luminance) and K.2 (chrominance).
_Q_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
           14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_Q_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
             47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32
CODEC_QUALITY = (60.0, 98.0)          # JPEG quality range of the codec change
_KR_KB = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


def _rand(n: int, device: torch.device, g: torch.Generator | None) -> torch.Tensor:
    return torch.rand(n, device=device, generator=g)


def quant_tables(quality: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """IJG quality scaling of the base tables: quality [B] in 1..100 -> (luma, chroma) tables [B, 8, 8]."""
    q = quality.clamp(1, 100)
    scale = torch.where(q < 50, 5000.0 / q, 200.0 - 2.0 * q).view(-1, 1, 1)
    base = torch.tensor([_Q_LUMA, _Q_CHROMA], dtype=torch.float32, device=quality.device).view(1, 2, 8, 8)
    t = torch.floor((base * scale.unsqueeze(1) + 50.0) / 100.0).clamp(1, 255)
    return t[:, 0], t[:, 1]


def _dct_matrix(device: torch.device) -> torch.Tensor:
    k = torch.arange(8, dtype=torch.float32, device=device)
    d = torch.cos((2 * k.view(1, 8) + 1) * k.view(8, 1) * math.pi / 16) * math.sqrt(2 / 8)
    d[0] /= math.sqrt(2)
    return d                                                            # orthonormal DCT-II, rows = frequencies


def dct_quantise(plane: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """JPEG-style lossy step on 8-bit planes [B, H, W]: level shift, 8x8 DCT, round(coef / table) * table, inverse.

    The plane is edge-padded to a multiple of 8 and cropped back. ``table`` is [B, 8, 8].
    """
    B, H, W = plane.shape
    ph, pw = -H % 8, -W % 8
    x = F.pad(plane.unsqueeze(1), (0, pw, 0, ph), mode="replicate").squeeze(1) - 128.0
    h8, w8 = (H + ph) // 8, (W + pw) // 8
    blocks = x.view(B, h8, 8, w8, 8).permute(0, 1, 3, 2, 4)            # [B, h8, w8, 8, 8]
    d = _dct_matrix(plane.device)
    coef = d @ blocks @ d.T
    t = table.view(B, 1, 1, 8, 8)
    coef = torch.round(coef / t) * t
    out = (d.T @ coef @ d).permute(0, 1, 3, 2, 4).reshape(B, H + ph, W + pw) + 128.0
    return out[:, :H, :W]


def ycbcr_round_trip(rgb: torch.Tensor, kr: torch.Tensor, kb: torch.Tensor, limited: torch.Tensor,
                     quality: torch.Tensor | None = None) -> torch.Tensor:
    """8-bit RGB [B,3,H,W] -> 8-bit Y'CbCr (matrix kr/kb [B], full or limited range) -> 4:2:0 -> (DCT) -> RGB.

    ``limited`` [B] is 1.0 for video range (Y 16-235, C 16-240) and 0.0 for full range (JFIF). ``quality`` [B]
    switches on the DCT step. Returns rounded 8-bit values 0..255 as floats.
    """
    B = rgb.shape[0]
    kr, kb, lim = kr.view(B, 1, 1), kb.view(B, 1, 1), limited.view(B, 1, 1)
    r, g, b = (rgb / 255.0).unbind(1)
    y = kr * r + (1 - kr - kb) * g + kb * b
    cb, cr = (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))
    ys, cs = 255.0 + lim * (219.0 - 255.0), 255.0 + lim * (224.0 - 255.0)
    y8 = torch.round(16.0 * lim + ys * y).clamp(0, 255)
    c8 = torch.round(128.0 + cs.unsqueeze(1) * torch.stack([cb, cr], 1)).clamp(0, 255)    # [B, 2, H, W]
    H, W = y8.shape[-2:]
    sub = F.avg_pool2d(F.pad(c8, (0, W % 2, 0, H % 2), mode="replicate"), 2)            # 4:2:0
    if quality is not None:
        qy, qc = quant_tables(quality)
        y8 = dct_quantise(y8, qy).round().clamp(0, 255)
        h2, w2 = sub.shape[-2:]
        sub = dct_quantise(sub.reshape(B * 2, h2, w2), qc.repeat_interleave(2, 0)).view(B, 2, h2, w2)
    sub = sub.round().clamp(0, 255)
    c = F.interpolate(sub, scale_factor=2, mode="nearest")[..., :H, :W]
    y = (y8 - 16.0 * lim) / ys
    cb, cr = ((c - 128.0) / cs.unsqueeze(1)).unbind(1)
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return torch.round(torch.stack([r, g, b], 1) * 255.0).clamp(0, 255)


def codec(q: torch.Tensor, p: float, g: torch.Generator | None) -> torch.Tensor:
    """The codec change on 8-bit renders [B,3,H,W] (0..255 floats), each image with probability ``p``."""
    if p <= 0:
        return q
    B, dev = q.shape[0], q.device
    on, mat, rng, dct, qual = (_rand(B, dev, g) for _ in range(5))
    sel = on < p
    if not sel.any():
        return q
    bt709 = mat < 0.5
    kr = torch.where(bt709, _KR_KB["bt709"][0], _KR_KB["bt601"][0])
    kb = torch.where(bt709, _KR_KB["bt709"][1], _KR_KB["bt601"][1])
    limited = (rng < 0.5).float()
    lo, hi = CODEC_QUALITY
    quality = lo + (hi - lo) * qual
    out = q.clone()
    # Most images also get the DCT step; the rest only the colour-space and chroma round trip.
    for with_dct in (True, False):
        m = sel & ((dct < 0.75) == with_dct)
        if m.any():
            out[m] = ycbcr_round_trip(q[m], kr[m], kb[m], limited[m], quality[m] if with_dct else None)
    return out


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, radius: int = 4) -> torch.Tensor:
    """Separable per-image Gaussian blur of [B,C,H,W] with sigma [B] in pixels (about 0 leaves x unchanged)."""
    B, C, H, W = x.shape
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t.view(1, -1) / sigma.clamp_min(1e-3).view(-1, 1)) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(C, 0)           # [B*C, 2r+1]
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (radius, radius, 0, 0), mode="replicate"), k.view(B * C, 1, 1, -1), groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, radius, radius), mode="replicate"), k.view(B * C, 1, -1, 1), groups=B * C)
    return y.view(B, C, H, W)


LUMA = (0.2126, 0.7152, 0.0722)
MAX_BLUR, MAX_VIGNETTE, MAX_GLARE = 2.0, 0.5, 0.05


def optics(lin: torch.Tensor, p: float, g: torch.Generator | None) -> torch.Tensor:
    """The optics change on scene-linear Rec.709 crops [B,3,H,W], each image with probability ``p``.

    Order follows the light path: the lens blurs the scene, vignetting darkens the corners, and veiling glare adds
    a uniform veil proportional to the mean luminance reaching the sensor.
    """
    if p <= 0:
        return lin
    B, _, H, W = lin.shape
    dev = lin.device
    on = (_rand(B, dev, g) < p).float()
    sigma, vig, glare, cx, cy = (_rand(B, dev, g) for _ in range(5))
    x = gaussian_blur(lin, sigma * MAX_BLUR * on)
    yy = torch.linspace(-1, 1, H, device=dev).view(1, H, 1) * (H / W)
    xx = torch.linspace(-1, 1, W, device=dev).view(1, 1, W)
    r2 = ((xx - 0.2 * (cx.view(B, 1, 1) - 0.5)) ** 2 + (yy - 0.2 * (cy.view(B, 1, 1) - 0.5)) ** 2)
    r2 = r2 / (1 + (H / W) ** 2)                                        # 1 at the corners of a centred frame
    x = x * (1 - (vig * MAX_VIGNETTE * on).view(B, 1, 1) * r2.clamp(0, 1.5)).unsqueeze(1)
    luma = torch.tensor(LUMA, device=dev).view(1, 3, 1, 1)
    mean = (x.clamp_min(0) * luma).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    return x + (glare * MAX_GLARE * on).view(B, 1, 1, 1) * mean


GRADED_LIFT, GRADED_TINT, GRADED_WHITE = (0.02, 0.12), 0.01, (0.88, 1.0)


def graded(v: torch.Tensor, p: float, g: torch.Generator | None) -> torch.Tensor:
    """The matte-grade change on full-range display code values v [B,3,H,W] in 0..1, each with probability ``p``.

    out = lift + (white - lift) * v per channel, with lift in GRADED_LIFT (+ a tint of sd GRADED_TINT per
    channel) and white in GRADED_WHITE. Monotone, so the frame stays a display rendering of the same scene.
    """
    if p <= 0:
        return v
    B, dev = v.shape[0], v.device
    on = (_rand(B, dev, g) < p).float().view(B, 1, 1, 1)
    lift = GRADED_LIFT[0] + (GRADED_LIFT[1] - GRADED_LIFT[0]) * _rand(B, dev, g).view(B, 1, 1, 1)
    lift = (lift + GRADED_TINT * torch.randn(B, 3, 1, 1, device=dev, generator=g)).clamp(0, 0.2)
    white = GRADED_WHITE[0] + (GRADED_WHITE[1] - GRADED_WHITE[0]) * _rand(B, dev, g).view(B, 1, 1, 1)
    out = lift + (white - lift) * v
    return v * (1 - on) + out * on
