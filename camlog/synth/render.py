"""GPU renderer: scene-linear Rec.709 crops -> what a camera would have written to an 8-bit frame.

Every Log class is rendered with the vendor's published formula (``cameralogbench.curves``, sampled into a
dense lookup table so it runs on the GPU) in that curve's native gamut. Realism levels ("arms", cumulative):

  formula   nominal exposure (log-average = 18 % grey), nothing else   -- the benchmark's synthetic recipe
  exposure  + random exposure (about +-3 stops) and white-balance error
  camera    + sensor clipping at the curve's clip point, shot/read noise before encoding, slight blur after

The ``not_log`` class is a display rendering (tone curve + Rec.709 OETF) with random contrast, saturation
and signal range.

Specialist v2 adds three optional changes on top of an arm (``camlog.synth.augment.Augment``: a codec
round trip, lens optics and graded not-Log negatives). They are off by default, and then the renderer is
exactly the v1 renderer, random stream included.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from cameralogbench import curves, taxonomy

from camlog.synth import augment

NOT_LOG = taxonomy.NOT_LOG
# every option with a published formula (D-Log M has none) + "not Log"
LOG_CLASSES = [o for o in taxonomy.OPTION_SET_CURVE_EXT2
               if o not in (taxonomy.NOT_LOG, taxonomy.UNDETERMINED, "dji_dlogm")]
CLASSES = LOG_CLASSES + [NOT_LOG]
ARMS = ("formula", "exposure", "camera")

_K, _N, _XMIN, _XMAX = 1000.0, 16385, -0.05, 200.0
_U0, _U1 = math.asinh(_K * _XMIN), math.asinh(_K * _XMAX)


def quantise(code: torch.Tensor) -> torch.Tensor:
    """Normalised code value -> the 8-bit value stored in a benchmark frame (16-bit >> 8), as 0..255 integers."""
    return torch.floor(code.clamp(0, 1) * (65535.0 / 256.0)).clamp(0, 255)


class Renderer:
    def __init__(self, device: torch.device | str, arm: str = "camera", aug: augment.Augment | None = None):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.device, self.level = torch.device(device), ARMS.index(arm)
        self.aug = aug or augment.Augment()
        x = np.sinh(np.linspace(_U0, _U1, _N)) / _K
        self.lut = torch.tensor(np.stack([np.asarray(curves.encode(c, x), dtype=np.float64) for c in LOG_CLASSES]),
                                dtype=torch.float32, device=self.device)                      # [C, N]
        to_xyz = curves.gamut_to_xyz("rec709")
        self.mat = torch.tensor(np.stack([curves.xyz_to_gamut(curves.curve_gamut(c)) @ to_xyz for c in LOG_CLASSES]),
                                dtype=torch.float32, device=self.device)                      # [C, 3, 3]
        clip = [curves.expected_table_row(c).get("clip_linear") or _XMAX for c in LOG_CLASSES]
        self.clip = torch.tensor(clip, dtype=torch.float32, device=self.device)
        self.luma = torch.tensor([0.2126, 0.7152, 0.0722], device=self.device).view(1, 3, 1, 1)

    def encode(self, lin: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        """Per-sample curve lookup. lin [B,3,H,W] in the curve's gamut, cls [B] indices into LOG_CLASSES."""
        u = (torch.asinh(lin.clamp(_XMIN, _XMAX) * _K) - _U0) / (_U1 - _U0) * (_N - 1)
        i0 = u.floor().clamp(0, _N - 2).long()
        w = u - i0
        lut = self.lut[cls]                                             # [B, N]
        B = lin.shape[0]
        flat = i0.view(B, -1)
        y0 = torch.gather(lut, 1, flat).view_as(lin)
        y1 = torch.gather(lut, 1, flat + 1).view_as(lin)
        return y0 + (y1 - y0) * w

    def _log(self, lin: torch.Tensor, cls: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        B = lin.shape[0]

        def r(*s: int) -> torch.Tensor:
            return torch.rand(*s, device=self.device, generator=g)

        def n(*s: int) -> torch.Tensor:
            return torch.randn(*s, device=self.device, generator=g)

        if self.level >= 1:
            stops = (n(B, 1, 1, 1) * 1.2).clamp(-3, 3)
            wb = torch.cat([n(B, 1, 1, 1) * 0.15, torch.zeros(B, 1, 1, 1, device=self.device), n(B, 1, 1, 1) * 0.15], 1)
            lin = lin * torch.pow(2.0, stops + wb)
        lin = torch.einsum("bij,bjhw->bihw", self.mat[cls], lin)
        if self.level >= 2:
            lin = torch.minimum(lin, self.clip[cls].view(B, 1, 1, 1))          # sensor saturation
            shot = torch.pow(10.0, -4.5 + 1.8 * r(B, 1, 1, 1))                 # variance = shot * signal + read^2
            read = torch.pow(10.0, -4.0 + 1.2 * r(B, 1, 1, 1))
            lin = lin + n(*lin.shape) * torch.sqrt(shot * lin.clamp_min(0) + read * read)
        code = self.encode(lin, cls)
        if self.level >= 2:
            code = self._blur(code, r(B) * 0.8)
        return code

    def _blur(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Per-sample 3x3 Gaussian blur (sigma in pixels; ~0 leaves the image unchanged)."""
        B = x.shape[0]
        side = torch.exp(-0.5 / sigma.clamp_min(1e-3) ** 2)
        k1 = torch.stack([side, torch.ones_like(side), side], 1)
        k1 = k1 / k1.sum(1, keepdim=True)
        k2 = (k1[:, :, None] * k1[:, None, :]).repeat_interleave(3, 0).unsqueeze(1)   # [B*3,1,3,3]
        y = F.conv2d(F.pad(x.reshape(1, B * 3, *x.shape[2:]), (1, 1, 1, 1), mode="replicate"), k2, groups=B * 3)
        return y.view_as(x)

    def _display(self, lin: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        B = lin.shape[0]

        def r(*s: int) -> torch.Tensor:
            return torch.rand(*s, device=self.device, generator=g)

        def n(*s: int) -> torch.Tensor:
            return torch.randn(*s, device=self.device, generator=g)

        x = lin.clamp_min(0) * torch.pow(2.0, (n(B, 1, 1, 1) * 0.7).clamp(-2, 2))
        white = 2.0 + 10.0 * r(B, 1, 1, 1)
        x = x / 0.18 * 0.22                                             # mid grey lands near 41 % after the OETF
        x = x * (1 + x / white ** 2) / (1 + x)                          # extended Reinhard shoulder
        y = (x * self.luma).sum(1, keepdim=True)
        x = (y + (x - y) * (0.7 + 0.7 * r(B, 1, 1, 1))).clamp(0, 1)     # saturation
        x = torch.pow(x, 0.85 + 0.5 * r(B, 1, 1, 1))                    # contrast
        v = torch.where(x < 0.018, 4.5 * x, 1.099 * torch.pow(x.clamp_min(1e-6), 0.45) - 0.099)
        legal = (r(B, 1, 1, 1) < 0.5).float()
        v = augment.graded(v, self.aug.graded, g)
        return v * (1 - legal) + (64 + 876 * v) / 1023 * legal

    @torch.no_grad()
    def __call__(self, lin: torch.Tensor, cls: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """lin [B,3,H,W] float (Rec.709 linear, log-average 0.18), cls [B] indices into CLASSES.

        Returns 8-bit values 0..255.
        """
        g = generator
        lin = augment.optics(lin.float(), self.aug.optics, g)
        out = torch.empty_like(lin)
        is_log = cls < len(LOG_CLASSES)
        if is_log.any():
            out[is_log] = self._log(lin[is_log], cls[is_log], g)
        if (~is_log).any():
            out[~is_log] = self._display(lin[~is_log], g)
        return augment.codec(quantise(out), self.aug.codec, g)
