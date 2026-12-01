"""Render the demo's example clips from CC0 Poly Haven HDRIs with camlog's own renderer (no benchmark data).

Each example is a three-frame "pan" (three pinhole views of one panorama, like the benchmark's p25 / p50 / p75
frames) encoded with one curve by ``camlog.synth.render.Renderer`` (``camera`` arm: random exposure and white
balance, sensor clipping, noise, slight blur). The panoramas come from the specialist's *validation* split
(``data_train/crops/val_sources.json``), so the specialist never trained on these scenes; none of them is a scene
the benchmark's synthetic set was built from (``camlog.synth.sources fetch`` skips those).

    python scripts/make_demo_examples.py --hdri-root /mnt/qiankun/camlog/data_train/hdri

Writes lossless WebP frames + ``examples.json`` (scene, curve, seed, licence) to ``camlog/demo/examples/``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch

from camlog.synth import render
from camlog.synth.sources import LUMA, _view

DEFAULT_HDRI = os.environ.get("CAMLOG_HDRI_ROOT", "/mnt/qiankun/camlog/data_train/hdri")
OUT = Path(__file__).resolve().parents[1] / "camlog" / "demo" / "examples"
H, W = 432, 768                 # 2x the model input; small enough to ship, large enough to look at
# (example name, Poly Haven asset id from the validation split, curve, yaw of the first view in degrees, seed)
EXAMPLES = [
    ("piazza_slog3", "piazza_san_marco", "sony_slog3", 20.0, 1),
    ("cafe_logc3", "medieval_cafe", "arri_logc3", -60.0, 2),
    ("pines_display", "misty_pines", "not_log", 140.0, 3),
]
PAN_DEG, HFOV_DEG = 25.0, 70.0  # yaw step between the three views, horizontal field of view


def scene_linear(pano: np.ndarray, yaw0: float) -> torch.Tensor:
    """Three views of a panorama as Rec.709 linear [3, 3, H, W], scaled to a common log-average of 18 % grey."""
    views = [_view(pano, math.radians(yaw0 + k * PAN_DEG), 0.0, math.radians(HFOV_DEG), H, W) for k in range(3)]
    v = np.stack(views)                                                   # BGR, [3, H, W, 3]
    v *= 0.18 / math.exp(float(np.log(np.maximum(v @ LUMA, 1e-6)).mean()))  # one exposure for the whole clip
    return torch.from_numpy(np.ascontiguousarray(v[..., ::-1].transpose(0, 3, 1, 2))).float()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdri-root", default=DEFAULT_HDRI, help="Poly Haven .hdr files (env CAMLOG_HDRI_ROOT)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, asset, curve, yaw0, seed in EXAMPLES:
        pano = cv2.imread(str(Path(a.hdri_root) / f"{asset}.hdr"), cv2.IMREAD_UNCHANGED)
        if pano is None:
            raise SystemExit(f"{asset}.hdr not found under {a.hdri_root}")
        pano = np.nan_to_num(pano[..., :3].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lin = scene_linear(pano, yaw0)
        g = torch.Generator().manual_seed(seed)
        cls = torch.full((3,), render.CLASSES.index(curve))
        q = render.Renderer("cpu", "camera")(lin, cls, g).permute(0, 2, 3, 1).numpy().astype(np.uint8)
        files = []
        for k, rgb in enumerate(q):
            f = f"{name}_{k + 1}.webp"
            ok = cv2.imwrite(str(a.out / f), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_WEBP_QUALITY, 101])
            if not ok:
                raise SystemExit(f"could not write {f}")
            files.append(f)
        manifest.append({"name": name, "files": files, "curve": curve, "arm": "camera", "seed": seed,
                         "source": f"https://polyhaven.com/a/{asset}", "asset": asset, "licence": "CC0 1.0",
                         "yaw_deg": [yaw0 + k * PAN_DEG for k in range(3)], "hfov_deg": HFOV_DEG})
        print(name, curve, files, flush=True)
    (a.out / "examples.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
