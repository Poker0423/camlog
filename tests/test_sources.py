"""camlog.synth.sources: pinhole views of an equirectangular panorama and crop normalisation (no download)."""
import math

import cv2
import numpy as np
import pytest

from camlog.synth import sources
from camlog.synth.sources import H, W


def test_view_of_a_constant_panorama_is_constant():
    pano = np.full((64, 128, 3), 0.5, np.float32)
    v = sources._view(pano, 0.3, -0.2, math.radians(60))
    assert v.shape == (H, W, 3) and np.allclose(v, 0.5)


def test_view_looks_where_it_is_pointed():
    """Bright upper hemisphere, dark lower one: looking up sees light, looking down sees dark."""
    pano = np.zeros((64, 128, 3), np.float32)
    pano[:32] = 1.0
    up = sources._view(pano, 0.0, 1.2, math.radians(30))
    down = sources._view(pano, 0.0, -1.2, math.radians(30))
    assert up.mean() > 0.99 and down.mean() < 0.01


def test_crops_are_normalised_to_18pct_log_average(tmp_path):
    rng = np.random.default_rng(0)
    pano = np.exp(rng.normal(0, 1.5, (64, 128, 3))).astype(np.float32)        # textured HDR scene
    path = tmp_path / "scene.hdr"
    cv2.imwrite(str(path), pano)
    asset, arr = sources._crops_one((str(path), 2))
    assert asset == "scene" and arr.shape == (2, H, W, 3) and arr.dtype == np.float16
    for crop in arr.astype(np.float32):
        lum = np.maximum(crop @ sources.LUMA[::-1], 1e-6)                      # crops are RGB; LUMA is BGR order
        assert math.exp(np.log(lum).mean()) == pytest.approx(0.18, rel=0.01)


def test_unreadable_panorama_gives_no_crops(tmp_path):
    bad = tmp_path / "broken.hdr"
    bad.write_bytes(b"not an image")
    assert sources._crops_one((str(bad), 3)) == ("broken", None)
