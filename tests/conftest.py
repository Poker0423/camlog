"""Shared test setup.

Skips `data` / `gpu` / `demo` tests when the resource is absent, so selecting them never errors on a bare machine
(`data` tests read the dataset from the directory in the CAMLOG_DATA_ROOT environment variable), and provides
the tiny synthetic fixtures the default CPU suite is built on: frames encoded with a published Log formula
(`make_frame`) and a randomly initialised specialist checkpoint (`tiny_ckpt`).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np
import pytest


def data_root() -> Path | None:
    """The CameraLogBench root from CAMLOG_DATA_ROOT, or None if unset or not a directory."""
    root = os.environ.get("CAMLOG_DATA_ROOT")
    return Path(root) if root and Path(root).is_dir() else None


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    no_data = data_root() is None
    no_gpu = any("gpu" in it.keywords for it in items) and not _has_cuda()
    no_gradio = importlib.util.find_spec("gradio") is None
    for it in items:
        if no_data and "data" in it.keywords:
            it.add_marker(pytest.mark.skip(reason="CAMLOG_DATA_ROOT not set or not a directory"))
        if no_gpu and "gpu" in it.keywords:
            it.add_marker(pytest.mark.skip(reason="no CUDA device"))
        if no_gradio and "demo" in it.keywords:
            it.add_marker(pytest.mark.skip(reason="gradio not installed (pip install 'camlog[demo]')"))


@pytest.fixture()
def camlog_data_root() -> Path:
    """Dataset root for `data` tests (the collection hook has already skipped them if it is missing)."""
    root = data_root()
    assert root is not None
    return root


# ---------------------------------------------------------------- tiny synthetic fixtures shared by the unit tests
FRAME_H, FRAME_W = 180, 320


def scene_linear() -> np.ndarray:
    """A small grey scene in scene-linear light: a ramp over 10 stops plus flat 18 % grey, zero-light and
    90 % white blocks, so every measurement has a region with a known answer."""
    lin = np.tile(np.geomspace(0.002, 0.18 * 16, FRAME_W), (FRAME_H, 1))
    lin[40:100, 40:100] = 0.18
    lin[120:170, 20:80] = 0.0
    lin[120:170, 240:300] = 0.9
    return lin


@pytest.fixture()
def make_frame(tmp_path):
    """Factory: write a neutral frame encoded with a curve's published formula; returns its path (str).

    ``lin`` defaults to :func:`scene_linear`; ``bits`` = 8 (like the benchmark frames) or 16 (exact code values).
    """
    from cameralogbench import curves

    def make(curve: str = "sony_slog3", lin: np.ndarray | None = None, bits: int = 8, name: str = "f.png") -> str:
        lin = scene_linear() if lin is None else lin
        code = np.clip(np.asarray(curves.encode(curve, lin), dtype=np.float64), 0, 1)
        top, dtype = (255, np.uint8) if bits == 8 else (65535, np.uint16)
        img = np.repeat((code * top).round().astype(dtype)[..., None], 3, 2)
        path = tmp_path / name
        cv2.imwrite(str(path), img)
        return str(path)

    return make


@pytest.fixture()
def tiny_ckpt(tmp_path) -> Path:
    """A randomly initialised histogram-only specialist checkpoint in the format ``camlog.train`` writes."""
    import torch

    from camlog.model import Net
    from camlog.synth.render import CLASSES

    torch.manual_seed(0)
    path = tmp_path / "ckpt.pt"
    torch.save({"model": Net(len(CLASSES), "hist").state_dict(), "classes": CLASSES, "branches": "hist",
                "arm": "formula", "steps": 0}, path)
    return path
