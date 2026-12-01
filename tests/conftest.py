"""Skip `data` / `gpu` / `demo` tests when the resource is absent, so selecting them never errors on a bare machine.

`data` tests read the dataset from the directory in the CAMLOG_DATA_ROOT environment variable.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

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
