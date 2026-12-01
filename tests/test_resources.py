"""Smoke tests that need the real dataset or a GPU; deselected by default (see pyproject `addopts`)."""
import json

import numpy as np
import pytest
import torch
from cameralogbench import taxonomy

from camlog import measure
from camlog.synth import render


@pytest.mark.data
def test_real_annotations_have_known_gold_and_existing_frames(camlog_data_root):
    lines = (camlog_data_root / "annotations" / "real.jsonl").read_text(encoding="utf-8").splitlines()
    curve_items = [it for it in map(json.loads, filter(str.strip, lines)) if it["task"] == "curve"]
    assert curve_items
    known = set(taxonomy.OPTION_SET_CURVE_EXT2)
    for it in curve_items:
        assert it["gold"]["primary"] in known, it["item_id"]
        for p in it["input"]["frames_webp"]:
            assert (camlog_data_root / p).is_file(), p


@pytest.mark.data
def test_measurement_tools_run_on_a_real_frame(camlog_data_root):
    lines = (camlog_data_root / "annotations" / "real.jsonl").read_text(encoding="utf-8").splitlines()
    frame = str(camlog_data_root / json.loads(lines[0])["input"]["image_webp"])
    stats = measure.frame_stats(frame)
    assert json.dumps(stats) and str(camlog_data_root) not in json.dumps(stats)
    assert set(measure.candidate_check(frame)["candidates"]) == set(measure.CURVE_IDS)


@pytest.mark.gpu
def test_gpu_renderer_matches_cpu_on_the_formula_arm():
    lin = torch.rand(len(render.CLASSES), 3, 8, 8) * 0.5
    cls = torch.arange(len(render.LOG_CLASSES))
    cpu = render.Renderer("cpu", "formula").encode(lin[: len(cls)], cls)
    gpu = render.Renderer("cuda", "formula").encode(lin[: len(cls)].cuda(), cls.cuda()).cpu()
    assert np.abs((cpu - gpu).numpy()).max() * 1023 < 0.01                 # under 0.01 code value
