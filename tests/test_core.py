"""Unit tests that need no dataset, no GPU and no model call."""
import json

import cv2
import numpy as np
import pytest
import torch
from cameralogbench import curves

from camlog import measure, split
from camlog.synth import render


@pytest.fixture()
def slog3_frame(tmp_path):
    """A synthetic S-Log3 frame: grey ramp from black to 4 stops over grey, plus a mid-grey block."""
    lin = np.tile(np.geomspace(0.002, 0.18 * 16, 640, dtype=np.float64), (360, 1))
    lin[100:200, 100:200] = 0.18
    code = np.asarray(curves.encode("sony_slog3", lin))
    img = np.repeat((np.clip(code, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, 2)
    path = tmp_path / "f.png"
    cv2.imwrite(str(path), img)
    return str(path)


def test_sample_region_reads_10bit_code_values(slog3_frame):
    r = measure.sample_region(slog3_frame, 110 / 640, 110 / 360, 80 / 640, 80 / 360)
    assert r["mean_rgb"] == pytest.approx([420, 420, 420], abs=3)        # S-Log3 mid grey = code 420


def test_decode_region_recovers_scene_light(slog3_frame):
    r = measure.decode_region(slog3_frame, 110 / 640, 110 / 360, 80 / 640, 80 / 360, "sony_slog3")
    assert r["stops_vs_18pct_grey"] == pytest.approx(0.0, abs=0.05)
    wrong = measure.decode_region(slog3_frame, 110 / 640, 110 / 360, 80 / 640, 80 / 360, "arri_logc4")
    assert abs(wrong["stops_vs_18pct_grey"]) > 1.0                       # another curve disagrees
    assert "error" in measure.decode_region(slog3_frame, 0, 0, 1, 1, "no_such_curve")


def test_curve_table_matches_published_values():
    t = measure.curve_table()["curves"]
    assert t["sony_slog3"]["grey18"] == 420 and t["sony_slog3"]["black"] == 95
    assert t["arri_logc3"]["grey18"] == 400
    assert set(measure.CURVE_IDS) == set(t)


def test_frame_stats_and_candidate_check_are_json_and_path_free(slog3_frame):
    for out in (measure.frame_stats(slog3_frame), measure.candidate_check(slog3_frame), measure.patches(slog3_frame)):
        text = json.dumps(out)
        assert "f.png" not in text and "/" + "tmp" not in text
    cc = measure.candidate_check(slog3_frame)
    assert set(cc["candidates"]) == set(measure.CURVE_IDS)


def test_view_png_is_capped(tmp_path):
    p = tmp_path / "big.png"
    cv2.imwrite(str(p), np.zeros((1080, 1920, 3), np.uint8))
    img = cv2.imdecode(np.frombuffer(measure.view_png(str(p)), np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) == measure.VIEW_LONG_SIDE


def near_knee(cid: str, lin: np.ndarray, margin: float = 1e-3) -> np.ndarray:
    """Values within `margin` of a segment knee the official package excludes from round trips."""
    mask = np.zeros(lin.shape, dtype=bool)
    for lo, hi in curves.round_trip_exclusions(cid):
        mask |= (lin >= lo - margin) & (lin <= hi + margin)
    return mask


@pytest.mark.parametrize("seed", range(5))
def test_renderer_lut_matches_formula(seed):
    """Under 0.01 code value everywhere except right at a published discontinuity (see test_render for that)."""
    r = render.Renderer("cpu", "formula")
    lin = torch.rand(len(render.LOG_CLASSES), 3, 8, 8, generator=torch.Generator().manual_seed(seed)) * 4
    got = r.encode(lin, torch.arange(len(render.LOG_CLASSES))).numpy()
    for i, cid in enumerate(render.LOG_CLASSES):
        x = lin[i].numpy().astype(np.float64)
        err = np.abs(np.asarray(curves.encode(cid, x)) - got[i]) * 1023
        assert err[~near_knee(cid, x)].max() < 0.01, cid


@pytest.mark.parametrize("arm", render.ARMS)
def test_renderer_output_range_and_determinism(arm):
    r = render.Renderer("cpu", arm)
    lin = torch.rand(len(render.CLASSES), 3, 16, 16) * 0.5
    cls = torch.arange(len(render.CLASSES))
    a = r(lin, cls, torch.Generator().manual_seed(1))
    b = r(lin, cls, torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.min() >= 0 and a.max() <= 255 and torch.equal(a, a.round())


def test_formula_arm_puts_grey_on_the_published_code():
    r = render.Renderer("cpu", "formula")
    i = render.LOG_CLASSES.index("sony_slog3")
    q = r(torch.full((1, 3, 4, 4), 0.18), torch.tensor([i]))
    assert q.mean().item() == pytest.approx(420 / 4, abs=1)                 # 8-bit value of code 420


def test_split_is_stratified_disjoint_and_keeps_negatives_with_their_source(tmp_path):
    items = []
    for c, curve in enumerate(["sony_slog3", "dji_dlog", "arri_logc3"]):
        for k in range(10):
            cid = f"R{c}{k:02d}"
            for task in ("curve", "camera", "curve_absent"):
                items.append({"item_id": f"{cid}__{task}", "clip_id": cid, "task": task,
                              "gold": {"primary": curve}, "meta": {}})
    for k in range(6):                                                      # graded negatives of R0xx clips
        items.append({"item_id": f"N{k}__curve", "clip_id": f"N{k}", "task": "curve",
                      "gold": {"primary": "not_log"}, "meta": {"graded_from": f"R0{k:02d}"}})
    ann = tmp_path / "real.jsonl"
    ann.write_text("".join(json.dumps(i) + "\n" for i in items))
    split.main(["--annotations", str(ann), "--out-dir", str(tmp_path)])

    def load(name: str) -> list[dict]:
        return [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]

    dev, test = load("real_dev.jsonl"), load("real_test.jsonl")
    dev_clips, test_clips = {i["clip_id"] for i in dev}, {i["clip_id"] for i in test}
    assert not dev_clips & test_clips and len(dev) + len(test) == len(items)
    for curve in ("sony_slog3", "dji_dlog", "arri_logc3"):
        assert sum(i["task"] == "curve" and i["gold"]["primary"] == curve for i in dev) == 2
    for i in items:
        src = i["meta"].get("graded_from")
        if src:
            assert (i["clip_id"] in dev_clips) == (src in dev_clips)
