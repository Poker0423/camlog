"""camlog.measure on synthetic frames whose code values are known exactly (no dataset needed)."""
import json
import math

import cv2
import numpy as np
import pytest
from cameralogbench import curves

from camlog import measure

FRAME_H, FRAME_W = 180, 320                       # size of conftest.scene_linear(); checked below

# block positions of conftest.scene_linear() as (x, y, w, h) fractions, shrunk by a margin to stay inside
GREY = (44 / FRAME_W, 44 / FRAME_H, 52 / FRAME_W, 52 / FRAME_H)


def cv10_of_8bit(v: int) -> float:
    """10-bit code value that measure reports for an 8-bit pixel value."""
    return v * 1023 / 255


def test_sample_region_on_a_uniform_frame(tmp_path):
    p = tmp_path / "u.png"
    cv2.imwrite(str(p), np.full((40, 60, 3), (30, 120, 200), np.uint8))       # BGR
    r = measure.sample_region(str(p), 0.25, 0.25, 0.5, 0.5)
    assert r["pixels"] == 20 * 30
    assert r["mean_rgb"] == pytest.approx([cv10_of_8bit(200), cv10_of_8bit(120), cv10_of_8bit(30)], abs=0.1)
    assert r["std_rgb"] == [0.0, 0.0, 0.0]
    assert r["min_rgb"] == r["max_rgb"] == r["mean_rgb"]


@pytest.mark.parametrize("box", [(-1.0, -1.0, 0.0, 0.0), (1.0, 1.0, 0.5, 0.5), (0.5, 0.5, 0.0, 0.0)])
def test_sample_region_clamps_degenerate_boxes_to_at_least_2x2_pixels(tmp_path, box):
    p = tmp_path / "u.png"
    cv2.imwrite(str(p), np.full((40, 60, 3), 100, np.uint8))
    assert measure.sample_region(str(p), *box)["pixels"] >= 4


def test_16bit_and_greyscale_files_are_read_as_10bit_rgb(tmp_path):
    p16, pg = tmp_path / "a.png", tmp_path / "g.png"
    cv2.imwrite(str(p16), np.full((8, 8, 3), 32768, np.uint16))
    cv2.imwrite(str(pg), np.full((8, 8), 51, np.uint8))
    assert measure.sample_region(str(p16), 0, 0, 1, 1)["mean_rgb"] == [pytest.approx(32768 * 1023 / 65535, abs=0.1)] * 3
    assert measure.sample_region(str(pg), 0, 0, 1, 1)["mean_rgb"] == [pytest.approx(cv10_of_8bit(51), abs=0.1)] * 3


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        measure.sample_region(str(tmp_path / "nope.png"), 0, 0, 1, 1)
    with pytest.raises(FileNotFoundError):
        measure.view_png(str(tmp_path / "nope.png"))


def test_view_png_leaves_small_frames_untouched(tmp_path):
    p = tmp_path / "s.png"
    img = np.random.default_rng(0).integers(0, 256, (90, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(p), img)
    out = cv2.imdecode(np.frombuffer(measure.view_png(str(p)), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(out, img)


def test_frame_stats_finds_the_slog3_black_floor_and_grey_patch(make_frame):
    s = measure.frame_stats(make_frame("sony_slog3"))
    assert s["size"] == [FRAME_W, FRAME_H]
    assert sum(s["luma_histogram_percent"].values()) == pytest.approx(100, abs=0.5)
    # S-Log3 zero light = code 95; 8-bit storage moves it by at most one 8-bit step (4 code values)
    assert s["black_floor"]["block_estimate"] == pytest.approx(95, abs=4)
    assert s["black_floor"]["flat_true_black_found"] is True
    assert any(abs(v - 598) <= 4 for v in s["neutral_patch_levels"])         # 90 % white = code 598
    assert s["highlights"]["clipped_fraction"] == 0


@pytest.mark.parametrize(("code10", "block"), [(95, (20, 120, 80, 170)), (598, (240, 120, 300, 170))])
def test_patches_locate_the_flat_black_and_white_blocks(make_frame, code10, block):
    """The zero-light and 90 % white blocks of the scene come back as flat neutral patches at the right place."""
    p = measure.patches(make_frame("sony_slog3"))
    for patch in p["flat_patches"] + p["saturated_patches"]:
        x, y, w, h = patch["region"]
        assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
    hits = [q for q in p["flat_patches"] if abs(q["mean_rgb"][1] - code10) <= 4]
    assert hits, f"no flat patch at code {code10}"
    x, y, w, h = hits[0]["region"]
    x0, y0, x1, y1 = block
    assert x0 / FRAME_W <= x and x + w <= x1 / FRAME_W + 1e-3
    assert y0 / FRAME_H <= y + 1e-3 and y + h <= y1 / FRAME_H + 1e-3
    assert hits[0]["std"] == 0 and hits[0]["chroma"] == 0


def test_candidate_check_rules_out_curves_with_a_higher_black_level(make_frame):
    cc = measure.candidate_check(make_frame("sony_slog3"))
    assert set(cc["candidates"]) == set(measure.CURVE_IDS)
    assert cc["flat_true_black_found"] is True
    # a frame with true black at code 95 cannot be C-Log3 (black 128), N-Log (127) or Apple Log (154)
    assert {"canon_clog3", "nikon_nlog", "apple_log"} <= set(cc["ruled_out"])
    assert "sony_slog3" not in cc["ruled_out"]
    s3 = cc["candidates"]["sony_slog3"]
    assert s3["black_violation_cv"] == 0 and s3["decoded_negative_fraction"] == 0
    assert cc["candidates"]["apple_log"]["black_violation_cv"] > 20
    json.dumps(cc)


@pytest.mark.parametrize("curve", measure.CURVE_IDS)
@pytest.mark.parametrize("lin", [0.18, 0.72])
def test_decode_region_inverts_the_published_encoding(make_frame, curve, lin):
    """A flat 16-bit frame encoded with a curve decodes back to the same scene light with that curve."""
    path = make_frame(curve, np.full((32, 32), lin), bits=16)
    r = measure.decode_region(path, 0.1, 0.1, 0.8, 0.8, curve)
    assert r["curve"] == curve
    assert r["linear_rgb"] == pytest.approx([lin] * 3, rel=2e-3)
    if "stops_vs_18pct_grey" in r:                                           # curves with a known gamut
        assert r["stops_vs_18pct_grey"] == pytest.approx(math.log2(lin / 0.18), abs=0.01)


def test_decode_region_with_the_wrong_curve_disagrees(make_frame):
    path = make_frame("sony_slog3")
    right = measure.decode_region(path, *GREY, "sony_slog3")
    wrong = measure.decode_region(path, *GREY, "arri_logc4")
    assert right["stops_vs_18pct_grey"] == pytest.approx(0, abs=0.05)
    assert abs(wrong["stops_vs_18pct_grey"]) > 1
    bad = measure.decode_region(path, *GREY, "no_such_curve")
    assert "error" in bad and bad["valid_ids"] == measure.CURVE_IDS


def test_curve_table_matches_the_official_expected_values():
    rows = measure.curve_table()["curves"]
    assert set(rows) == set(measure.CURVE_IDS)
    for cid, row in rows.items():
        if "note" in row:                                                    # a curve without a formula
            continue
        ref = curves.expected_table_row(cid)
        assert row["grey18"] == ref["grey18"] and row["black"] == ref["black"], cid


def test_round_makes_json_safe_values():
    out = measure._round({"a": [np.float32(1.234), float("nan")], "b": (np.int64(3), float("inf")), "c": "x"})
    assert out == {"a": [1.2, None], "b": [3, None], "c": "x"}
    assert type(out["b"][0]) is int


def test_specialist_returns_ranked_probabilities(make_frame, tiny_ckpt):
    path = make_frame("sony_slog3")
    out = measure.specialist((path, path), str(tiny_ckpt), top=3)
    assert len(out["per_frame"]) == 2 and len(out["clip"]) == 3
    probs = list(out["clip"].values())
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1.001
