"""Delivery degradations (camlog.degrade) and the robustness study (scripts/robustness.py) on tiny synthetic
fixtures. No dataset, no GPU; the H.264 tests need an ffmpeg binary with libx264 and are skipped without one."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from cameralogbench import curves

from camlog import degrade

ROOT = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(not degrade.has_ffmpeg(), reason="no ffmpeg with libx264 on PATH")


def _script():
    spec = importlib.util.spec_from_file_location("robustness", ROOT / "scripts" / "robustness.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["robustness"] = mod
    spec.loader.exec_module(mod)
    return mod


def frame(h: int = 45, w: int = 67, seed: int = 0) -> np.ndarray:
    """A small textured RGB frame (smooth gradient + texture), odd-sized on purpose."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([40 + 150 * xx / w, 60 + 120 * yy / h, 128 + 40 * np.sin(xx / 3.0)], -1)
    return np.clip(base + rng.normal(0, 10, (h, w, 3)), 0, 255).astype(np.uint8)


def run(kind: str, img: np.ndarray, level) -> np.ndarray:
    return degrade.apply(img, kind, level, curve="sony_slog3", rng=np.random.default_rng(0))


# ---------------------------------------------------------------- shapes, dtype, identity at level 0
@pytest.mark.parametrize("kind", sorted(degrade.LEVELS))
def test_neutral_level_is_an_exact_copy(kind):
    if kind == "h264" and not degrade.has_ffmpeg():
        pytest.skip("no ffmpeg")
    img = frame()
    out = run(kind, img, degrade.NEUTRAL[kind])
    assert out.dtype == np.uint8 and np.array_equal(out, img) and out is not img


@pytest.mark.parametrize("kind", sorted(degrade.LEVELS))
def test_every_level_keeps_dtype_and_shape_and_changes_the_frame(kind):
    if kind == "h264" and not degrade.has_ffmpeg():
        pytest.skip("no ffmpeg")
    img = frame()
    for level in degrade.LEVELS[kind]:
        out = run(kind, img, level)
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
        if kind == "downscale":
            assert out.shape[:2] == (round(45 / level), round(67 / level))
        else:
            assert out.shape == img.shape
            assert not np.array_equal(out, img)


def test_inputs_must_be_8bit_rgb():
    with pytest.raises(ValueError, match="uint8"):
        degrade.jpeg(frame().astype(np.float32), 50)
    with pytest.raises(ValueError, match="H x W x 3"):
        degrade.contrast(frame()[..., 0], 0.5)
    with pytest.raises(ValueError, match="unknown degradation"):
        degrade.apply(frame(), "blur", 1)
    with pytest.raises(ValueError, match="rng"):
        degrade.apply(frame(), "noise", 2)
    with pytest.raises(ValueError, match="curve"):
        degrade.apply(frame(), "exposure", 1)


# ---------------------------------------------------------------- each degradation does what it says
def _err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def test_jpeg_error_grows_as_quality_drops():
    img = cv2.GaussianBlur(frame(64, 96), (5, 5), 1.5)
    errs = [_err(degrade.jpeg(img, q), img) for q in (95, *degrade.LEVELS["jpeg"])]
    assert errs == sorted(errs) and errs[-1] > 2 * errs[0]


@needs_ffmpeg
def test_h264_round_trip_keeps_odd_sizes_is_deterministic_and_degrades_with_crf():
    img = frame(64 + 1, 96 + 1)
    out = degrade.h264(img, 23)
    assert out.shape == img.shape and np.array_equal(out, degrade.h264(img, 23))
    assert _err(out, img) < 12                                  # a sane round trip (colour matrix, range) ...
    assert _err(degrade.h264(img, 44), img) > _err(degrade.h264(img, 10), img)     # ... that loses more at high CRF


def test_downscale_area_averages_and_rejects_upscaling():
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, ::2] = 200
    assert np.all(degrade.downscale(img, 2) == 100)
    assert degrade.downscale(img, 64).shape == (1, 1, 3)
    with pytest.raises(ValueError):
        degrade.downscale(img, 0.5)


def test_noise_has_the_requested_sd_and_is_reproducible():
    img = np.full((200, 200, 3), 128, np.uint8)
    out = degrade.noise(img, 4, np.random.default_rng(1))
    assert abs(out.astype(float).std() - 4) < 0.1 and abs(out.astype(float).mean() - 128) < 0.1
    assert np.array_equal(out, degrade.noise(img, 4, np.random.default_rng(1)))
    assert not np.array_equal(out, degrade.noise(img, 4, np.random.default_rng(2)))


def test_exposure_moves_grey_by_the_curves_slope_per_stop():
    row = curves.expected_table_row("sony_slog3")                 # 10-bit grey and slope per stop
    grey = int(row["grey18"] / 1023 * 255)
    img = np.full((4, 4, 3), grey, np.uint8)
    for ev in (-1, 1):
        shift = int(degrade.exposure(img, ev, "sony_slog3")[0, 0, 0]) - grey
        assert shift == pytest.approx(ev * row["slope_per_stop"] / 1023 * 255, abs=1.5)
    there_and_back = degrade.exposure(degrade.exposure(img, 1, "sony_slog3"), -1, "sony_slog3")
    assert np.abs(there_and_back.astype(int) - grey).max() <= 1


def test_exposure_clips_highlights_and_handles_display_referred_frames():
    clip_code = curves.expected_table_row("arri_logc3")["clip"] / 1023 * 255
    assert degrade.exposure_lut("arri_logc3", 1.0).max() <= np.ceil(clip_code)
    lut = degrade.exposure_lut("not_log", 1.0)
    assert lut[0] == 0 and lut[255] == 255 and lut[128] > 128 and np.all(np.diff(lut.astype(int)) >= 0)
    with pytest.raises(ValueError, match="transfer function"):
        degrade.exposure(frame(), 1, "undetermined")


@pytest.mark.parametrize("curve", sorted(degrade.exposure_curves()))
def test_exposure_tables_are_monotone_and_identity_at_0ev_below_the_clip(curve):
    lut0 = degrade.exposure_lut(curve, 0.0)
    clip = curves.expected_table_row(curve).get("clip") if curve != "not_log" else None
    top = int(clip / 1023 * 255) if clip else 255
    assert np.array_equal(lut0[:top], np.arange(top))
    for ev in degrade.LEVELS["exposure"]:
        lut = degrade.exposure_lut(curve, float(ev))
        assert np.all(np.diff(lut.astype(int)) >= 0)
        assert (lut[128] > 128) == (ev > 0)


def test_contrast_curve_keeps_black_mid_white_and_steepens_midtones():
    lut = degrade.contrast_lut(1.0)
    assert (lut[0], lut[255]) == (0, 255) and abs(int(lut[128]) - 128) <= 1
    gain = (int(lut[140]) - int(lut[116])) / 24
    assert gain == pytest.approx(1.66, abs=0.05)
    gains = [(int(degrade.contrast_lut(s)[140]) - int(degrade.contrast_lut(s)[116])) / 24
             for s in degrade.LEVELS["contrast"]]
    assert gains == sorted(gains)
    with pytest.raises(ValueError):
        degrade.contrast(frame(), 1.5)


# ---------------------------------------------------------------- the study script
def test_labels_conditions_and_test_slice_guard():
    rb = _script()
    assert rb.conditions()[0] == ("clean", None)
    assert len(rb.conditions()) == 1 + sum(map(len, degrade.LEVELS.values()))
    assert [rb.label("downscale", 4), rb.label("exposure", -0.5), rb.label("jpeg", None)] == \
        ["1/4", "-0.5 EV", "clean"]
    with pytest.raises(SystemExit, match="test"):
        rb.guard("real_test", Path("splits/real_test.jsonl"))
    with pytest.raises(SystemExit, match="test"):
        rb.guard("dev", Path("splits/my_test_copy.jsonl"))
    rb.guard("real_dev", Path("splits/real_dev.jsonl"))


def fake_results(rb, kinds=("jpeg", "exposure")) -> dict:
    """results.json for 5 runs, one set of 4 Log + 2 not-Log clips; seed r gets r answers wrong under jpeg q30."""
    gold = ["sony_slog3", "arri_logc3", "sony_slog3", "red_log3g10", "not_log", "not_log"]
    items = [{"item_id": f"c{i}", "gold": g, "accept": [g]} for i, g in enumerate(gold)]
    runs = ["camera_both", "camera_both_s1", "camera_both_s2", "camera_both_s3", "camera_both_s4"]
    right = [[g, "not_log" if g != "not_log" else "sony_slog3"] for g in gold]
    preds = {}
    for kind, level in rb.conditions(kinds):
        preds[rb.cond_key(kind, level)] = {}
        for k, r in enumerate(runs):
            p = [list(x) for x in right]
            if (kind, level) == ("jpeg", 30):
                for i in range(min(k, 4)):
                    p[i] = ["not_log", p[i][0]]
            preds[rb.cond_key(kind, level)][r] = {"real_dev": p}
    return {"meta": {"runs": runs, "seeds": [0, 1, 2, 3, 4], "device": "cpu", "bf16": True, "seed": 0,
                     "levels": {k: list(degrade.LEVELS[k]) for k in kinds},
                     "sets": {"real_dev": {"annotations": "real_dev.jsonl", "clips": 6, "frames": 18,
                                           "exposure_unchanged_clips": 0}},
                     "clean_agreement_with_recorded": {r: {"real_dev": [6, 6]} for r in runs}, "minutes": 0.1},
            "items": {"real_dev": items}, "preds": preds}


def test_analyse_render_and_check(tmp_path):
    rb = _script()
    res = fake_results(rb)
    st = rb.analyse(res)
    d = st["sets"]["real_dev"]
    assert (d["n_log"], d["n_not_log"]) == (4, 2)
    jpeg = {r["level"]: r for r in d["kinds"]["jpeg"]}
    assert list(jpeg) == ["clean", "90", "70", "50", "30"]
    assert jpeg["clean"]["acc"]["mean"] == 1 and jpeg["clean"]["changed"]["mean"] == 0
    want = 1 - np.array([0, 1, 2, 3, 4]) / 4
    assert jpeg["30"]["acc"]["values"] == pytest.approx(list(want))
    assert jpeg["30"]["acc"]["sd"] == pytest.approx(want.std(ddof=1))
    assert jpeg["30"]["said_not_log"]["mean"] == pytest.approx(0.5)
    assert jpeg["30"]["changed"]["values"] == pytest.approx([0, 1 / 6, 2 / 6, 3 / 6, 4 / 6])
    assert jpeg["30"]["not_log_recall"]["mean"] == 1
    text = rb.render(st)
    assert "| JPEG re-save | q30 | 0.500 ± 0.395 | 1.000 ± 0.000 | 0.500 ± 0.395 |" in text
    assert "30 of 30 clip answers identical" in text and "| none | clean | 1.000 ± 0.000 |" in text

    results = tmp_path / "results.json"
    results.write_text(json.dumps(res))
    table, stats, figs = tmp_path / "t.md", tmp_path / "s.json", tmp_path / "f"
    args = ["report", "--results", str(results), "--table", str(table), "--stats", str(stats), "--figures", str(figs)]
    assert rb.main(args + ["--check"]) == 1
    pytest.importorskip("matplotlib")
    assert rb.main(args) == 0 and rb.main(args + ["--check"]) == 0
    assert {p.name for p in figs.iterdir()} == {"robustness.png", "robustness.svg"}
    table.write_text(table.read_text() + "drift")
    assert rb.main(args + ["--check"]) == 1


def test_report_refuses_results_computed_on_the_test_slice(tmp_path):
    rb = _script()
    res = fake_results(rb)
    res["meta"]["sets"]["real_dev"]["annotations"] = "real_test.jsonl"
    (tmp_path / "r.json").write_text(json.dumps(res))
    with pytest.raises(SystemExit, match="test"):
        rb.main(["report", "--results", str(tmp_path / "r.json"), "--table", str(tmp_path / "t.md"),
                 "--stats", str(tmp_path / "s.json")])


def test_evaluate_end_to_end_on_cpu_reproduces_recorded_clean_answers(tmp_path, tiny_ckpt):
    """Five copies of a random histogram-only checkpoint on a 3-clip set: every condition runs, the clean answers
    equal camlog.train.predict_items (the recorded path), and an existing output is never overwritten."""
    import torch

    from camlog.model import load_checkpoint
    from camlog.train import predict_items

    rb = _script()
    data = tmp_path / "data"
    (data / "frames").mkdir(parents=True)
    rng = np.random.default_rng(0)
    items = []
    for i, gold in enumerate(["sony_slog3", "not_log", "undetermined"]):
        paths = []
        for j in range(2 if i == 0 else 1):
            p = f"frames/c{i}_{j}.png"
            cv2.imwrite(str(data / p), rng.integers(0, 256, (90, 160, 3), dtype=np.uint8))
            paths.append(p)
        items.append({"item_id": f"c{i}__curve", "clip_id": f"c{i}", "task": "curve",
                      "input": {"image_webp": paths[0], "frames_webp": paths}, "gold": {"primary": gold}})
    ann = tmp_path / "toy_dev.jsonl"
    ann.write_text("".join(json.dumps(it) + "\n" for it in items))
    runs = tmp_path / "runs"
    for r in rb.ss.RUNS:
        (runs / "model" / r).mkdir(parents=True)
        shutil.copy(tiny_ckpt, runs / "model" / r / "ckpt.pt")
    net, _ = load_checkpoint(tiny_ckpt)
    recorded = predict_items(net, str(ann), str(data), "cpu", bf16=True)
    (runs / "model" / "camera_both" / "preds_toy.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recorded))
    kinds = ["noise", "exposure"]                       # one seeded and one curve-dependent sweep keep it fast
    out = tmp_path / "out" / "results.json"
    args = ["evaluate", "--runs", str(runs), "--data-root", str(data), "--sets", f"toy={ann}", "--device", "cpu",
            "--workers", "2", "--out", str(out), "--kinds", *kinds]
    threads = torch.get_num_threads()
    torch.set_num_threads(2)                 # tiny tensors: a many-core thread pool only adds overhead
    try:
        assert rb.main(args) == 0
    finally:
        torch.set_num_threads(threads)
    res = json.loads(out.read_text())
    assert set(res["preds"]) == {rb.cond_key(k, v) for k, v in rb.conditions(tuple(kinds))}
    assert [p[0] for p in res["preds"]["clean"]["camera_both"]["toy"]] == [r["pred"] for r in recorded]
    assert res["meta"]["clean_agreement_with_recorded"]["camera_both"]["toy"] == [3, 3]
    assert res["meta"]["sets"]["toy"]["exposure_unchanged_clips"] == 1
    with pytest.raises(SystemExit, match="exists"):
        rb.main(args)
