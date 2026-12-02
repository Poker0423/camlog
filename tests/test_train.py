"""camlog.train on the CPU: batch sampling, evaluation helpers and a two-step end-to-end run on random crops."""
import json

import cv2
import numpy as np
import pytest
import torch

from camlog import train
from camlog.model import Net, load_checkpoint
from camlog.synth.render import CLASSES, LOG_CLASSES


def random_crops(n: int, h: int = 24, w: int = 40, seed: int = 0) -> np.ndarray:
    """Scene-linear RGB crops (N, H, W, 3) float16 with a log-average near 18 % grey, like data_train/crops."""
    rng = np.random.default_rng(seed)
    return (0.18 * np.exp(rng.normal(0, 1, (n, h, w, 3)))).astype(np.float16)


def test_batch_samples_distinct_crops_channels_first():
    crops = random_crops(10)
    x = train.batch(crops, 4, np.random.default_rng(0), "cpu")
    assert x.shape == (4, 3, 24, 40) and x.dtype == torch.float32
    pool = {torch.from_numpy(c.astype(np.float32)).permute(2, 0, 1).numpy().tobytes() for c in crops}
    pool |= {torch.from_numpy(c[:, ::-1].astype(np.float32).copy()).permute(2, 0, 1).numpy().tobytes() for c in crops}
    assert all(xi.numpy().tobytes() in pool for xi in x)                       # each is a crop or its mirror
    again = train.batch(crops, 4, np.random.default_rng(0), "cpu")
    assert torch.equal(x, again)


def row(gold: str, pred: str, top2: list[str] | None = None) -> dict:
    return {"gold": gold, "accept": [gold], "pred": pred, "top2": top2 or [pred, "not_log"]}


def test_summarise_counts_log_accuracy_and_not_log_detection():
    rows = [row("sony_slog3", "sony_slog3"), row("sony_slog3", "arri_logc3", ["arri_logc3", "sony_slog3"]),
            row("arri_logc3", "not_log"), row("not_log", "not_log"), row("not_log", "sony_slog3"),
            row("dji_dlogm", "dji_dlog")]                                         # no class: not scored
    s = train.summarise(rows)
    assert s["n_log"] == 3 and s["n_not_log"] == 2
    assert s["acc"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["top2"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["macro_acc"] == pytest.approx((0.5 + 0.0) / 2, abs=1e-4)
    assert s["per_class"] == {"arri_logc3": "0/1", "sony_slog3": "1/2"}
    assert s["said_not_log"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["not_log_detected"] == 0.5
    assert train.summarise([]) == {"n_log": 0, "n_not_log": 0}


def test_eval_synth_scores_every_class():
    torch.manual_seed(0)
    net = Net(len(CLASSES), "hist").eval()
    out = train.eval_synth(net, random_crops(3), "formula", "cpu")
    assert set(out["per_class"]) == set(CLASSES)
    assert 0 <= out["acc"] <= 1
    assert out == train.eval_synth(net, random_crops(3), "formula", "cpu")    # fixed render seed


@pytest.fixture()
def tiny_benchmark(tmp_path):
    """Two clips in the benchmark layout: annotations + 8-bit webp frames under a data root."""
    root = tmp_path / "data"
    items = []
    for k, gold in enumerate(["sony_slog3", "not_log"]):
        rel = [f"frames/real/C{k}/p{q}.webp" for q in (25, 50, 75)]
        for r in rel:
            (root / r).parent.mkdir(parents=True, exist_ok=True)
            img = np.random.default_rng(k).integers(20, 200, (36, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(root / r), img)
        items.append({"item_id": f"C{k}__curve", "clip_id": f"C{k}", "task": "curve",
                      "input": {"image_webp": rel[1], "frames_webp": rel, "frame_positions": ["p25", "p50", "p75"]},
                      "gold": {"primary": gold, "accept": [gold]}, "meta": {"source_class": "R-main"}})
        items.append({**items[-1], "item_id": f"C{k}__camera", "task": "camera"})          # skipped
    ann = tmp_path / "ann.jsonl"
    ann.write_text("".join(json.dumps(i) + "\n" for i in items))
    return ann, root


def test_predict_items_gives_one_row_per_curve_clip(tiny_benchmark):
    ann, root = tiny_benchmark
    torch.manual_seed(0)
    rows = train.predict_items(Net(len(CLASSES), "hist").eval(), str(ann), str(root), "cpu")
    assert [r["item_id"] for r in rows] == ["C0__curve", "C1__curve"]
    for r in rows:
        assert sum(r["probs"].values()) == pytest.approx(1, abs=1e-3)
        assert r["pred"] == r["top2"][0] == max(r["probs"], key=r["probs"].get)
        assert r["source_class"] == "R-main"


def test_main_trains_two_cpu_steps_saves_a_checkpoint_and_evaluates(tmp_path, tiny_benchmark):
    ann, root = tiny_benchmark
    crops = tmp_path / "crops"
    crops.mkdir()
    np.save(crops / "train.npy", random_crops(8))
    np.save(crops / "val.npy", random_crops(2, seed=1))
    out = tmp_path / "run"
    args = ["--crops", str(crops), "--out", str(out), "--arm", "formula", "--branches", "hist", "--device", "cpu",
            "--eval", f"real_dev={ann}", "--data-root", str(root)]
    assert train.main(args + ["--steps", "2", "--batch", "4"]) == 0

    m = json.loads((out / "metrics.json").read_text())
    assert m["classes"] == CLASSES and set(m["synth_val"]) == {"formula", "exposure", "camera"}
    assert m["curve"][-1]["step"] == 2 and "val_acc" in m["curve"][-1]
    # the logged loss averages the 2 steps of this partial window (an untrained net: about ln 15), not 2 / 500
    assert m["curve"][-1]["loss"] > 1.0
    assert m["real_dev"]["n_log"] == 1 and m["real_dev"]["n_not_log"] == 1
    assert len((out / "preds_real_dev.jsonl").read_text().splitlines()) == 2
    net, classes = load_checkpoint(out / "ckpt.pt")
    assert classes == CLASSES and net.branches == "hist"

    (out / "metrics.json").unlink()
    assert train.main(args + ["--eval-only"]) == 0                              # reloads the checkpoint
    assert json.loads((out / "metrics.json").read_text())["curve"] == []

    # With a recorded metrics.json, re-evaluating keeps how the model was trained and the sets it does not re-run.
    # The network shape comes from the checkpoint, so a mismatching --branches default does not break loading.
    m["synth_scene"] = {"n_log": 7}
    (out / "metrics.json").write_text(json.dumps(m))
    assert train.main(args + ["--eval-only", "--branches", "both", "--seed", "5"]) == 0
    m2 = json.loads((out / "metrics.json").read_text())
    assert m2["args"] == m["args"] and m2["curve"] == m["curve"] and m2["synth_scene"] == {"n_log": 7}
    assert m2["eval_args"]["eval_only"] is True and m2["eval_args"]["seed"] == 5
    assert m2["real_dev"]["n_log"] == 1
    assert LOG_CLASSES[0] in m["synth_val"]["formula"]["per_class"]


def test_crop_subset_is_by_panorama_deterministic_and_nested():
    sources = [f"pano{k // 3}" for k in range(60)]                               # 20 panoramas x 3 crops
    quarter, half = train.crop_subset(sources, 0.25), train.crop_subset(sources, 0.5)
    assert len({sources[i] for i in quarter}) == 5 and len({sources[i] for i in half}) == 10
    assert len(quarter) == 15 and len(half) == 30                                # whole panoramas only
    assert set(quarter) <= set(half)                                             # nested
    assert np.array_equal(quarter, train.crop_subset(list(sources), 0.25))      # no hidden randomness
    assert np.array_equal(train.crop_subset(sources, 1.0), np.arange(60))
    assert len(train.crop_subset(sources, 0.001)) == 3                          # at least one panorama
    with pytest.raises(ValueError):
        train.crop_subset(sources, 0)


def test_main_crop_fraction_trains_on_the_subset_and_records_it(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    np.save(crops / "train.npy", random_crops(8))
    np.save(crops / "val.npy", random_crops(2, seed=1))
    (crops / "train_sources.json").write_text(json.dumps([f"p{k // 2}" for k in range(8)]))
    out = tmp_path / "run"
    args = ["--crops", str(crops), "--out", str(out), "--arm", "formula", "--branches", "hist", "--device", "cpu",
            "--steps", "1", "--batch", "4", "--crop-fraction", "0.5"]
    assert train.main(args) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["args"]["crop_fraction"] == 0.5
    assert m["crop_subset"] == {"n_crops": 4, "n_panoramas": 2, "of_crops": 8, "of_panoramas": 4}

    (crops / "train_sources.json").write_text(json.dumps(["p0"] * 7))
    with pytest.raises(SystemExit):
        train.main(args)
