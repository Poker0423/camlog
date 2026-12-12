"""The `camlog` CLI, run in-process on tiny synthetic frames with a randomly initialised checkpoint (CPU only)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from camlog import cli
from camlog.model import Net, load_frame
from camlog.synth import render

H, W = 72, 128


@pytest.fixture(scope="module")
def clip_u8() -> np.ndarray:
    """Three S-Log3 renders of a random textured scene, [3, H, W, 3] uint8 RGB (formula arm, no noise)."""
    g = torch.Generator().manual_seed(0)
    tex = torch.nn.functional.avg_pool2d(torch.randn(3, 1, H, W, generator=g), 9, 1, 4) * 6
    lin = 0.18 * torch.pow(2.0, tex.repeat(1, 3, 1, 1) + 0.2 * torch.randn(3, 3, 1, 1, generator=g))
    cls = torch.full((3,), render.CLASSES.index("sony_slog3"))
    q = render.Renderer("cpu", "formula")(lin, cls, g)
    return q.permute(0, 2, 3, 1).numpy().astype(np.uint8)


def _write(path: Path, rgb: np.ndarray) -> str:
    assert cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))
    return str(path)


@pytest.fixture()
def frames(tmp_path, clip_u8) -> list[str]:
    return [_write(tmp_path / f"f{i}.png", f) for i, f in enumerate(clip_u8)]


def _ckpt(path: Path, seed: int, classes: list[str] | None = None) -> str:
    """A tiny untrained checkpoint in camlog.train's format (histogram branch only, to stay small)."""
    classes = classes or render.CLASSES
    torch.manual_seed(seed)
    net = Net(len(classes), "hist")
    torch.save({"model": net.state_dict(), "classes": classes, "branches": "hist", "arm": "camera", "steps": 0},
               path)
    return str(path)


@pytest.fixture()
def ckpt(tmp_path) -> str:
    return _ckpt(tmp_path / "a.pt", 0)


def run(capsys, *argv: str) -> tuple[int, str, str]:
    rc = cli.main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


def run_json(capsys, *argv: str) -> dict:
    rc, out, err = run(capsys, *argv, "--json")
    assert rc == 0, err
    return json.loads(out)


# ---------------------------------------------------------------- predict


def test_predict_json_schema(capsys, frames, ckpt):
    r = run_json(capsys, "predict", *frames, "--ckpt", ckpt, "--top", "4", "--abstain-threshold", "none")
    assert set(r) == {"prediction", "top_class", "confidence", "abstained", "abstain_threshold", "threshold_source",
                      "frames", "checkpoints", "top", "probs", "formula_check"}
    assert r["frames"] == frames and r["checkpoints"] == [ckpt]
    assert list(r["probs"]) == render.CLASSES and sum(r["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert r["abstained"] is False and r["abstain_threshold"] is None
    assert r["prediction"] == r["top_class"] == r["top"][0]["curve"]
    assert r["confidence"] == pytest.approx(max(r["probs"].values()), abs=1e-4)
    assert len(r["top"]) == 4 and [t["p"] for t in r["top"]] == sorted((t["p"] for t in r["top"]), reverse=True)
    for t in r["top"]:
        assert set(t) == {"curve", "vendor", "label", "p", "per_frame", "ruled_out_frames"}
        assert len(t["per_frame"]) == 3
        assert t["ruled_out_frames"] is None if t["curve"] == "not_log" else 0 <= t["ruled_out_frames"] <= 3
    fc = r["formula_check"]
    assert fc["n_frames"] == 3 and len(fc["per_frame_ruled_out"]) == 3
    assert all(1 <= n <= 3 for n in fc["ruled_out"].values())
    assert "sony_slog3" not in fc["ruled_out"]            # the true curve is never physically ruled out


def test_predict_table(capsys, frames, ckpt):
    rc, out, _ = run(capsys, "predict", *frames, "--ckpt", ckpt, "--top", "3", "--abstain-threshold", "none")
    assert rc == 0
    assert "3 frame(s), specialist ensemble of 1 checkpoint(s)" in out
    assert "Prediction: " in out and "formula check" in out
    table = out.split("formula check", 1)[1].splitlines()[1:]
    rows = [ln for ln in table if ln[:1].isdigit()]
    assert [ln.split()[0] for ln in rows] == ["1", "2", "3"]


def test_no_check_skips_formula(capsys, frames, ckpt):
    r = run_json(capsys, "predict", *frames, "--ckpt", ckpt, "--no-check")
    assert r["formula_check"] is None and all(t["ruled_out_frames"] is None for t in r["top"])


def test_explicit_abstain_threshold(capsys, frames, ckpt):
    r = run_json(capsys, "predict", *frames, "--ckpt", ckpt, "--abstain-threshold", "1")
    assert r["abstained"] and r["prediction"] == "undetermined" and r["top_class"] != "undetermined"
    assert r["threshold_source"] == "--abstain-threshold"
    rc, out, _ = run(capsys, "predict", *frames, "--ckpt", ckpt, "--abstain-threshold", "1", "--no-check")
    assert "Prediction: undetermined" in out
    assert not run_json(capsys, "predict", *frames, "--ckpt", ckpt, "--abstain-threshold", "0")["abstained"]


def _weights_meta(tmp_path: Path, ckpts: list[str], threshold: float) -> Path:
    """A weights.json whose calibrated ensemble is exactly ``ckpts``."""
    meta = tmp_path / "weights.json"
    meta.write_text(json.dumps({"abstain": {
        "threshold": threshold, "target_dev_coverage": 0.8, "runs": [Path(c).stem for c in ckpts],
        "checkpoints_sha256": sorted(cli.sha256_file(Path(c)) for c in ckpts)}}))
    return meta


def test_auto_threshold_applies_to_the_calibrated_ensemble_only(capsys, monkeypatch, tmp_path, frames, ckpt):
    other = _ckpt(tmp_path / "b.pt", 1)
    monkeypatch.setattr(cli, "WEIGHTS_META", _weights_meta(tmp_path, [ckpt, other], 0.999))
    r = run_json(capsys, "predict", *frames, "--ckpt", other, ckpt, "--no-check")     # order does not matter
    assert r["abstain_threshold"] == 0.999 and r["abstained"] and r["prediction"] == "undetermined"
    assert "weights.json" in r["threshold_source"] and "2-checkpoint ensemble (a, b)" in r["threshold_source"]
    # one member alone, or a different set, is not what the threshold was calibrated for: never abstain, say why
    for ckpts in ([ckpt], [ckpt, _ckpt(tmp_path / "c.pt", 2)]):
        r = run_json(capsys, "predict", *frames, "--ckpt", *ckpts, "--no-check")
        assert r["abstain_threshold"] is None and not r["abstained"] and r["prediction"] == r["top_class"]
        assert "never abstains" in r["threshold_source"] and "fetch-weights --all" in r["threshold_source"]
    rc, out, _ = run(capsys, "predict", *frames, "--ckpt", ckpt, "--no-check")
    assert rc == 0 and "Abstention off: auto: never abstains" in out
    # an explicit threshold still applies to any checkpoint set
    assert run_json(capsys, "predict", *frames, "--ckpt", ckpt, "--abstain-threshold", "1")["abstained"]


def test_auto_threshold_without_or_with_a_broken_weights_file(tmp_path, ckpt):
    t, why = cli.default_abstain_threshold([Path(ckpt)], tmp_path / "missing.json")
    assert t is None and "never abstains" in why
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"abstain": {"threshold": 0.5}}))
    with pytest.raises(cli.CLIError, match="malformed"):
        cli.default_abstain_threshold([Path(ckpt)], bad)


def test_shipped_weights_meta_matches_pins_and_selective_report():
    """camlog/weights.json is keyed by the published checkpoints and carries the recorded dev threshold."""
    ab = json.loads(cli.WEIGHTS_META.read_text())["abstain"]
    assert ab["checkpoints_sha256"] == sorted(cli.WEIGHTS_SHA256.values())
    expected = json.loads((Path(__file__).parent / "expected" / "specialist_dev.json").read_text())["checkpoints"]
    assert set(cli.WEIGHTS_SHA256.values()) == set(expected)
    assert [Path(n).stem for n in cli.WEIGHTS_SHA256] == ab["runs"] == [expected[h]["run"]
                                                                        for h in cli.WEIGHTS_SHA256.values()]
    report = Path(cli.__file__).resolve().parents[1] / "docs" / "stats" / "selective_test.json"
    if not report.is_file():
        pytest.skip("docs/stats/selective_test.json not present (installed wheel)")
    doc = json.loads(report.read_text())
    assert ab["threshold"] == doc["selective"][ab["score"]][str(ab["target_dev_coverage"])]["threshold"]
    assert ab["runs"] == doc["runs"] and 0.0 < ab["threshold"] < 1.0


def test_seed_ensemble_is_mean_of_members(capsys, tmp_path, frames, ckpt):
    other = _ckpt(tmp_path / "b.pt", 1)
    args = ("predict", *frames, "--no-check", "--abstain-threshold", "none", "--top", "15")
    a = run_json(capsys, *args, "--ckpt", ckpt)["probs"]
    b = run_json(capsys, *args, "--ckpt", other)["probs"]
    ens = run_json(capsys, *args, "--ckpt", ckpt, other)
    assert len(ens["checkpoints"]) == 2
    for c in render.CLASSES:
        assert ens["probs"][c] == pytest.approx((a[c] + b[c]) / 2, abs=2e-4)


def test_model_input_matches_training_loader(frames, clip_u8):
    assert np.array_equal(cli.model_input(clip_u8[0]), load_frame(frames[0]))


def test_16bit_tiff_matches_8bit(capsys, tmp_path, frames, clip_u8, ckpt):
    """16-bit frames are reduced by dropping the low byte, so noise there cannot change the prediction."""
    rng = np.random.default_rng(0)
    tifs = [_write(tmp_path / f"f{i}.tif", f.astype(np.uint16) * 256 + rng.integers(0, 256, f.shape, np.uint16))
            for i, f in enumerate(clip_u8)]
    assert cv2.imread(tifs[0], cv2.IMREAD_UNCHANGED).dtype == np.uint16
    args = ("--ckpt", ckpt, "--abstain-threshold", "none")
    r16 = run_json(capsys, "predict", *tifs, *args)
    r8 = run_json(capsys, "predict", *frames, *args, "--no-check")
    assert r16["probs"] == r8["probs"]
    assert r16["formula_check"]["n_frames"] == 3


def test_jpeg_webp_grey_and_float_inputs(capsys, tmp_path, clip_u8, ckpt):
    paths = [_write(tmp_path / "a.jpg", clip_u8[0]), _write(tmp_path / "b.webp", clip_u8[1])]
    grey = tmp_path / "c.png"
    cv2.imwrite(str(grey), clip_u8[2][..., 1])
    flt = _write(tmp_path / "d.tif", clip_u8[2].astype(np.float32) / 255.0)     # float TIFF, 0..1
    assert cv2.imread(flt, cv2.IMREAD_UNCHANGED).dtype == np.float32
    r = run_json(capsys, "predict", *paths, str(grey), flt, "--ckpt", ckpt)
    assert len(r["frames"]) == 4 and r["formula_check"]["n_frames"] == 4


def test_video_input_samples_three_frames(capsys, tmp_path, clip_u8, ckpt):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (W, H))
    assert vw.isOpened()
    for i in range(24):
        vw.write(np.ascontiguousarray(clip_u8[i * 3 // 24][..., ::-1]))
    vw.release()
    r = run_json(capsys, "predict", str(path), "--ckpt", ckpt)
    assert r["frames"] == [f"{path}@25%", f"{path}@50%", f"{path}@75%"]
    assert r["formula_check"]["n_frames"] == 3 and len(r["top"][0]["per_frame"]) == 3


# ---------------------------------------------------------------- errors and checkpoint resolution


def test_missing_frame(capsys, ckpt):
    rc, _, err = run(capsys, "predict", "nope.png", "--ckpt", ckpt)
    assert rc == 2 and "nope.png: no such file" in err


def test_unreadable_frame(capsys, tmp_path, ckpt):
    bad = tmp_path / "notes.png"
    bad.write_text("not an image")
    rc, _, err = run(capsys, "predict", str(bad), "--ckpt", ckpt)
    assert rc == 2 and "not a readable image" in err


def test_no_checkpoint_explains_how_to_get_one(capsys, monkeypatch, tmp_path, frames):
    monkeypatch.delenv(cli.CKPT_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    rc, _, err = run(capsys, "predict", *frames)
    assert rc == 2
    assert "--ckpt" in err and cli.CKPT_ENV in err and str(tmp_path / "cache" / "camlog" / "camera_both.pt") in err
    assert "--formula-only" in err and "camlog fetch-weights" in err


def test_formula_only_needs_no_checkpoint(capsys, monkeypatch, tmp_path, frames):
    monkeypatch.delenv(cli.CKPT_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))           # nothing cached either
    r = run_json(capsys, "predict", *frames, "--formula-only")
    assert set(r) == {"mode", "prediction", "frames", "checkpoints", "not_excluded", "formula_check"}
    assert r["mode"] == "formula_only" and r["prediction"] == cli.UNDETERMINED and r["checkpoints"] == []
    fc = r["formula_check"]
    assert fc["n_frames"] == 3 and "sony_slog3" in r["not_excluded"]        # the true curve is never ruled out
    from camlog.measure import CURVE_IDS
    assert not set(r["not_excluded"]) & set(fc["ruled_out"])                 # every curve in exactly one list
    assert set(r["not_excluded"]) | set(fc["ruled_out"]) == set(CURVE_IDS)
    rc, out, _ = run(capsys, "predict", *frames, "--formula-only")
    assert rc == 0 and "formula check only" in out and "Not excluded" in out and "sony_slog3" in out


@pytest.mark.parametrize("extra", [["--ckpt", "x.pt"], ["--no-check"]])
def test_formula_only_rejects_contradictory_flags(capsys, frames, extra):
    rc, _, err = run(capsys, "predict", *frames, "--formula-only", *extra)
    assert rc == 2 and "--formula-only" in err


def test_checkpoint_from_env_and_cache(capsys, monkeypatch, tmp_path, frames, ckpt):
    monkeypatch.setenv(cli.CKPT_ENV, ckpt)
    assert run_json(capsys, "predict", *frames, "--no-check")["checkpoints"] == [ckpt]
    monkeypatch.delenv(cli.CKPT_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "camlog").mkdir()
    cached = _ckpt(tmp_path / "camlog" / "camera_both.pt", 0)
    assert run_json(capsys, "predict", *frames, "--no-check")["checkpoints"] == [cached]
    monkeypatch.setenv(cli.CKPT_ENV, str(tmp_path / "missing.pt"))
    rc, _, err = run(capsys, "predict", *frames)
    assert rc == 2 and "checkpoint not found ($CAMLOG_CKPT)" in err


def test_bad_or_mismatched_checkpoints(capsys, tmp_path, frames, ckpt):
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"\x00" * 64)
    rc, _, err = run(capsys, "predict", *frames, "--ckpt", str(junk))
    assert rc == 2 and "not a camlog specialist checkpoint" in err
    other = _ckpt(tmp_path / "c.pt", 0, classes=render.CLASSES[:5])
    rc, _, err = run(capsys, "predict", *frames, "--ckpt", ckpt, other, "--no-check")
    assert rc == 2 and "classes differ" in err


@pytest.mark.parametrize("value", ["1.5", "high"])
def test_bad_threshold_is_an_argparse_error(capsys, frames, ckpt, value):
    with pytest.raises(SystemExit) as ex:
        cli.main(["predict", *frames, "--ckpt", ckpt, "--abstain-threshold", value])
    assert ex.value.code == 2 and "--abstain-threshold" in capsys.readouterr().err


# ---------------------------------------------------------------- curves and aliases


def test_curves(capsys):
    rows = run_json(capsys, "curves")
    by = {r["curve"]: r for r in rows}
    assert "not_log" not in by and "undetermined" not in by
    assert (by["sony_slog3"]["vendor"], by["sony_slog3"]["black"], by["sony_slog3"]["grey18"],
            by["sony_slog3"]["white90"]) == ("Sony", 95, 420, 598)            # S-Log3 white paper values
    rc, out, _ = run(capsys, "curves")
    assert rc == 0 and "grey18" in out and "Blackmagic Design" in out


@pytest.mark.parametrize("command,flag", [("train", "--crops"), ("analyse", "--agent"), ("agent", "--arm")])
def test_aliases_forward_to_module_clis(capsys, command, flag):
    with pytest.raises(SystemExit) as ex:
        cli.main([command, "--help"])
    assert ex.value.code == 0 and flag in capsys.readouterr().out


def test_top_level_help_lists_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for c in ("predict", "curves", "agent", "analyse", "train"):
        assert c in out


# ---------------------------------------------------------------- input errors found in review round 2
def test_tiny_frame_and_directory_are_user_errors(capsys, tmp_path, clip_u8):
    tiny = _write(tmp_path / "tiny.png", clip_u8[0][:16, :16])
    rc, _, err = run(capsys, "predict", tiny, "--formula-only")
    assert rc == 2 and "too small" in err and "Traceback" not in err
    rc, _, err = run(capsys, "predict", str(tmp_path), "--formula-only")
    assert rc == 2 and "is a directory" in err


def test_smallest_accepted_frame_runs_the_formula_check(capsys, tmp_path, clip_u8):
    f = _write(tmp_path / "small.png", clip_u8[0][:cli.MIN_SIDE, :cli.MIN_SIDE])
    assert run_json(capsys, "predict", f, "--formula-only")["prediction"] == "undetermined"


def test_module_alias_without_its_extra_is_a_user_error(capsys, monkeypatch):
    import importlib

    real = importlib.import_module

    def fake(name, *args):
        if name == "camlog.train":
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", fake)
    rc, _, err = run(capsys, "train", "--help")
    assert rc == 2 and "torch" in err and "'.[model]'" in err


# ---------------------------------------------------------------- fetch-weights (download mocked, no network)

PAYLOADS = {"camera_both.pt": b"seed zero" * 1000, "camera_both_s1.pt": b"seed one", "camera_both_s2.pt": b"two"}


@pytest.fixture()
def fake_release(monkeypatch, tmp_path):
    """Pin the hashes of small fake payloads and serve them from a mocked urlopen; returns the requested URLs."""
    import hashlib
    import io
    import urllib.request

    monkeypatch.setattr(cli, "WEIGHTS_SHA256", {n: hashlib.sha256(b).hexdigest() for n, b in PAYLOADS.items()})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    served: dict[str, bytes] = dict(PAYLOADS)
    urls: list[str] = []

    def urlopen(url, timeout=None):
        urls.append(url)
        assert url.startswith(cli.WEIGHTS_URL) and timeout
        return io.BytesIO(served[url.removeprefix(cli.WEIGHTS_URL)])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return urls, served


def test_weights_url_and_pins():
    assert cli.WEIGHTS_URL == "https://github.com/Poker0423/camlog/releases/download/v0.1.0/"
    assert list(cli.WEIGHTS_SHA256) == ["camera_both.pt", "camera_both_s1.pt", "camera_both_s2.pt"]
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in cli.WEIGHTS_SHA256.values())


def test_fetch_weights_downloads_seed0_into_the_cache(capsys, fake_release):
    urls, _ = fake_release
    rc, out, _ = run(capsys, "fetch-weights")
    assert rc == 0 and urls == [cli.WEIGHTS_URL + "camera_both.pt"]
    target = cli.cache_dir() / "camera_both.pt"
    assert target.read_bytes() == PAYLOADS["camera_both.pt"] and "sha256 ok" in out
    assert [p.name for p in target.parent.iterdir()] == ["camera_both.pt"]          # no temporary file left
    assert cli.resolve_checkpoints(None) == [target]


def test_fetch_weights_all_and_already_present(capsys, fake_release):
    urls, _ = fake_release
    cli.cache_dir().mkdir(parents=True)
    (cli.cache_dir() / "camera_both.pt").write_bytes(PAYLOADS["camera_both.pt"])       # already there, right hash
    (cli.cache_dir() / "camera_both_s1.pt").write_bytes(b"stale")                       # there, wrong hash
    rc, out, _ = run(capsys, "fetch-weights", "--all")
    assert rc == 0 and urls == [cli.WEIGHTS_URL + n for n in ("camera_both_s1.pt", "camera_both_s2.pt")]
    assert "already present" in out and "downloading it again" in out
    for n, b in PAYLOADS.items():
        assert (cli.cache_dir() / n).read_bytes() == b
    # with all three seeds cached, predict's default is the 3-seed ensemble
    assert cli.resolve_checkpoints(None) == [cli.cache_dir() / n for n in PAYLOADS]
    urls.clear()
    assert run(capsys, "fetch-weights", "--all")[0] == 0 and urls == []                 # nothing to do the 2nd time


def test_fetch_weights_hash_mismatch_deletes_the_download(capsys, fake_release):
    _, served = fake_release
    served["camera_both.pt"] = b"tampered"
    rc, _, err = run(capsys, "fetch-weights")
    assert rc == 2 and "sha256 mismatch" in err and "deleted" in err
    assert not cli.cache_dir().exists() or list(cli.cache_dir().iterdir()) == []


def test_fetch_weights_offline_is_a_clear_error(capsys, monkeypatch, fake_release, tmp_path):
    import urllib.error
    import urllib.request

    def offline(url, timeout=None):
        raise urllib.error.URLError("[Errno -3] Temporary failure in name resolution")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    rc, _, err = run(capsys, "fetch-weights", "--dest", str(tmp_path / "w"))
    assert rc == 2 and "could not download" in err and "offline" in err and "name resolution" in err
    assert cli.WEIGHTS_SHA256["camera_both.pt"] in err and "Traceback" not in err
    assert list((tmp_path / "w").iterdir()) == []


def test_fetch_weights_custom_dest_prints_how_to_use_it(capsys, fake_release, tmp_path):
    rc, out, _ = run(capsys, "fetch-weights", "--dest", str(tmp_path / "w"))
    assert rc == 0 and (tmp_path / "w" / "camera_both.pt").is_file()
    assert f"--ckpt {tmp_path / 'w' / 'camera_both.pt'}" in out
