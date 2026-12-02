"""scripts/v2_dev.py (specialist v2 selection on the dev slice) on a tiny synthetic runs directory."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("v2_dev", ROOT / "scripts" / "v2_dev.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_dev"] = mod
    spec.loader.exec_module(mod)
    return mod


v2 = _script()
ITEMS = [{"item_id": f"d{i}", "gold": "sony_slog3", "accept": ["sony_slog3"]} for i in range(4)]
ITEMS.append({"item_id": "n0", "gold": "not_log", "accept": ["not_log"]})


def summary(acc: float, nl: float = 1.0) -> dict:
    return {"n_log": 4, "n_not_log": 1, "acc": acc, "macro_acc": acc, "said_not_log": 0.0,
            "not_log_detected": nl, "per_class": {"sony_slog3": f"{round(acc * 4)}/4"}}


def write_run(runs: Path, name: str, dev: float, synth: float, reenc: float, nl: float = 1.0, **args) -> None:
    d = runs / "model" / name
    d.mkdir(parents=True)
    m = {"args": {"seed": 0, "steps": 20000, **args}, "synth_val": {"camera": {"acc": 0.4}},
         "real_dev": summary(dev, nl), "synth_scene": summary(synth), "reencode": summary(reenc),
         "real_chart": summary(0.5),
         "real_test": "never read"}                     # a v1 metrics.json also holds test entries; must be ignored
    (d / "metrics.json").write_text(json.dumps(m))
    rows = [{"gold": "sony_slog3", "accept": ["sony_slog3"], "pred": "sony_slog3" if i < round(dev * 4) else "not_log"}
            for i in range(4)] + [{"gold": "not_log", "accept": ["not_log"], "pred": "not_log"}]
    (d / "preds_real_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def preds(right: int) -> list[list[str]]:
    """Answers for ITEMS with ``right`` of the 4 Log clips correct and the not-Log clip detected."""
    return [["sony_slog3", "not_log"] if i < right else ["arri_logc3", "sony_slog3"] for i in range(4)] + \
        [["not_log", "sony_slog3"]]


def write_results(path: Path, right: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    res = {"meta": {"runs": list(right)}, "items": {"real_dev": ITEMS},
           "preds": {c: {r: {"real_dev": preds(k)} for r, k in right.items()} for c in v2.SWEEP}}
    path.write_text(json.dumps(res))


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    r = tmp_path / "runs"
    for name, dev in zip(v2.V1, (0.25, 0.25, 0.5, 0.25, 0.5), strict=True):
        write_run(r, name, dev, 0.25, 0.25)
    write_results(r / "robustness" / "results.json", dict.fromkeys(v2.V1, 1))
    return r


def test_v1_band_and_composite(runs):
    st = v2.analyse(runs)
    s0 = st["v1"]["camera_both"]["score"]
    assert s0["real_dev_delivered"] == 0.25 and s0["composite"] == 0.25          # mean of 0.25, 0.25, 0.25, 0.25
    assert st["v1_band"]["composite"] == {"min": 0.25, "max": 0.3125, "mean": 0.275}
    assert st["v2"] == {} and st["selected"] == "none"
    assert st["sweep"]["v1 (5-seed mean)"]["jpeg:30"] == {"acc": 0.25, "said_not_log": 0.0}


def test_selection_rule_eligibility_and_fourth_variant(runs):
    write_run(runs, "v2_codec", 0.5, 0.5, 0.5, codec_aug=0.5)                    # composite 0.4375 > band max
    write_run(runs, "v2_optics", 0.5, 0.75, 0.75, nl=0.0, optics_aug=0.5)        # higher, but loses not-Log
    write_run(runs, "v2_graded", 0.0, 0.25, 0.25, graded_negatives=0.5)          # below the band
    write_results(runs / "robustness_v2" / "results.json", {"v2_codec": 1, "v2_optics": 4, "v2_graded": 0})
    st = v2.analyse(runs)
    assert st["v2"]["v2_codec"]["score"]["composite"] == 0.4375
    assert st["v2"]["v2_codec"]["eligible"] and st["v2"]["v2_codec"]["beats_v1"]
    assert not st["v2"]["v2_optics"]["eligible"] and not st["v2"]["v2_optics"]["beats_v1"]
    assert not st["v2"]["v2_graded"]["not_harmful"]
    assert st["selected"] == "v2_codec"
    assert st["fourth_variant_combines"] == ["v2_codec", "v2_optics"]
    assert list(st["v2"]) == ["v2_codec", "v2_optics", "v2_graded"]              # declared order
    text = v2.render(st)
    assert "Selected config: **v2_codec**" in text and "`--codec-aug 0.5`" in text
    assert st["v2"]["v2_graded"]["metrics"]["real_dev_errors"] == {"sony_slog3 -> not_log": 4}
    assert "- v2_graded: sony_slog3 -> not_log 4" in text
    assert st["sweep"]["v2_optics"]["h264:44"]["acc"] == 1.0


def test_missing_delivery_predictions_and_test_inputs_are_refused(runs, tmp_path):
    write_run(runs, "v2_codec", 0.5, 0.5, 0.5)
    with pytest.raises(SystemExit, match="robustness_v2"):
        v2.analyse(runs)
    with pytest.raises(SystemExit, match="test-slice"):
        v2.guard(tmp_path / "preds_real_test.jsonl")


def test_main_writes_and_check_detects_staleness(runs, tmp_path):
    table, stats = tmp_path / "t.md", tmp_path / "s.json"
    args = ["--runs", str(runs), "--table", str(table), "--stats", str(stats)]
    assert v2.main(args + ["--check"]) == 1
    assert v2.main(args) == 0 and v2.main(args + ["--check"]) == 0
    assert json.loads(stats.read_text())["selected"] == "none"
    table.write_text("stale")
    assert v2.main(args + ["--check"]) == 1
