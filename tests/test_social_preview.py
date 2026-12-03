"""scripts/social_preview.py: the label layout, and a card of exactly GitHub's size from tiny synthetic curves."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("matplotlib")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def preview() -> ModuleType:
    spec = importlib.util.spec_from_file_location("social_preview", ROOT / "scripts" / "social_preview.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["social_preview"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_label_heights_keep_the_gap_and_never_rise_above_their_curve(preview: ModuleType) -> None:
    assert preview.label_heights([1023, 886, 851, 747], gap=70) == [1023, 886, 816, 746]
    assert preview.label_heights([500, 500, 500], gap=10) == [500, 490, 480]
    assert preview.label_heights([], gap=10) == []


def test_card_is_1280_by_640_and_uses_only_the_curve_file(preview: ModuleType, tmp_path: Path) -> None:
    stops = [s / 4 for s in range(-32, 33)]
    curves = {"stops": stops, "curves": {cid: {"name": cid, "code": [min(1023.0, 400 + 60 * k * s) for s in stops]}
                                         for k, cid in enumerate(preview.SHOWN, 1)}}
    (tmp_path / "curves.json").write_text(json.dumps(curves))
    out = tmp_path / "card.png"
    assert preview.main(["--curves", str(tmp_path / "curves.json"), "--out", str(out)]) == 0
    assert Image.open(out).size == preview.SIZE == (1280, 640)


def test_committed_card_has_githubs_size_and_shows_recorded_curves(preview: ModuleType) -> None:
    assert Image.open(ROOT / "docs" / "figures" / "social_preview.png").size == (1280, 640)
    assert set(preview.SHOWN) <= set(json.loads(preview.CURVES.read_text())["curves"])
