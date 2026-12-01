"""camlog.synth.render against the published formulas of the official taxonomy (``cameralogbench.curves``)."""
import math

import numpy as np
import pytest
import torch
from cameralogbench import curves

from camlog.synth import render

STOPS = np.geomspace(0.18 * 2.0 ** -6, 0.18 * 2.0 ** 5, 801)                  # 11 stops around grey


def lut_encode(r: render.Renderer, curve: str, lin: np.ndarray) -> np.ndarray:
    """Renderer.encode for one curve on a 1-D array of linear values."""
    x = torch.tensor(lin, dtype=torch.float32).view(1, 1, 1, -1).expand(1, 3, 1, -1).contiguous()
    i = render.LOG_CLASSES.index(curve)
    return r.encode(x, torch.tensor([i]))[0, 0, 0].double().numpy()


def outside_exclusions(curve: str, lin: np.ndarray) -> np.ndarray:
    """Mask of values outside the intervals the official package excludes from round-trip checks (segment knees)."""
    keep = np.ones_like(lin, dtype=bool)
    for lo, hi in curves.round_trip_exclusions(curve):
        keep &= ~((lin >= lo) & (lin <= hi))
    return keep


@pytest.fixture(scope="module")
def renderer() -> render.Renderer:
    return render.Renderer("cpu", "formula")


def test_class_list_has_every_formula_curve_and_not_log():
    assert render.CLASSES[-1] == render.NOT_LOG
    assert "dji_dlogm" not in render.CLASSES                                  # no published formula
    assert len(set(render.CLASSES)) == len(render.CLASSES) == len(render.LOG_CLASSES) + 1


@pytest.mark.parametrize("curve", render.LOG_CLASSES)
def test_lut_encode_then_official_decode_round_trips(renderer, curve):
    """The dense GPU lookup table followed by the vendor's decode formula returns the scene light."""
    lin = STOPS[outside_exclusions(curve, STOPS)]
    back = np.asarray(curves.decode(curve, lut_encode(renderer, curve, lin)), dtype=np.float64)
    assert np.abs(np.log2(back / lin)).max() < 1e-4, curve                   # 1e-4 stops


@pytest.mark.parametrize("curve", render.LOG_CLASSES)
def test_lut_puts_18pct_grey_on_the_official_code_value(renderer, curve):
    code10 = lut_encode(renderer, curve, np.array([0.18]))[0] * 1023
    assert code10 == pytest.approx(curves.expected_table_row(curve)["grey18"], abs=0.5)


@pytest.mark.parametrize(("curve", "lin", "code10"), [
    ("sony_slog3", 0.0, 95), ("sony_slog3", 0.18, 420), ("sony_slog3", 0.9, 598),   # Sony S-Log3 technical summary
    ("arri_logc3", 0.18, 400),                                                     # ARRI LogC3 at EI 800
    ("red_log3g10", 0.18, 1023 / 3),                                               # Log3G10 maps grey to 1/3
])
def test_formulas_hit_vendor_published_key_values(renderer, curve, lin, code10):
    assert float(curves.encode(curve, lin)) * 1023 == pytest.approx(code10, abs=0.5)
    assert lut_encode(renderer, curve, np.array([lin]))[0] * 1023 == pytest.approx(code10, abs=0.5)


@pytest.mark.parametrize("curve", [c for c in render.LOG_CLASSES if curves.round_trip_exclusions(c)])
def test_lut_error_at_a_segment_knee_is_bounded_by_the_formulas_own_jump(renderer, curve):
    """Where a published formula is discontinuous (N-Log, D-Log knees), the lookup table interpolates across
    the jump over one table cell. The error there is at most the jump itself, far below one 8-bit step."""
    for lo, hi in curves.round_trip_exclusions(curve):
        x = np.linspace(lo - 2e-3, hi + 2e-3, 4001)
        x32 = x.astype(np.float32).astype(np.float64)                         # what the LUT actually sees
        err = np.abs(lut_encode(renderer, curve, x) - np.asarray(curves.encode(curve, x32))) * 1023
        jump = abs(float(curves.encode(curve, hi)) - float(curves.encode(curve, lo))) * 1023
        assert err.max() <= jump + 0.01, (curve, err.max(), jump)
        assert err.max() < 1023 / 255 / 10                                    # < 0.1 of an 8-bit step


def test_quantise_is_16bit_shifted_right_by_8():
    k = torch.arange(65536, dtype=torch.float64)
    assert torch.equal(render.quantise((k / 65535).float()), torch.floor(k / 256).float())


def test_quantise_clamps_out_of_range_codes():
    q = render.quantise(torch.tensor([-0.5, 0.0, 1.0, 1.7]))
    assert q.tolist() == [0.0, 0.0, 255.0, 255.0]


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="arm"):
        render.Renderer("cpu", "photoreal")


def test_blur_with_zero_sigma_is_the_identity(renderer):
    x = torch.rand(2, 3, 6, 6, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(renderer._blur(x, torch.zeros(2)), x, atol=1e-6)


def test_formula_arm_renders_grey_at_the_8bit_value_of_each_curve(renderer):
    """Neutral 18 % grey survives the Rec.709 -> native gamut matrix and lands on the curve's grey code."""
    cls = torch.arange(len(render.LOG_CLASSES))
    q = renderer(torch.full((len(cls), 3, 2, 2), 0.18), cls)
    for i, curve in enumerate(render.LOG_CLASSES):
        want = math.floor(float(curves.encode(curve, 0.18)) * 65535 / 256)
        assert q[i].float().mean().item() == pytest.approx(want, abs=1), curve


def test_camera_arm_clips_highlights_at_the_sensor_clip_code():
    r = render.Renderer("cpu", "camera")
    i = render.LOG_CLASSES.index("sony_slog3")
    q = r(torch.full((1, 3, 8, 8), 1e4), torch.tensor([i]), torch.Generator().manual_seed(0))
    clip = curves.expected_table_row("sony_slog3")["clip"] / 1023
    assert q.max().item() <= math.floor(clip * 65535 / 256) + 1


def test_not_log_display_rendering_is_monotone_in_scene_light(renderer):
    lin = torch.tensor(np.geomspace(0.01, 4, 64), dtype=torch.float32).view(1, 1, 1, -1).expand(1, 3, 1, -1)
    q = renderer(lin.contiguous(), torch.tensor([len(render.LOG_CLASSES)]), torch.Generator().manual_seed(3))
    row = q[0, 1, 0]
    assert torch.all(row[1:] >= row[:-1])
