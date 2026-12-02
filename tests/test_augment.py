"""camlog.synth.augment (the optional v2 training-data changes) and their wiring into the renderer and train CLI."""
import json

import numpy as np
import pytest
import torch

from camlog import train
from camlog.model import load_checkpoint
from camlog.synth import augment, render


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def linear_crops(n: int = 6, h: int = 24, w: int = 40, seed: int = 0) -> torch.Tensor:
    """Scene-linear Rec.709 crops [N,3,H,W] with a log-average near 18 % grey."""
    rng = np.random.default_rng(seed)
    return torch.from_numpy(0.18 * np.exp(rng.normal(0, 1, (n, 3, h, w)))).float()


def test_augment_validates_probabilities_and_reports_activity():
    assert not augment.Augment().active()
    assert augment.Augment(graded=0.3).active()
    assert augment.Augment(0.1, 0.2, 0.3).as_dict() == {"codec": 0.1, "optics": 0.2, "graded": 0.3}
    with pytest.raises(ValueError):
        augment.Augment(codec=1.5)
    with pytest.raises(ValueError):
        augment.Augment(optics=-0.1)


@pytest.mark.parametrize("arm", render.ARMS)
def test_renderer_with_every_change_off_is_exactly_v1(arm):
    """Same generator seed, same renders, and the generator ends in the same state (v1 runs stay reproducible)."""
    lin, cls = linear_crops(), torch.arange(6) * 2 + 2                          # includes not_log (index 14)
    g0, g1 = gen(3), gen(3)
    a = render.Renderer("cpu", arm)(lin, cls, g0)
    b = render.Renderer("cpu", arm, augment.Augment())(lin, cls, g1)
    assert torch.equal(a, b)
    assert torch.equal(g0.get_state(), g1.get_state())


def test_renderer_with_changes_on_still_gives_8bit_frames():
    lin, cls = linear_crops(), torch.tensor([0, 3, 5, 14, 14, 9])
    q = render.Renderer("cpu", "camera", augment.Augment(1.0, 1.0, 1.0))(lin, cls, gen())
    assert q.shape == lin.shape and q.min() >= 0 and q.max() <= 255
    assert torch.equal(q, q.round())


def test_quant_tables_follow_ijg_quality_scaling():
    luma, chroma = augment.quant_tables(torch.tensor([50.0, 100.0, 10.0]))
    assert luma[0, 0, 0] == 16 and chroma[0, 0, 0] == 17                       # quality 50 = the base tables
    assert torch.all(luma[1] == 1) and torch.all(chroma[1] == 1)              # quality 100 = no quantisation
    assert luma[2, 0, 0] == 80                                                 # 16 * 5000 / 10 / 100
    assert luma[2].max() == 255                                                # clamped to 8-bit tables


def test_dct_quantise_keeps_flat_blocks_and_drops_fine_detail():
    flat = torch.full((1, 16, 24), 77.0)
    coarse = augment.quant_tables(torch.tensor([20.0]))[0]
    out = augment.dct_quantise(flat, coarse)
    assert out.std() < 1e-3                                                    # a flat block stays flat ...
    assert (out - flat).abs().max() <= coarse[0, 0, 0] / 16 + 1e-3             # ... up to half a DC step (DC = 8x mean)
    fine = torch.ones(1, 8, 8)
    checker = 128 + 3.0 * (-1.0) ** (torch.arange(16).view(16, 1) + torch.arange(16).view(1, 16)).float()
    checker = checker.unsqueeze(0)
    # table of ones (quality 100): integer coefficients, so the 8-bit values come back after rounding
    assert torch.equal(augment.dct_quantise(checker, fine).round(), checker)
    out = augment.dct_quantise(checker, coarse)
    assert out.std() < 0.5 * checker.std()                                     # the 1-px checker is quantised away
    odd = torch.rand(1, 13, 21) * 255                                          # edge-padded and cropped back
    assert augment.dct_quantise(odd, fine).shape == odd.shape


def test_ycbcr_round_trip_is_exact_on_greys_in_full_range_and_requantises_in_limited_range():
    grey = torch.arange(256.0).view(1, 1, 1, 256).expand(1, 3, 4, 256).contiguous()
    one = torch.ones(1)
    for kr, kb in augment._KR_KB.values():
        full = augment.ycbcr_round_trip(grey, one * kr, one * kb, one * 0.0)
        assert torch.equal(full, grey)
        lim = augment.ycbcr_round_trip(grey, one * kr, one * kb, one * 1.0)
        assert (lim - grey).abs().max() <= 1
        assert lim[0, 0, 0].unique().numel() == 220                            # 219 luma steps + rounding


def test_ycbcr_round_trip_subsamples_chroma_2x2():
    img = torch.zeros(1, 3, 4, 4)
    img[0, 0, ::2, ::2] = 200.0                                                # isolated red pixels
    one = torch.ones(1)
    out = augment.ycbcr_round_trip(img, one * 0.2126, one * 0.0722, one * 0.0)
    red = out[0, 0]
    assert red[0, 1] > 0 and red[0, 0] < 200                                   # colour spread over each 2x2 block


def test_codec_probability_zero_is_a_no_op_and_one_changes_every_image():
    # smooth crops: per-pixel white noise would be all high frequencies, which no codec keeps
    lin = augment.gaussian_blur(linear_crops(4), torch.full((4,), 2.0))
    cls = torch.tensor([0, 4, 8, 14])
    q = render.Renderer("cpu", "camera")(lin, cls, gen())
    g = gen()
    assert augment.codec(q, 0.0, g) is q
    assert torch.equal(g.get_state(), gen().get_state())                       # no random draws when off
    out = augment.codec(q, 1.0, gen(1))
    assert out.shape == q.shape and torch.equal(out, out.round()) and out.min() >= 0 and out.max() <= 255
    assert all(not torch.equal(out[i], q[i]) for i in range(4))
    assert (out - q).abs().mean() < 6                                          # a re-encode, not a new image


def test_gaussian_blur_identity_at_zero_and_smoothing_otherwise():
    x = torch.rand(2, 3, 20, 30)
    assert torch.allclose(augment.gaussian_blur(x, torch.zeros(2)), x, atol=1e-6)
    y = augment.gaussian_blur(x, torch.tensor([0.0, 2.0]))
    assert torch.allclose(y[0], x[0], atol=1e-6) and y[1].std() < 0.6 * x[1].std()
    const = torch.full((1, 3, 10, 10), 0.4)
    assert torch.allclose(augment.gaussian_blur(const, torch.tensor([1.5])), const, atol=1e-6)


def test_optics_lifts_black_and_darkens_corners():
    lin = torch.zeros(8, 3, 36, 64)
    lin[:, :, :, 32:] = 1.0                                                    # half black, half bright
    assert augment.optics(lin, 0.0, gen()) is lin
    out = augment.optics(lin, 1.0, gen())
    assert out.min() >= 0
    assert torch.all(out[:, :, 18, 2] > 0)                                     # glare (and blur) lift the black
    assert torch.all(out[:, :, 18, 2] <= augment.MAX_GLARE * 0.5 + 1e-6)       # by at most 5 % of the mean (0.5)
    flat = augment.optics(torch.ones(8, 3, 36, 64), 1.0, gen(1))
    assert torch.all(flat[:, :, 0, 0] < flat[:, :, 18, 32])                    # vignetting: corner below centre


def test_graded_lifts_blacks_lowers_whites_and_stays_monotone():
    ramp = torch.linspace(0, 1, 50).view(1, 1, 1, 50).expand(16, 3, 2, 50).contiguous()
    assert augment.graded(ramp, 0.0, gen()) is ramp
    out = augment.graded(ramp, 1.0, gen())
    black = out[..., 0].mean(1).flatten()
    assert torch.all(black > 0) and torch.all(black < 0.2)
    assert torch.all(out[..., -1] <= augment.GRADED_WHITE[1])
    assert torch.all(out.diff(dim=-1) > 0)                                     # monotone per channel
    half = augment.graded(ramp, 0.5, gen(2))
    changed = [not torch.equal(half[i], ramp[i]) for i in range(16)]
    assert 0 < sum(changed) < 16                                               # probability applies per image


def test_train_cli_records_the_v2_flags_in_metrics_and_checkpoint(tmp_path):
    rng = np.random.default_rng(0)
    crops = tmp_path / "crops"
    crops.mkdir()
    for name, n in (("train", 8), ("val", 2)):
        np.save(crops / f"{name}.npy", (0.18 * np.exp(rng.normal(0, 1, (n, 24, 40, 3)))).astype(np.float16))
    out = tmp_path / "run"
    assert train.main(["--crops", str(crops), "--out", str(out), "--arm", "camera", "--branches", "hist",
                       "--device", "cpu", "--steps", "1", "--batch", "4", "--codec-aug", "0.5",
                       "--optics-aug", "0.25", "--graded-negatives", "1"]) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert (m["args"]["codec_aug"], m["args"]["optics_aug"], m["args"]["graded_negatives"]) == (0.5, 0.25, 1.0)
    ck = torch.load(out / "ckpt.pt", weights_only=True)
    assert ck["augment"] == {"codec": 0.5, "optics": 0.25, "graded": 1.0}
    load_checkpoint(out / "ckpt.pt")                                           # still loads with weights_only
