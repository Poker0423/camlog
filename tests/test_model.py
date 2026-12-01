"""camlog.model: forward shapes per branch configuration, frame loading and checkpoint round trip."""
import pickle

import cv2
import numpy as np
import pytest
import torch

from camlog import model
from camlog.synth.render import CLASSES


@pytest.mark.parametrize("branches", ["both", "image", "hist"])
def test_forward_gives_one_logit_per_class(branches):
    torch.manual_seed(0)
    net = model.Net(len(CLASSES), branches).eval()
    q = torch.randint(0, 256, (2, 3, 48, 80)).float()
    with torch.no_grad():
        out = net(q)
    assert out.shape == (2, len(CLASSES)) and torch.isfinite(out).all()
    assert hasattr(net, "cnn") == (branches != "hist") and hasattr(net, "hist") == (branches != "image")


def test_hist_branch_ignores_pixel_layout():
    """The histogram branch sees only code-value counts, so shuffling pixels leaves its output unchanged."""
    torch.manual_seed(0)
    net = model.Net(len(CLASSES), "hist").eval()
    q = torch.randint(0, 256, (1, 3, 16, 16)).float()
    perm = torch.randperm(16 * 16)
    shuffled = q.view(1, 3, -1)[:, :, perm].view_as(q)
    with torch.no_grad():
        assert torch.allclose(net(q), net(shuffled), atol=1e-5)


def test_load_frame_returns_rgb_at_model_size(tmp_path):
    p = tmp_path / "red.png"
    img = np.zeros((90, 160, 3), np.uint8)
    img[..., 2] = 200                                                          # BGR: pure red
    cv2.imwrite(str(p), img)
    x = model.load_frame(p)
    assert x.shape == (3, model.H, model.W) and x.dtype == np.uint8
    assert x[0].min() == 200 and x[1].max() == 0 and x[2].max() == 0
    with pytest.raises(FileNotFoundError):
        model.load_frame(tmp_path / "missing.png")


def test_load_checkpoint_round_trip(tiny_ckpt):
    net, classes = model.load_checkpoint(tiny_ckpt)
    assert classes == CLASSES and not net.training and net.branches == "hist"
    ck = torch.load(tiny_ckpt, weights_only=True)
    ref = model.Net(len(CLASSES), "hist").eval()
    ref.load_state_dict(ck["model"])
    q = torch.randint(0, 256, (1, 3, 8, 8)).float()
    with torch.no_grad():
        assert torch.equal(net(q), ref(q))


def test_load_checkpoint_defaults_to_both_branches(tmp_path):
    p = tmp_path / "old.pt"
    torch.save({"model": model.Net(3).state_dict(), "classes": ["a", "b", "c"]}, p)
    net, classes = model.load_checkpoint(p)
    assert net.branches == "both" and classes == ["a", "b", "c"]


class _Payload:
    """Stands in for an arbitrary pickled object an attacker could put in a checkpoint."""


def test_load_checkpoint_refuses_arbitrary_pickled_objects(tmp_path):
    p = tmp_path / "evil.pt"
    torch.save({"model": {}, "classes": ["a"], "extra": _Payload()}, p)
    with pytest.raises(pickle.UnpicklingError):
        model.load_checkpoint(p)
