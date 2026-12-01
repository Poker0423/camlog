"""The specialist: a small two-branch classifier over one 8-bit frame.

Input is the frame area-averaged to 384x216. One branch is a ResNet-18 over the image, the other an MLP over
the per-channel 256-bin code-value histograms (the "waveform" a colorist reads). Output: one logit per class
in ``camlog.synth.render.CLASSES`` (the Log encodings with a published formula + "not Log").
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

H, W = 216, 384


class Net(nn.Module):
    def __init__(self, n_classes: int, branches: str = "both"):
        super().__init__()
        self.branches = branches
        dim = 0
        if branches in ("both", "image"):
            self.cnn = torchvision.models.resnet18(num_classes=256)
            dim += 256
        if branches in ("both", "hist"):
            self.hist = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
            dim += 256
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, n_classes))

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        """q: [B,3,H,W] 8-bit code values as floats 0..255."""
        feats = []
        if self.branches in ("both", "image"):
            feats.append(self.cnn(((q / 255.0) - 0.4) / 0.25))
        if self.branches in ("both", "hist"):
            B = q.shape[0]
            idx = q.long().clamp(0, 255).view(B, 3, -1)
            hist = torch.zeros(B, 3, 256, device=q.device, dtype=torch.float32)
            hist.scatter_add_(2, idx, torch.ones_like(idx, dtype=torch.float32))
            feats.append(self.hist(torch.log1p(hist * (256.0 / idx.shape[-1])).view(B, 768).to(q.dtype)))
        return self.head(torch.cat(feats, 1))


def load_frame(path: str | Path) -> np.ndarray:
    """A benchmark frame -> [3,H,W] uint8 RGB, area-averaged to the model's input size."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(bgr[..., ::-1].transpose(2, 0, 1))


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[Net, list[str]]:
    """A checkpoint written by ``camlog.train`` -> (network in eval mode, class list).

    Loaded with ``weights_only=True``: a checkpoint holds only tensors, strings and numbers, so a file from an
    untrusted source cannot execute code when it is opened (e.g. by the ``camlog predict`` CLI).
    """
    ck = torch.load(path, map_location=device, weights_only=True)
    net = Net(len(ck["classes"]), ck.get("branches", "both")).to(device)
    net.load_state_dict(ck["model"])
    return net.eval(), ck["classes"]
