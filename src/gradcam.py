"""Grad-CAM (Selvaraju et al., 2017) and objective evaluation against expert lesion outlines (RQ3)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self._a, self._g = model, None, None
        self.h1 = layer.register_forward_hook(lambda m, i, o: setattr(self, "_a", o))
        self.h2 = layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "_g", go[0]))

    def __call__(self, x: torch.Tensor):
        """x: (1,3,H,W). Returns (cam HxW in [0,1], malignancy probability)."""
        self.model.eval(); self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logit = self.model(x)
        logit.sum().backward()
        w = self._g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min(); cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), float(torch.sigmoid(logit).item())

    def remove(self):
        self.h1.remove(); self.h2.remove()


def pointing_game(cam, mask) -> float:
    y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return float(mask[y, x] > 0)


def energy_inside(cam, mask) -> float:
    return float(cam[mask > 0].sum() / (cam.sum() + 1e-8))


def iou(cam, mask, thr: float = 0.5) -> float:
    a, b = cam >= thr, mask > 0
    return float((a & b).sum() / ((a | b).sum() + 1e-8))


def chance_levels(cam, mask, n_shifts: int = 20, rng=None):
    """Expected values by chance.
    pointing / energy: a random point / uniform map -> fraction of the image covered by the lesion.
    IoU: the same heatmap placed at random positions (circular shifts)."""
    rng = rng or np.random.default_rng(0)
    frac = float((mask > 0).mean())
    h, w = cam.shape
    ious = [iou(np.roll(np.roll(cam, rng.integers(h), 0), rng.integers(w), 1), mask) for _ in range(n_shifts)]
    return dict(pointing=frac, energy=frac, iou=float(np.mean(ious)))


def overlay(gray_uint8, cam, alpha=0.4):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)
