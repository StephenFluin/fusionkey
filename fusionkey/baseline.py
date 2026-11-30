"""Reproduction of the user's current OBS chain, for side-by-side comparison.

obs-backgroundremoval 1.5.0 (RVM at 320x192, threshold 0.2, temporal smooth 0.7,
contour smoothing 0.5, mask expansion 12, feather 0.2) followed by OBS's
chroma_key_filter_v2 shader (key #6A9C38, similarity 80, smoothness 30, spill 60).
Mirrors background-filter.cpp and chroma_key_filter_v2.effect as closely as a
few lines of torch allow.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .keyer import RVM, _dilate, _erode


def _cbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    cb = -0.100644 * r - 0.338572 * g + 0.439216 * b + 0.501961
    cr = 0.439216 * r - 0.398942 * g - 0.040274 * b + 0.501961
    return torch.cat([cr, cb], 1)


class OBSBaseline:
    def __init__(self, device="cuda", key_hex="6A9C38", similarity=80, smoothness=30, spill=60,
                 threshold=0.2, temporal=0.7, expansion=12, feather=0.2, smooth_contour=0.5):
        self.device = torch.device(device)
        self.rvm = RVM(self.device)
        key = torch.tensor([int(key_hex[i:i + 2], 16) / 255 for i in (0, 2, 4)], device=self.device)
        self.key = _cbcr(key.view(1, 3, 1, 1))
        self.sim, self.smooth, self.spill = similarity / 1000, smoothness / 1000, spill / 1000
        self.threshold, self.temporal = threshold, temporal
        self.expansion, self.feather, self.smooth_contour = expansion, feather, smooth_contour
        self.last = None

    def reset(self):
        self.rvm.reset()
        self.last = None

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray):
        img = torch.from_numpy(bgr).to(self.device).flip(-1).permute(2, 0, 1)[None].float() / 255
        H, W = img.shape[-2:]
        # --- background removal plugin ---
        small = F.interpolate(img, size=(192, 320), mode="bilinear", align_corners=False)
        pha = self.rvm(small, 1.0)                      # 1x1x192x320, person = 1
        bgm = (pha < self.threshold).float()            # plugin: backgroundMask = output < threshold
        if self.last is not None and 0 < self.temporal < 1:
            t = max(self.temporal, self.threshold)       # smoothing runs on the binary mask
            bgm = t * bgm + (1 - t) * self.last
        self.last = bgm
        k = int(3 + 11 * self.smooth_contour) | 1
        bgm = F.avg_pool2d(bgm, k, stride=1, padding=k // 2, count_include_pad=False)
        bgm = F.interpolate(bgm, size=(H, W), mode="bilinear", align_corners=False)
        bgm = (bgm > 0.5).float()
        bgm = _erode(bgm, self.expansion)                # positive expansion grows the person
        if self.feather > 0:
            fk = int(40 * self.feather) | 1
            bgm = _dilate(bgm, fk // 3)
            bgm = F.avg_pool2d(bgm, fk, stride=1, padding=fk // 2, count_include_pad=False)
        a_ai = 1 - bgm
        # --- OBS chroma key v2 ---
        dist = (_cbcr(img) - self.key).norm(dim=1, keepdim=True)
        dist = F.avg_pool2d(dist, 3, stride=1, padding=1, count_include_pad=False)
        base = dist - self.sim
        a_ck = (base / self.smooth).clamp(0, 1) ** 1.5
        spill = (base / self.spill).clamp(0, 1) ** 1.5
        lum = (img * torch.tensor([0.2126, 0.7152, 0.0722], device=self.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
        rgb = lum + (img - lum) * spill
        alpha = a_ai * a_ck
        return rgb * alpha, alpha
