"""Ground-truth harness: composite a known foreground + alpha over this screen,
add realistic damage, run the keyer, and score it.

    python -m fusionkey.harness [--variants name ...] [--422] [--no-damage]

Reference foreground/alpha come from footage/gt/ck4.mov (CorridorKey run offline
on footage/gt/src4.mkv, four frames of the user's own green screen). That's a
strong reference, not true ground truth; the screen plate is the real frame
where the reference alpha is ~0 and the keyer's own screen model under the
person. Nothing here is committed data (footage/ is gitignored).

Metrics (per frame, averaged; gamma 0-255 for colour):
  a_edge   mean |alpha error| in the edge band (reference 0.02..0.98, dilated 3 px)
  a_all    mean |alpha error| over the frame
  fg_err   mean |F error| weighted by reference alpha, within 40 px of the edge
  rim      mean signed luma error of F in the edge band (+ = pale rim, - = dark)
  green    mean signed (G - max(R,B)) error of F in the edge band (+ = green left)
  flicker  mean |alpha_t - alpha_t-1| in the edge band over static frames
"""
from __future__ import annotations

import argparse
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .keyer import FusionKeyer, Params, _dilate
from .media import linear_to_srgb, srgb_to_linear

ROOT = Path(__file__).resolve().parent.parent
GT = ROOT / "footage" / "gt"
DEV = torch.device("cuda")


def _read_rgba16(path: Path):
    w, h = 1920, 1080
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba64le", "-"],
                         capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint16).reshape(-1, h, w, 4).astype(np.float32) / 65535
    return arr


def _read_bgr(path: Path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)


def _t(x):  # HxWxC numpy -> 1xCxHxW tensor
    return torch.from_numpy(np.ascontiguousarray(x)).to(DEV).permute(2, 0, 1)[None].float()


def build_references():
    ref = _read_rgba16(GT / "ck4.mov")      # straight sRGB foreground + alpha
    src = _read_bgr(GT / "src4.mkv")
    out = []
    for i in range(len(ref)):
        fg = _t(ref[i, ..., :3])
        a = _t(ref[i, ..., 3:4])
        # Screen plate: the real frame away from the person, the keyer's screen
        # model under the person (feathered), so the plate has real noise/texture.
        k = FusionKeyer()
        for _ in range(20):
            k(src[i])
        S = k.debug["screen"]
        real = _t(src[i][..., ::-1].copy()) / 255
        away = 1 - F.max_pool2d((a > 0.005).float(), 31, 1, 15)
        away = F.avg_pool2d(away, 15, 1, 7)
        plate = real * away + S * (1 - away)
        out.append((fg, a, plate))
    return out


def damage(fg, a, plate, rng: np.random.Generator, spill=True, shadow=True, noise=0.005, c422=False):
    fl, pl = srgb_to_linear(fg), srgb_to_linear(plate)
    near = F.avg_pool2d(F.max_pool2d(a, 41, 1, 20), 41, 1, 20)
    if shadow:   # contact shadow on the screen just around the person
        pl = pl * (1 - 0.25 * near)
    if spill:    # green spill: screen-coloured light added to the foreground near its edge
        interior = 1 - F.avg_pool2d(F.max_pool2d(1 - (a > 0.98).float(), 31, 1, 15), 31, 1, 15)
        edge_w = (1 - interior).clamp(0, 1)
        fl = fl + 0.12 * edge_w * pl.mean((2, 3), keepdim=True) * torch.tensor([0.4, 1.0, 0.2], device=DEV).view(1, 3, 1, 1)
    c = linear_to_srgb(a * fl + (1 - a) * pl)
    bgr = (c[0].permute(1, 2, 0).flip(-1).cpu().numpy() + rng.normal(0, noise, (1080, 1920, 3))).clip(0, 1)
    bgr = (bgr * 255 + 0.5).astype(np.uint8)
    if c422:
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        for ch in (1, 2):
            pair = (ycc[:, 0::2, ch] + ycc[:, 1::2, ch]) / 2
            ycc[:, 0::2, ch] = pair
            ycc[:, 1::2, ch] = pair
        bgr = cv2.cvtColor(ycc.round().clip(0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return bgr


def score(params: Params, refs, frames=24, warm=12, seed=0, **dmg):
    rows = []
    lw = torch.tensor([0.2126, 0.7152, 0.0722], device=DEV).view(1, 3, 1, 1)
    for fg, a, plate in refs:
        rng = np.random.default_rng(seed)
        k = FusionKeyer(params=params)
        band = F.max_pool2d(((a > 0.02) & (a < 0.98)).float(), 7, 1, 3) > 0
        near_edge = (F.max_pool2d(band.float(), 81, 1, 40) > 0) & (a > 0.02)
        prev, flick, acc = None, [], []
        for t in range(frames):
            fgp, al = k(damage(fg, a, plate, rng, **dmg))
            if t >= warm:
                Fk = fgp / al.clamp_min(1e-3)
                da = (al - a).abs()
                w = a * near_edge
                fe = ((Fk - fg).abs().mean(1, keepdim=True) * w).sum() / w.sum()
                bw = band.float() * a
                rim = (((Fk - fg) * lw).sum(1, keepdim=True) * bw).sum() / bw.sum()
                gk = Fk[:, 1:2] - torch.maximum(Fk[:, 0:1], Fk[:, 2:3])
                gg = fg[:, 1:2] - torch.maximum(fg[:, 0:1], fg[:, 2:3])
                green = ((gk - gg) * bw).sum() / bw.sum()
                acc.append([float(da[band].mean()), float(da.mean()), float(fe) * 255, float(rim) * 255, float(green) * 255])
                if prev is not None:
                    flick.append(float((al - prev).abs()[band].mean()))
                prev = al.clone()
        m = np.mean(acc, 0)
        rows.append(list(m) + [np.mean(flick)])
    return np.mean(rows, 0)


VARIANTS = {
    "default": {},
    # task 3
    "edge_lum=0": dict(edge_lum=0.0),
    "despill_lum=0": dict(despill_lum=0.0),
    "edge_lum=0,despill_lum=0": dict(edge_lum=0.0, despill_lum=0.0),
    "pha_solid_on_screen=0": dict(pha_solid_on_screen=0.0),
    "despill=limit": dict(despill_mode="limit"),
    # task 4
    "linear=unmix": dict(linear="unmix"),
    "linear=all": dict(linear="all", green_min=0.015, edge_lum=0.0),
    # task 5
    "key=dir": dict(key_mode="dir"),
    "key_denoise=0.5": dict(key_denoise=0.5),
    "key=dir,denoise=0.5": dict(key_mode="dir", key_denoise=0.5),
    # task 2
    "keep_objects": dict(keep_objects=True),
    # error decomposition: the eroded core forces 0.143 of the 0.19 edge error
    "core_px=24": dict(core_px=24),
    "core_px=40": dict(core_px=40),
    "core_px=40,pha_solid_on_screen=0": dict(core_px=40, pha_solid_on_screen=0.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--422", dest="c422", action="store_true", help="also subsample chroma 4:2:2")
    ap.add_argument("--no-damage", action="store_true")
    a = ap.parse_args()
    refs = build_references()
    dmg = dict(c422=a.c422) if not a.no_damage else dict(spill=False, shadow=False, noise=0.0, c422=False)
    print(f"{'variant':22s} {'a_edge':>7s} {'a_all':>7s} {'fg_err':>7s} {'rim':>7s} {'green':>7s} {'flicker':>8s}")
    for name in a.variants:
        kw = VARIANTS.get(name, {})
        r = score(replace(Params(), **kw), refs, **dmg)
        print(f"{name:22s} {r[0]:7.4f} {r[1]:7.4f} {r[2]:7.2f} {r[3]:+7.2f} {r[4]:+7.2f} {r[5]:8.4f}")


if __name__ == "__main__":
    main()
