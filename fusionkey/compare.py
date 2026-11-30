"""Run FusionKey and the OBS baseline on a clip or image and write comparisons.

    python -m fusionkey.compare footage/raw-motion.mkv out/ [--max-frames N]

Writes:
  out/side-by-side.mp4   baseline | fusionkey over a bright test background
  out/crops-NNN.png      zoomed hair/shoulder crops for a few frames
  out/stats.txt          ms/frame and edge flicker for each method
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .baseline import OBSBaseline
from .keyer import FusionKeyer, composite


def test_background(h, w, device):
    """Warm orange-to-white gradient: makes green halos and holes obvious."""
    y = torch.linspace(0, 1, h, device=device).view(1, 1, h, 1)
    x = torch.linspace(0, 1, w, device=device).view(1, 1, 1, w)
    r = 0.95 - 0.1 * y + 0 * x
    g = 0.55 + 0.35 * x
    b = 0.25 + 0.6 * x * y
    return torch.cat([r.expand(1, 1, h, w), g.expand(1, 1, h, w), b.expand(1, 1, h, w)], 1)


def frames(path: Path, max_frames: int | None):
    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        im = cv2.imread(str(path))
        for _ in range(max_frames or 8):  # repeat a still so recurrent state settles
            yield im
        return
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, im = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        n += 1
        yield im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--crop-every", type=int, default=120)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    methods = {"OBS today (approx.)": OBSBaseline(), "FusionKey": FusionKeyer()}
    times = {k: [] for k in methods}
    flicker = {k: [] for k in methods}
    prev = {k: None for k in methods}
    enc = None
    bg = None
    for i, im in enumerate(frames(a.input, a.max_frames)):
        H, W = im.shape[:2]
        if bg is None:
            bg = test_background(H, W, dev)
        outs = {}
        for name, m in methods.items():
            torch.cuda.synchronize()
            t = time.perf_counter()
            fgp, alpha = m(im)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - t) * 1000)
            if prev[name] is not None:
                edge = ((alpha > 0.02) & (alpha < 0.98)) | ((prev[name] > 0.02) & (prev[name] < 0.98))
                flicker[name].append(float((alpha - prev[name]).abs()[edge].mean()) if edge.any() else 0.0)
            prev[name] = alpha
            outs[name] = (composite(fgp, alpha, bg), alpha)
        tiles = []
        for name, (c, _) in outs.items():
            c = cv2.resize(c, (W // 2, H // 2), interpolation=cv2.INTER_AREA).copy()
            cv2.putText(c, name, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
            tiles.append(c)
        sbs = np.hstack(tiles)
        if enc is None:
            enc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{sbs.shape[1]}x{sbs.shape[0]}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "18",
                 "-pix_fmt", "yuv420p", str(a.out / "side-by-side.mp4")], stdin=subprocess.PIPE)
        enc.stdin.write(sbs.tobytes())
        if i % a.crop_every == 7:
            # crop around the top of the head, at full resolution
            alpha = outs["FusionKey"][1][0, 0].cpu().numpy()
            ys, xs = np.where(alpha[: H * 2 // 3] > 0.5)
            if len(ys):
                cy, cx = int(ys.min()) + 160, int(np.median(xs))
                y0, x0 = max(0, cy - 260), int(np.clip(cx - 300, 0, W - 600))
                crops = []
                for name, (c, _) in outs.items():
                    cc = c[y0:y0 + 520, x0:x0 + 600].copy()
                    cv2.putText(cc, name, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
                    crops.append(cc)
                cv2.imwrite(str(a.out / f"crops-{i:04d}.png"), np.hstack(crops))
    enc.stdin.close()
    enc.wait()
    lines = []
    for name in methods:
        t = np.array(times[name][5:] or times[name])
        lines.append(f"{name}: {t.mean():.1f} ms/frame (p95 {np.percentile(t, 95):.1f}), "
                     f"edge flicker {np.mean(flicker[name]) if flicker[name] else 0:.4f}")
    (a.out / "stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
