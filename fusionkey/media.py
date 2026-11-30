"""Shared helpers for offline evaluation: faithful decoding and OBS-matching compositing."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

# Interpolate chroma when decoding 4:2:0/4:2:2 test clips. ffmpeg's default (and
# cv2.VideoCapture) repeats each chroma sample over its 2x2 block, which
# stair-steps a colour key's outline; live capture is full-chroma BGR3.
# Measured on footage/raw-screen.mkv: chroma varies inside 0.1% of 2x2 edge blocks
# with the default, 76% with these flags. They must be global (-sws_flags): a
# flags= option on a scale filter doesn't reach the auto-inserted converter.
SWS_FLAGS = ["-sws_flags", "bicubic+full_chroma_int+accurate_rnd"]


def video_size(path: Path) -> tuple[int, int]:
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    s = info["streams"][0]
    return s["width"], s["height"]


def decode_frames(path: Path, max_frames: int | None = None, start: int = 0):
    """Yield HxWx3 uint8 BGR frames with interpolated chroma."""
    w, h = video_size(path)
    vf = "format=bgr24" if not start else f"select=gte(n\\,{start}),format=bgr24"
    # (SWS_FLAGS must come after -i: before it, ffmpeg takes it as an input option)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), *SWS_FLAGS, "-vf", vf, "-vsync", "0", "-an",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    if max_frames:
        cmd[cmd.index("-an"):cmd.index("-an")] = ["-frames:v", str(max_frames)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def composite_obs(fgp: torch.Tensor, alpha: torch.Tensor, bg: torch.Tensor) -> torch.Tensor:
    """Composite exactly like OBS 32.1 draws an async BGRA frame without
    OBS_SOURCE_FRAME_LINEAR_ALPHA (PSDrawNonlinearAlpha in libobs/data/default.effect):
    premultiply in gamma, convert to linear, blend over the linear background.
    fgp: premultiplied gamma RGB (= alpha * F_gamma), alpha, bg: gamma RGB. Returns gamma RGB."""
    out = srgb_to_linear(fgp.clamp(0, 1)) + (1 - alpha) * srgb_to_linear(bg)
    return linear_to_srgb(out)


def to_bgr8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb[0].permute(1, 2, 0).flip(-1).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
