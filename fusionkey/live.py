"""Live keyer: camera (or a test clip) -> FusionKey -> OBS.

    fusionkey                          # /dev/video0 at 1920x1080@60
    fusionkey --device /dev/video2 --fps 30
    fusionkey --input footage/clip.mkv # loop a file in real time (testing)

In OBS, add a "FusionKey (AI green screen)" source. The keyer owns the
camera, so disable or remove the plain camera source while it runs.
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .keyer import FusionKeyer, Params
from .shm import ShmWriter


def _die_with_parent():
    import ctypes
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


class FrameSource:
    """Reads raw BGR frames from ffmpeg in a thread, keeping only the newest."""

    def __init__(self, args):
        w, h = args.width, args.height
        self.w, self.h = w, h
        if args.input:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-stream_loop", "-1",
                   "-i", str(args.input), "-vf", f"scale={w}:{h}"]
        else:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2",
                   "-video_size", f"{w}x{h}", "-framerate", str(args.fps), "-i", args.device]
        cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        cmd.insert(1, "-nostdin")
        # Own session: Ctrl+C goes to us only, and we stop ffmpeg cleanly.
        # PDEATHSIG: if we're killed outright, the kernel stops ffmpeg too, so
        # the camera is never left held by an orphan.
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0, start_new_session=True,
                                     preexec_fn=_die_with_parent)
        self.size = w * h * 3
        self.cond = threading.Condition()
        self.frame: np.ndarray | None = None
        self.count = 0
        self.dropped = 0
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        fd = self.proc.stdout.fileno()
        import os
        while self.alive:
            # Read straight into a fresh array: os.readv releases the GIL, and
            # there's no extra copy competing with the keyer for the interpreter.
            arr = np.empty((self.h, self.w, 3), np.uint8)
            view = memoryview(arr).cast("B")
            got = 0
            while got < self.size:
                n = os.readv(fd, [view[got:]])
                if not n:
                    self.alive = False
                    with self.cond:
                        self.cond.notify_all()
                    return
                got += n
            with self.cond:
                if self.frame is not None:
                    self.dropped += 1
                self.frame = arr
                self.count += 1
                self.cond.notify_all()

    def get(self, timeout=0.25) -> np.ndarray | None:
        with self.cond:
            if self.frame is None:
                self.cond.wait(timeout)
            f, self.frame = self.frame, None
            return f

    def close(self):
        self.alive = False
        self.proc.terminate()
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@torch.no_grad()
def to_bgra(fgp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Premultiplied RGB + alpha -> straight-alpha BGRA uint8 HxWx4 on the GPU."""
    rgb = fgp / alpha.clamp_min(1e-4)
    rgba = torch.cat([rgb.flip(1), alpha], 1)  # BGR + A
    return (rgba[0].permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte()


class Control:
    """Runtime switches written by the OBS source to /dev/shm/<name>.control.

    The file holds `key=value` lines (currently just `passthrough=0|1`). It's
    re-read at most every 0.2 s, so toggling in OBS takes effect immediately
    without reloading the model.
    """

    def __init__(self, name: str, passthrough: bool):
        self.path = Path(f"/dev/shm/{name}.control")
        self.default_passthrough = passthrough
        self.passthrough = passthrough
        self._mtime = None
        self._checked = 0.0

    def poll(self) -> bool:
        """Returns True if the passthrough state changed."""
        now = time.monotonic()
        if now - self._checked < 0.2:
            return False
        self._checked = now
        try:
            st = self.path.stat()
        except FileNotFoundError:
            new = self.default_passthrough
            self._mtime = None
        else:
            if st.st_mtime_ns == self._mtime:
                return False
            self._mtime = st.st_mtime_ns
            vals = dict(line.split("=", 1) for line in self.path.read_text().split() if "=" in line)
            new = vals.get("passthrough", "0").strip() == "1"
        changed = new != self.passthrough
        self.passthrough = new
        return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="/dev/video0", help="V4L2 camera (default /dev/video0)")
    ap.add_argument("--input", type=Path, help="loop this video file instead of a camera")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--name", default="fusionkey", help="shared-memory channel (match the OBS source)")
    ap.add_argument("--snapshot", type=Path, help="write a PNG of the keyed output every 5 s (debugging)")
    ap.add_argument("--passthrough", action="store_true",
                    help="start with keying off (raw camera, opaque); /dev/shm/<name>.control overrides it")
    a = ap.parse_args()

    keyer = FusionKeyer(params=Params())
    out = ShmWriter(a.width, a.height, a.name)
    src = FrameSource(a)
    pinned = torch.empty((a.height, a.width, 4), dtype=torch.uint8).pin_memory()
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    control = Control(a.name, a.passthrough)
    control.poll()
    raw_bgra = np.empty((a.height, a.width, 4), np.uint8)
    print(f"FusionKey: {'file ' + str(a.input) if a.input else a.device} -> /dev/shm/{a.name}"
          f"{' (passthrough)' if control.passthrough else ''}. Ctrl+C to stop.")
    n, t_proc, t_last = 0, 0.0, time.monotonic()
    last_snap = 0.0
    try:
        while not stop.is_set():
            frame = src.get()
            if frame is None:
                if not src.alive:
                    print("source ended or camera unavailable (is OBS or another app using it?)")
                    break
                continue
            if control.poll():
                print(f"passthrough {'on' if control.passthrough else 'off'}", flush=True)
                if not control.passthrough:
                    keyer.reset()  # stale screen model / RVM state from before the pause
            t0 = time.perf_counter()
            if control.passthrough:
                cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA, dst=raw_bgra)  # alpha = 255
                result = raw_bgra
            else:
                fgp, alpha = keyer(frame)
                pinned.copy_(to_bgra(fgp, alpha), non_blocking=True)
                torch.cuda.current_stream().synchronize()
                result = pinned.numpy()
            out.write(result, time.monotonic_ns())
            t_proc += time.perf_counter() - t0
            n += 1
            now = time.monotonic()
            if a.snapshot and now - last_snap > 5:
                cv2.imwrite(str(a.snapshot), result)
                last_snap = now
            if now - t_last >= 5:
                print(f"{n / (now - t_last):5.1f} fps  {t_proc / max(n, 1) * 1000:4.1f} ms/frame  "
                      f"camera dropped {src.dropped}", flush=True)
                n, t_proc, t_last = 0, 0.0, now
                src.dropped = 0
    finally:
        src.close()
        out.close()


if __name__ == "__main__":
    main()
