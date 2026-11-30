"""Writer side of the shared-memory transport to the OBS plugin.

Layout and protocol: see obs-plugin/fusionkey-shm.h (keep the two in sync).
"""
from __future__ import annotations

import mmap
import os
import struct

import numpy as np

MAGIC = 0x31594B46  # "FKY1"
HEADER_BYTES = 4096
# magic, width, height, stride, latest, writer_pid, seq[2], timestamp_ns[2]
_HDR = struct.Struct("<6I2Q2Q")
_OFF_LATEST = 16
_OFF_SEQ = 24
_OFF_TS = 40


class ShmWriter:
    def __init__(self, width: int, height: int, name: str = "fusionkey"):
        self.path = f"/dev/shm/{name}"
        self.w, self.h = width, height
        self.stride = width * 4
        self.frame_bytes = self.stride * height
        size = HEADER_BYTES + 2 * self.frame_bytes
        # Replace any old file so a running reader notices (nlink drops to 0) and remaps.
        tmp = f"{self.path}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(fd, size)
        self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        _HDR.pack_into(self.mm, 0, MAGIC, width, height, self.stride, 0, os.getpid(), 0, 0, 0, 0)
        os.replace(tmp, self.path)
        self.seq = [0, 0]
        self.frame = 0
        self.latest = 0
        self.slots = [np.frombuffer(self.mm, np.uint8, self.frame_bytes, HEADER_BYTES + i * self.frame_bytes)
                      .reshape(height, width, 4) for i in range(2)]

    def write(self, bgra: np.ndarray, timestamp_ns: int):
        """bgra: HxWx4 uint8, straight alpha."""
        # seq values come from one frame counter shared by both slots, so every
        # frame has a unique even seq and the reader can tell frames apart.
        i = 1 - self.latest
        self.frame += 1
        self.seq[i] = 2 * self.frame - 1  # odd: writing
        struct.pack_into("<Q", self.mm, _OFF_SEQ + 8 * i, self.seq[i])
        self.slots[i][:] = bgra
        struct.pack_into("<Q", self.mm, _OFF_TS + 8 * i, timestamp_ns)
        self.seq[i] = 2 * self.frame  # even: stable
        struct.pack_into("<Q", self.mm, _OFF_SEQ + 8 * i, self.seq[i])
        struct.pack_into("<I", self.mm, _OFF_LATEST, i)
        self.latest = i

    def close(self):
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self.slots = []
        self.mm.close()
