"""TensorBoard scalars without the tensorboard package (2026-11-30; user: "log them", live monitoring). Writes the TF event-file
format (records: u64 length, masked crc32c, Event protobuf, masked crc32c) with hand-encoded Event / Summary.Value(simple_value)
messages, so neither the training env nor the node needs tensorboard installed; any TensorBoard reads <run>/tb.

    w = TB(run_dir + "/tb"); w.scalars(step, {"tag": value, ...}); w.close()
Also: Rolling (per-tag rolling mean / slope / stable flag over the last K log points).
"""
import math
import os
import socket
import struct
import time

_POLY = 0x82F63B78
_T = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _POLY if _c & 1 else _c >> 1
    _T.append(_c)


def _crc32c(b):
    c = 0xFFFFFFFF
    for x in b:
        c = _T[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _mask(c):
    return ((((c >> 15) | (c << 17)) & 0xFFFFFFFF) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ld(field, payload):                     # length-delimited field
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _event(step, wall, file_version=None, values=None):
    b = struct.pack("<Bd", 0x09, wall) + _varint(2 << 3) + _varint(int(step))
    if file_version:
        b += _ld(3, file_version.encode())
    if values:
        summ = b"".join(_ld(1, _ld(1, t.encode()) + struct.pack("<Bf", 0x15, v)) for t, v in values)
        b += _ld(5, summ)
    return b


class TB:
    def __init__(self, logdir):
        os.makedirs(logdir, exist_ok=True)
        self.path = os.path.join(logdir, "events.out.tfevents.%d.%s.acp" % (int(time.time()), socket.gethostname()))
        self.f = open(self.path, "ab")
        self._write(_event(0, time.time(), file_version="brain.Event:2"))

    def _write(self, data):
        h = struct.pack("<Q", len(data))
        self.f.write(h + struct.pack("<I", _mask(_crc32c(h))) + data + struct.pack("<I", _mask(_crc32c(data))))

    def scalars(self, step, d):
        vals = []
        for k, v in d.items():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append((str(k), v))
        if vals:
            self._write(_event(step, time.time(), values=vals))
            self.f.flush()

    def close(self):
        self.f.close()


class Rolling:
    """Per tag: rolling mean, least-squares slope per log point, std over the last K points, and a stable flag
    (|slope| * K <= REL * scale and std <= REL * scale, scale = max(|mean|, FLOOR)): the metric moves less than REL of its size
    over the window and scatters less than that."""

    def __init__(self, k=30, rel=0.1, floor=0.02):
        self.k, self.rel, self.floor, self.h = k, rel, floor, {}

    def add(self, d):
        out = {}
        for t, v in d.items():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(v):
                continue
            h = self.h.setdefault(t, [])
            h.append(v)
            del h[:-self.k]
            n = len(h)
            m = sum(h) / n
            if n >= 3:
                xm = (n - 1) / 2
                sl = sum((i - xm) * (y - m) for i, y in enumerate(h)) / sum((i - xm) ** 2 for i in range(n))
                sd = math.sqrt(sum((y - m) ** 2 for y in h) / (n - 1))
                sc = max(abs(m), self.floor)
                out["rolling/%s/mean" % t] = m
                out["rolling/%s/slope" % t] = sl
                out["rolling/%s/stable" % t] = float(n >= self.k and abs(sl) * self.k <= self.rel * sc and sd <= self.rel * sc)
        return out
