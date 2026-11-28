"""Minimal GGUF v3 reader + dequantizer (numpy only).

Mirrors the type IDs used by NVE (GGUF tensor type enum):
  0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 4 Q5_0, 5 Q5_1, 6 Q8_0, 7 Q8_1,
  10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 15 Q8_K,
  20 IQ4_NL, 30 BF16.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

import numpy as np

IQ4NL_CODEBOOK = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _f16(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint16)
    s = ((u >> 15) & 1).astype(np.float32) * -2.0 + 1.0
    e = ((u >> 10) & 0x1F).astype(np.int32)
    f = (u & 0x3FF).astype(np.float32)
    out = np.where(
        e == 0,
        s * np.ldexp(f / 1024.0, -14),
        np.where(e == 31, np.where(f == 0, s * np.inf, np.nan), s * np.ldexp(1.0 + f / 1024.0, e - 15)),
    )
    return out.astype(np.float32)


def _bf16(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float32)


def _super(j: int, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if j < 4:
        return (sc[:, j] & 63).astype(np.float32), (sc[:, j + 4] & 63).astype(np.float32)
    return (
        ((sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32),
        ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32),
    )


def _dequant_q4_k(raw: memoryview, n: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    d = _f16(blk[:, 0:2])[:, 0:1]
    dmin = _f16(blk[:, 2:4])[:, 0:1]
    sc = blk[:, 4:16]
    q = blk[:, 16:144]
    for j in range(4):
        s1, m1 = _super(2 * j, sc)
        s2, m2 = _super(2 * j + 1, sc)
        qb = q[:, j * 32 : (j + 1) * 32]
        out[:, j * 64 : j * 64 + 32] = (d * s1[:, None]) * (qb & 15).astype(np.float32) - (dmin * m1[:, None])
        out[:, j * 64 + 32 : j * 64 + 64] = (d * s2[:, None]) * (qb >> 4).astype(np.float32) - (dmin * m2[:, None])
    return out.reshape(-1)[:n]


def _dequant_q5_k(raw: memoryview, n: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 176)
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    d = _f16(blk[:, 0:2])[:, 0:1]
    dmin = _f16(blk[:, 2:4])[:, 0:1]
    sc = blk[:, 4:16]
    qh = blk[:, 16:48]
    ql = blk[:, 48:80]
    for j in range(4):
        s1, m1 = _super(2 * j, sc)
        s2, m2 = _super(2 * j + 1, sc)
        qb = ql[:, j * 32 : (j + 1) * 32]
        h = qh[:, j * 8 : (j + 1) * 8]
        u1 = 1 << (2 * j)
        u2 = 2 << (2 * j)
        lo = (qb & 15).astype(np.float32) + (((h[:, :, None] >> int(np.log2(u1))) & 1) * 16).reshape(blk.shape[0], -1)[:, :32]
        hi = (qb >> 4).astype(np.float32) + (((h[:, :, None] >> int(np.log2(u2))) & 1) * 16).reshape(blk.shape[0], -1)[:, :32]
        out[:, j * 64 : j * 64 + 32] = (d * s1[:, None]) * lo - (dmin * m1[:, None])
        out[:, j * 64 + 32 : j * 64 + 64] = (d * s2[:, None]) * hi - (dmin * m2[:, None])
    return out.reshape(-1)[:n]


def _dequant_q6_k(raw: memoryview, n: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    scale = _f16(blk[:, 208:210])[:, 0:1]
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for half in range(2):
        ql = blk[:, half * 64 : half * 64 + 64].astype(np.uint32)
        qh = blk[:, 128 + half * 32 : 160 + half * 32].astype(np.uint32)
        sc = blk[:, 192 + half * 8 : 200 + half * 8].astype(np.int8).astype(np.float32)
        base = half * 128
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[:, l] & 15) | ((qh[:, l] & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql[:, l + 32] & 15) | (((qh[:, l] >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql[:, l] >> 4) | (((qh[:, l] >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql[:, l + 32] >> 4) | (((qh[:, l] >> 6) & 3) << 4)).astype(np.int32) - 32
            out[:, base + l] = scale[:, 0] * sc[:, is_] * q1
            out[:, base + l + 32] = scale[:, 0] * sc[:, is_ + 2] * q2
            out[:, base + l + 64] = scale[:, 0] * sc[:, is_ + 4] * q3
            out[:, base + l + 96] = scale[:, 0] * sc[:, is_ + 6] * q4
    return out.reshape(-1)[:n]


def _dequant_q8_0(raw: memoryview, n: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = _f16(blk[:, 0:2])[:, 0]
    q = blk[:, 2:34].astype(np.int8).astype(np.float32)
    return (d * q).reshape(-1)[:n]


def _dequant_iq4_nl(raw: memoryview, n: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = _f16(blk[:, 0:2])[:, 0]
    q = blk[:, 2:18]
    out = np.empty((blk.shape[0], 32), dtype=np.float32)
    for j in range(16):
        out[:, j] = d * IQ4NL_CODEBOOK[q[:, j] & 15]
        out[:, j + 16] = d * IQ4NL_CODEBOOK[q[:, j] >> 4]
    return out.reshape(-1)[:n]


def dequant(t: int, raw: memoryview, n: int) -> np.ndarray:
    if t == 0:
        return np.frombuffer(raw, dtype="<f4", count=n).copy()
    if t == 1:
        return _f16(np.frombuffer(raw, dtype="<u2", count=n)).astype(np.float32)
    if t == 30:
        return _bf16(np.frombuffer(raw, dtype="<u2", count=n)).astype(np.float32)
    if t == 8:
        return _dequant_q8_0(raw, n)
    if t == 12:
        return _dequant_q4_k(raw, n)
    if t == 13:
        return _dequant_q5_k(raw, n)
    if t == 14:
        return _dequant_q6_k(raw, n)
    if t == 20:
        return _dequant_iq4_nl(raw, n)
    raise ValueError(f"unsupported GGUF tensor type {t}")


class TensorInfo:
    __slots__ = ("name", "dims", "dtype", "offset", "elements")

    def __init__(self, name, dims, dtype, offset):
        self.name = name
        self.dims = dims
        self.dtype = dtype
        self.offset = offset
        self.elements = int(np.prod(dims)) if dims else 1


class GGUF:
    def __init__(self, path: str):
        self.path = str(path)
        self.f = open(self.path, "rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        self.version = struct.unpack("<I", self.f.read(4))[0]
        n_tensors = struct.unpack("<Q", self.f.read(8))[0]
        n_meta = struct.unpack("<Q", self.f.read(8))[0]
        self.meta = {}
        for _ in range(n_meta):
            k = self._str()
            t = struct.unpack("<I", self.f.read(4))[0]
            self.meta[k] = self._value(t)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = tuple(struct.unpack("<" + "Q" * nd, self.f.read(8 * nd)))
            dtype = struct.unpack("<I", self.f.read(4))[0]
            off = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = TensorInfo(name, dims, dtype, off)
        pos = self.f.tell()
        self.data_start = (pos + 31) & ~31
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.cache = {}

    def _str(self) -> str:
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _value(self, t: int):
        if t == 8:
            return self._str()
        if t == 9:
            et = struct.unpack("<I", self.f.read(4))[0]
            n = struct.unpack("<Q", self.f.read(8))[0]
            return [self._value(et) for _ in range(n)]
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
        sz = sizes.get(t, 4)
        v = struct.unpack("<" + fmt.get(t, "f"), self.f.read(sz))[0]
        return bool(v) if t == 7 else v

    def tensor(self, name: str) -> np.ndarray:
        if name in self.cache:
            return self.cache[name]
        ti = self.tensors.get(name)
        if ti is None:
            raise KeyError(name)
        start = self.data_start + ti.offset
        raw = memoryview(self.mm)[start : start + self._byte_size(ti)]
        arr = dequant(ti.dtype, raw, ti.elements)
        self.cache[name] = arr
        return arr

    @staticmethod
    def _byte_size(ti: TensorInfo) -> int:
        n = ti.elements
        if ti.dtype in (0,):
            return n * 4
        if ti.dtype in (1, 30):
            return n * 2
        if ti.dtype in (8,):
            return n // 32 * 34
        if ti.dtype in (12,):
            return n // 256 * 144
        if ti.dtype in (13,):
            return n // 256 * 176
        if ti.dtype in (14,):
            return n // 256 * 210
        if ti.dtype in (20,):
            return n // 32 * 18
        raise ValueError(f"cannot size tensor type {ti.dtype}")
