"""Deterministic COPC 1.0 / LAS 1.4 point-format-7 fixture builder.

This is *test infrastructure* for the batch review interface in
:mod:`laspy.copc_batch`.  It writes well-formed COPC files whose layout follows
the same conventions as the files shipped under ``tests/data``:

* a LAS 1.4 header with the COPC Info VLR (user ``copc``, record 1) first and
  the LasZip VLR (record 22204) second;
* independently compressed point chunks addressed by hierarchy entries;
* a root hierarchy page (32-byte entries) appended after the chunks, with
  ``CopcInfo.hierarchy_root_offset/size`` pointing at it;
* optional extra hierarchy pages at arbitrary byte ranges (used to craft
  cycle / truncation / impersonation cases).

Only standard 36-byte point format 7 records are produced.  The builder keeps
the exact raw record arrays so callers can compute ground-truth per-area sets.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

import laspy
from laspy import PointFormat

try:
    import lazrs
except ModuleNotFoundError:  # pragma: no cover
    lazrs = None


ENTRY_STRUCT = struct.Struct("<iiiiQii")  # key(16) + offset Q + size i + count i
ENTRY_SIZE = ENTRY_STRUCT.size
INFO_FIXED_SIZE = 72
VLR_HEADER_SIZE = 54
LAS14_HEADER_SIZE = 375

Key = Tuple[int, int, int, int]


def pack_entry(key: Key, offset: int, size: int, point_count: int) -> bytes:
    return ENTRY_STRUCT.pack(int(key[0]), int(key[1]), int(key[2]), int(key[3]),
                             int(offset), int(size), int(point_count))


def unpack_entry(data: bytes) -> Tuple[Key, int, int, int]:
    level, kx, ky, kz, offset, size, pc = ENTRY_STRUCT.unpack(data)
    return (level, kx, ky, kz), offset, size, pc


@dataclass(frozen=True)
class PageEntry:
    key: Key
    offset: int
    byte_size: int
    point_count: int


def parse_page_bytes(data: bytes) -> List[PageEntry]:
    """Parse a raw hierarchy page into :class:`PageEntry` list."""
    if len(data) % ENTRY_SIZE != 0:
        raise ValueError(
            f"hierarchy page of {len(data)} bytes is not a multiple of {ENTRY_SIZE}"
        )
    out: List[PageEntry] = []
    for i in range(0, len(data), ENTRY_SIZE):
        key, offset, size, pc = unpack_entry(data[i:i + ENTRY_SIZE])
        out.append(PageEntry(key=key, offset=offset, byte_size=size, point_count=pc))
    return out


def copc_info_record(
    center: Sequence[float],
    halfsize: float,
    spacing: float,
    root_offset: int,
    root_size: int,
    gps_min: float = 0.0,
    gps_max: float = 0.0,
) -> bytes:
    return (
        struct.pack("<3d", float(center[0]), float(center[1]), float(center[2]))
        + struct.pack(
            "<ddQQ2d",
            float(halfsize),
            float(spacing),
            int(root_offset),
            int(root_size),
            float(gps_min),
            float(gps_max),
        )
    )


def make_laszip_vlr_data(point_format_id: int = 7, num_extra_bytes: int = 0) -> bytes:
    if lazrs is None:
        raise RuntimeError("lazrs is required to build COPC fixtures")
    return lazrs.LazVlr.new_for_compression(point_format_id, num_extra_bytes).record_data()


def build_header_prefix(
    *,
    scales: Sequence[float],
    offsets: Sequence[float],
    mins: Sequence[float],
    maxs: Sequence[float],
    point_count: int,
    copc_info_data: bytes,
    laszip_data: bytes,
    copc_description: str = "COPC",
) -> Tuple[bytearray, int, int]:
    """Serialize LAS header + VLRs with a placeholder COPC info payload.

    Returns the prefix bytearray, ``offset_to_point_data`` and the absolute
    file offset of the root_offset field inside the COPC Info record.
    """
    header = laspy.LasHeader(version="1.4", point_format=PointFormat(7))
    header.scales = np.asarray(scales, dtype=np.float64)
    header.offsets = np.asarray(offsets, dtype=np.float64)
    header.mins = np.asarray(mins, dtype=np.float64)
    header.maxs = np.asarray(maxs, dtype=np.float64)
    header.point_count = int(point_count)
    header.are_points_compressed = True
    header.vlrs.append(
        laspy.VLR("copc", 1, copc_description, record_data=bytes(copc_info_data))
    )
    header.vlrs.append(
        laspy.VLR("laszip encoded", 22204, "http://laszip.org",
                  record_data=bytes(laszip_data))
    )
    buf = io.BytesIO()
    header.write_to(buf)
    prefix = bytearray(buf.getvalue())
    header_size = struct.unpack_from("<H", prefix, 94)[0]
    offset_to_point_data = struct.unpack_from("<I", prefix, 96)[0]
    # First VLR starts at header_size; its 54-byte header is followed by data;
    # CopcInfo fields: center(24), halfsize(8), spacing(8), root_offset@40.
    root_field_pos = header_size + VLR_HEADER_SIZE + 40
    assert prefix[header_size + 2: header_size + 18] == b"copc\x00" + b"\x00" * 11
    return prefix, int(offset_to_point_data), int(root_field_pos)


@dataclass
class ChunkMeta:
    key: Key
    offset: int
    size: int
    point_count: int
    raw: np.ndarray


@dataclass
class PageMeta:
    loc: Tuple[int, int]
    entries: List[Tuple[Key, int, int, int]]  # key, offset, size, point_count


class CopcBuilder:
    """Assemble a COPC file incrementally.

    Usage::

        b = CopcBuilder(scales=(.01,.01,.01), offsets=(0,0,0),
                        center=(8192,8192,8192), halfsize=8192, spacing=1024)
        b.add_chunk(key, raw_records)          # compresses and appends
        root_bytes = b.root_page_bytes([...])  # pack root entries
        path = b.write("out.copc.laz", root_entries=[...])
    """

    def __init__(
        self,
        *,
        scales: Sequence[float] = (0.01, 0.01, 0.01),
        offsets: Sequence[float] = (0.0, 0.0, 0.0),
        center: Sequence[float] = (8192.0, 8192.0, 8192.0),
        halfsize: float = 8192.0,
        spacing: float = 1024.0,
        mins: Optional[Sequence[float]] = None,
        maxs: Optional[Sequence[float]] = None,
        laszip_data: Optional[bytes] = None,
        point_count: int = 0,
    ) -> None:
        self.scales = tuple(float(v) for v in scales)
        self.offsets = tuple(float(v) for v in offsets)
        self.center = tuple(float(v) for v in center)
        self.halfsize = float(halfsize)
        self.spacing = float(spacing)
        self.root_min = np.asarray(self.center, dtype=np.float64) - self.halfsize
        self.root_max = np.asarray(self.center, dtype=np.float64) + self.halfsize
        self.mins = tuple(mins) if mins is not None else tuple(self.root_min)
        self.maxs = tuple(maxs) if maxs is not None else tuple(self.root_max)
        self.laszip_data = bytes(laszip_data or make_laszip_vlr_data())
        self._laz_vlr = lazrs.LazVlr(self.laszip_data) if lazrs is not None else None
        self._info_placeholder = copc_info_record(
            self.center, self.halfsize, self.spacing, 0, 0
        )
        self.out, self.offset_to_point_data, self._root_field_pos = build_header_prefix(
            scales=self.scales,
            offsets=self.offsets,
            mins=self.mins,
            maxs=self.maxs,
            point_count=int(point_count),
            copc_info_data=self._info_placeholder,
            laszip_data=self.laszip_data,
        )
        self.chunks: List[ChunkMeta] = []
        self.pages: List[PageMeta] = []
        self.total_points = int(point_count)

    @property
    def current_offset(self) -> int:
        return len(self.out)

    def append_bytes(self, data: bytes) -> int:
        off = len(self.out)
        self.out += bytes(data)
        return off

    def compress_chunk(self, raw_records: np.ndarray) -> bytes:
        if lazrs is None:
            raise RuntimeError("lazrs required")
        raw = np.ascontiguousarray(raw_records, dtype=np.uint8)
        if raw.ndim != 2 or raw.shape[1] != 36:
            raise ValueError("raw_records must have shape (n, 36)")
        return bytes(lazrs.compress_points(self._laz_vlr, raw.tobytes(), False))

    def add_chunk(self, key: Key, raw_records: np.ndarray) -> ChunkMeta:
        raw = np.ascontiguousarray(raw_records, dtype=np.uint8)
        comp = self.compress_chunk(raw)
        off = self.append_bytes(comp)
        meta = ChunkMeta(key=key, offset=off, size=len(comp),
                         point_count=int(raw.shape[0]), raw=raw)
        self.chunks.append(meta)
        self.total_points += meta.point_count
        return meta

    def add_raw_chunk_bytes(self, key: Key, comp: bytes, point_count: int) -> ChunkMeta:
        """Append already-compressed chunk bytes (for corruption experiments)."""
        off = self.append_bytes(comp)
        meta = ChunkMeta(key=key, offset=off, size=len(comp),
                         point_count=int(point_count), raw=np.zeros((0, 36), np.uint8))
        self.chunks.append(meta)
        return meta

    def add_page_bytes(self, data: bytes, entries: Sequence[Tuple[Key, int, int, int]]) -> PageMeta:
        off = self.append_bytes(data)
        meta = PageMeta(loc=(off, len(data)), entries=list(entries))
        self.pages.append(meta)
        return meta

    def pack_entries(self, entries: Sequence[Tuple[Key, int, int, int]]) -> bytes:
        return b"".join(pack_entry(k, o, s, pc) for k, o, s, pc in entries)

    def finish(
        self,
        root_entries: Sequence[Tuple[Key, int, int, int]],
        *,
        patch_point_count: bool = True,
    ) -> bytes:
        """Append the root page, patch CopcInfo and return the complete bytes."""
        root_bytes = self.pack_entries(root_entries)
        root_off = self.append_bytes(root_bytes)
        root_size = len(root_bytes)
        struct.pack_into("<QQ", self.out, self._root_field_pos, root_off, root_size)
        if patch_point_count:
            # LAS 1.4 8-byte point count lives at header offset 247? Compute
            # via laspy: it is after the 1.4 return counts.  Easiest robust
            # route: patch using known layout constants from header.py.
            # Header fields: signature(4)+source(2)+global(2)+uuid(16)+ver(2)
            # +system(32)+sw(32)+day(2)+year(2)+header_size(2)+off_data(4)
            # +nvlrs(4)+fmt(1)+recsize(2)+legacy_count(4)+legacy_returns(20)
            # +scales(24)+offsets(24)+maxmin(48)+wave_start(8)+evlr_start(8)
            # +nevln(4)+point_count14(8)
            pos = (
                4 + 2 + 2 + 16 + 2 + 32 + 32 + 2 + 2 + 2 + 4 + 4 + 1 + 2
                + 4 + 20 + 24 + 24 + 48 + 8 + 8 + 4
            )
            struct.pack_into("<Q", self.out, pos, self.total_points)
        return bytes(self.out)

    def write(self, path: str, root_entries: Sequence[Tuple[Key, int, int, int]]) -> str:
        data = self.finish(root_entries)
        with open(path, "wb") as fh:
            fh.write(data)
        return path


# ---------------------------------------------------------------------------
# Point record synthesis
# ---------------------------------------------------------------------------

def voxel_physical_bounds(key: Key, root_min: np.ndarray, root_max: np.ndarray,
                           level: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    lvl = key[0] if level is None else level
    side = (float(root_max[0] - root_min[0])) / (2 ** lvl)
    mn = root_min + np.array([key[1] * side, key[2] * side, key[3] * side])
    mx = root_min + np.array([(key[1] + 1) * side, (key[2] + 1) * side,
                              (key[3] + 1) * side])
    return mn, mx


def make_format7_records(
    n: int,
    rng: np.random.Generator,
    *,
    int_x: Optional[np.ndarray] = None,
    int_y: Optional[np.ndarray] = None,
    int_z: Optional[np.ndarray] = None,
    scales: Sequence[float] = (0.01, 0.01, 0.01),
    offsets: Sequence[float] = (0.0, 0.0, 0.0),
    spatial: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    gps_start: float = 245000.0,
) -> np.ndarray:
    """Create ``n`` well-formed 36-byte point-7 records.

    If ``spatial=(vmin,vmax)`` is given, integer X/Y/Z are drawn uniformly in
    that physical box through the scale/offset mapping.  Otherwise integer
    coordinates are taken from ``int_x/int_y/int_z`` or random.
    """
    rec = np.zeros((n, 36), dtype=np.uint8)
    if int_x is None:
        if spatial is not None:
            vmn, vmx = spatial
            px = rng.uniform(vmn[0], vmx[0], n)
            py = rng.uniform(vmn[1], vmx[1], n)
            pz = rng.uniform(vmn[2], vmx[2], n)
            int_x = np.rint((px - offsets[0]) / scales[0]).astype(np.int32)
            int_y = np.rint((py - offsets[1]) / scales[1]).astype(np.int32)
            int_z = np.rint((pz - offsets[2]) / scales[2]).astype(np.int32)
        else:
            int_x = rng.integers(-1_000_000, 1_000_000, n, dtype=np.int32)
            int_y = rng.integers(-1_000_000, 1_000_000, n, dtype=np.int32)
            int_z = rng.integers(-100_000, 1_000_000, n, dtype=np.int32)
    words = rec.reshape(-1).view("<i4").reshape(n, 9)
    words[:, 0] = np.asarray(int_x, dtype="<i4")
    words[:, 1] = np.asarray(int_y, dtype="<i4")
    words[:, 2] = np.asarray(int_z, dtype="<i4")
    # intensity u16 @12
    rec[:, 12:14] = rng.integers(0, 65535, n, dtype=np.uint16).view(np.uint8).reshape(n, 2)
    # return bits @14: return_number=1..5 in low 3 bits, number_of_returns=1..5
    bits = ((rng.integers(1, 5, n) & 0x07)
            | ((rng.integers(1, 4, n) & 0x07) << 3)).astype(np.uint8)
    rec[:, 14] = bits
    rec[:, 15] = rng.integers(0, 3, n, dtype=np.uint8)  # classification
    rec[:, 16] = rng.integers(-30, 30, n, dtype=np.int8).view(np.uint8)  # scan angle rank
    rec[:, 17] = rng.integers(0, 255, n, dtype=np.uint8)  # user data
    rec[:, 18:20] = rng.integers(0, 65535, n, dtype=np.uint16).view(np.uint8).reshape(n, 2)
    # gps_time f64 @20 (monotonic-ish, high entropy enough)
    gps = gps_start + np.arange(n, dtype=np.float64) * 0.001 + rng.uniform(0, 0.0001, n)
    rec[:, 20:28] = gps.view(np.uint8).reshape(n, 8)
    # RGB u16 @28/30/32
    rec[:, 28:30] = rng.integers(0, 65535, n, dtype=np.uint16).view(np.uint8).reshape(n, 2)
    rec[:, 30:32] = rng.integers(0, 65535, n, dtype=np.uint16).view(np.uint8).reshape(n, 2)
    rec[:, 32:34] = rng.integers(0, 65535, n, dtype=np.uint16).view(np.uint8).reshape(n, 2)
    return np.ascontiguousarray(rec)


def record_identity(recs: np.ndarray) -> List[bytes]:
    return [bytes(row) for row in np.asarray(recs, dtype=np.uint8).reshape(-1, 36)]
