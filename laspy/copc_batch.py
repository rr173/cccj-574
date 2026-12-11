"""Batch spatial review of COPC 1.0 point clouds (LAS 1.4, point format 7).

This module adds the *batch* review interface requested by the river-valley
survey workflow.  ``laspy.copc.CopcReader.query`` accepts one spatial range at
a time and raises (or returns nothing usable) when a requested range touches
both a readable point chunk and an un-decompressable one.  :func:`batch_review`
instead:

* accepts a local COPC 1.0 file path *or* any seekable binary file object;
* accepts any number of uniquely numbered, closed, axis-aligned 3-D boxes
  expressed in the source file coordinate system (boundary points included);
* reads every hierarchy page / point chunk at most once for the whole batch
  (overlapping survey areas share the read and decompression cost);
* delivers, per area, every *verifiable* in-range point as a
  :class:`~laspy.point.record.ScaleAwarePointRecord` that keeps the original
  36-byte point-7 records, scales and offsets untouched;
* isolates damaged chunks / hierarchy pages: good points are still delivered
  and every unconfirmable source voxel is reported with its byte position and
  reason;
* distinguishes a genuinely empty complete area from an empty result that
  contains missing/unverifiable source data;
* rejects the whole input with :class:`CopcFileRejected` when the LAS header
  or the root hierarchy page cannot be read or is illegal.

The planning is a pure function of the *set* of boxes, so submitting the same
areas in a different order yields identical per-area points and missing
reports.  The module keeps no process-global state, so a bad file processed in
one call never prevents a legal file from being reviewed in the same process.

Only the standard LAS 1.4 point record format 7 (36 bytes, no extra
dimensions) is in scope.
"""

from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .compression import DecompressionSelection
from .copc import CopcInfoVlr
from .errors import LaspyException
from .header import LasHeader
from .point.record import PackedPointRecord, ScaleAwarePointRecord

try:  # COPC decompression requires the lazrs backend, exactly like CopcReader.
    import lazrs
except ModuleNotFoundError:  # pragma: no cover - exercised only without lazrs
    lazrs = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants and stable report codes
# ---------------------------------------------------------------------------

SUPPORTED_VERSION_MAJOR = 1
SUPPORTED_VERSION_MINOR = 4
SUPPORTED_POINT_FORMAT_ID = 7
POINT_RECORD_SIZE = 36  # standard LAS 1.4 point format 7 record, no extra bytes

#: VoxelKey is ``<iiii`` (level, x, y, z); Entry adds ``<Qii``
#: (offset, byte_size, point_count).  Both are packed little-endian.
KEY_STRUCT = struct.Struct("<iiii")
ENTRY_STRUCT = struct.Struct("<iiiiQii")
ENTRY_SIZE = ENTRY_STRUCT.size  # 32 bytes per COPC hierarchy entry

ROOT_USER_ID = "copc"
COPC_INFO_RECORD_ID = 1

# Stable machine-readable reason codes used by :class:`MissingSource`.
PAGE_CYCLE = "hierarchy_page_cycle"
PAGE_TRUNCATED = "hierarchy_page_truncated"
PAGE_OUT_OF_BOUNDS = "hierarchy_page_out_of_bounds"
PAGE_BRANCH_MISMATCH = "hierarchy_page_branch_mismatch"
PAGE_MALFORMED = "hierarchy_page_malformed"
ENTRY_INVALID = "hierarchy_entry_invalid"
CHUNK_OUT_OF_BOUNDS = "chunk_out_of_bounds"
CHUNK_TRUNCATED = "chunk_truncated"
CHUNK_DECOMPRESS_FAILED = "chunk_decompress_failed"
CHUNK_INVALID = "chunk_invalid"

Key = Tuple[int, int, int, int]  # (level, x, y, z)
ByteRange = Tuple[int, int]  # (absolute offset, declared byte size)
AreaId = Any
Source = Union[str, "os.PathLike[str]", Any]

#: Safety bound for nested non-cyclic hierarchy pages (real COPC octrees are
#: far shallower; this only prevents pathological crafted chains from
#: exhausting recursion).
_MAX_HIERARCHY_DEPTH = 512


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CopcBatchError(LaspyException):
    """Base class for errors raised by the batch COPC review interface."""


class CopcFileRejected(CopcBatchError):
    """The whole input cannot be accepted.

    Raised when the LAS file header / COPC metadata / root hierarchy page is
    missing, unreadable or structurally illegal, or when the file is outside
    the supported scope (not LAS 1.4 point format 7).  No partial batch
    result is produced.
    """


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReviewArea:
    """A uniquely numbered closed 3-D survey box in source coordinates.

    Parameters
    ----------
    area_id:
        Unique, hashable identifier of the survey area (the task uses integer
        numbers).
    mins, maxs:
        The lower/upper corner ``(x, y, z)`` in the *source file coordinate
        system* (i.e. after applying the header scales/offsets).  Every axis
        must satisfy ``mins[i] <= maxs[i]``; points exactly on any face are
        included.
    """

    area_id: AreaId
    mins: Tuple[float, float, float]
    maxs: Tuple[float, float, float]

    def __post_init__(self) -> None:
        mins = tuple(float(v) for v in self.mins)
        maxs = tuple(float(v) for v in self.maxs)
        if len(mins) != 3 or len(maxs) != 3:
            raise ValueError(
                f"Area {self.area_id!r}: mins and maxs must each have 3 components"
            )
        if not (
            all(np.isfinite(mins))
            and all(np.isfinite(maxs))
        ):
            raise ValueError(f"Area {self.area_id!r}: box coordinates must be finite")
        if any(mn > mx for mn, mx in zip(mins, maxs)):
            raise ValueError(
                f"Area {self.area_id!r}: mins {mins} must be <= maxs {maxs} per axis"
            )
        object.__setattr__(self, "mins", mins)
        object.__setattr__(self, "maxs", maxs)

    @property
    def min_array(self) -> np.ndarray:
        return np.asarray(self.mins, dtype=np.float64)

    @property
    def max_array(self) -> np.ndarray:
        return np.asarray(self.maxs, dtype=np.float64)

    def contains_physical(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Closed-interval mask for physical (scaled) coordinates."""
        mn = self.mins
        mx = self.maxs
        return (
            (x >= mn[0])
            & (x <= mx[0])
            & (y >= mn[1])
            & (y <= mx[1])
            & (z >= mn[2])
            & (z <= mx[2])
        )


@dataclass(frozen=True)
class MissingSource:
    """An unconfirmable source voxel / hierarchy branch.

    The reported voxel is the COPC :class:`VoxelKey` of the affected branch:

    * for a damaged point chunk, it is the chunk's own voxel key;
    * for a damaged / cyclic / impersonating hierarchy page referenced by an
      entry, it is the key of the reference whose represented branch cannot be
      trusted (the whole referenced page and its entries are excluded).

    ``byte_offset`` / ``byte_size`` locate the offending byte range in the
    source file (the chunk range, or the referenced hierarchy page range).
    """

    code: str
    reason: str
    level: int
    x: int
    y: int
    z: int
    byte_offset: Optional[int] = None
    byte_size: Optional[int] = None
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def voxel(self) -> Key:
        return (self.level, self.x, self.y, self.z)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "reason": self.reason,
            "voxel": {"level": self.level, "x": self.x, "y": self.y, "z": self.z},
            "byte_offset": self.byte_offset,
            "byte_size": self.byte_size,
            "details": dict(self.details),
        }


@dataclass
class AreaReview:
    """Result for one survey area."""

    area_id: AreaId
    area: ReviewArea
    points: ScaleAwarePointRecord
    complete: bool
    missing: Tuple[MissingSource, ...] = ()

    @property
    def point_count(self) -> int:
        return int(len(self.points))

    def to_dict(self, *, include_points: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "area_id": self.area_id,
            "box": {"min": list(self.area.mins), "max": list(self.area.maxs)},
            "point_count": self.point_count,
            "complete": self.complete,
            "missing": [m.to_dict() for m in self.missing],
        }
        if include_points:
            d["points"] = {
                "scales": list(map(float, self.points.scales)),
                "offsets": list(map(float, self.points.offsets)),
            }
        return d


@dataclass
class ReadRangeLedgerEntry:
    category: str  # "header_metadata" | "root_page" | "hierarchy_page" | "point_chunk"
    offset: int
    size: int
    key: Optional[Key] = None


@dataclass
class BatchReviewResult:
    """Outcome of :func:`batch_review` (or :meth:`BatchCopcReviewer.review`)."""

    source: Optional[str]
    areas: Tuple[ReviewArea, ...]
    results: Tuple[AreaReview, ...]
    header: LasHeader
    bytes_read: int
    ledger_bytes: int
    denominator_bytes: int
    ledger: Tuple[ReadRangeLedgerEntry, ...] = ()

    @property
    def by_id(self) -> Dict[AreaId, AreaReview]:
        return {r.area_id: r for r in self.results}

    def __getitem__(self, area_id: AreaId) -> AreaReview:
        return self.by_id[area_id]

    def __iter__(self):
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def get(self, area_id: AreaId, default: Any = None) -> Optional[AreaReview]:
        return self.by_id.get(area_id, default)

    def summary(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "area_count": len(self.areas),
            "bytes_read": self.bytes_read,
            "ledger_bytes": self.ledger_bytes,
            "denominator_bytes": self.denominator_bytes,
            "read_ratio": (self.bytes_read / self.denominator_bytes)
            if self.denominator_bytes
            else None,
            "areas": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# Input coercion
# ---------------------------------------------------------------------------

def _as_xyz3(value: Any, what: str, area_id: AreaId) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"Area {area_id!r}: {what} must be a 3-component coordinate sequence")
    try:
        seq = list(value)
    except TypeError as exc:
        raise ValueError(f"Area {area_id!r}: {what} is not a coordinate sequence") from exc
    if len(seq) != 3:
        raise ValueError(f"Area {area_id!r}: {what} must have 3 components, got {len(seq)}")
    try:
        return (float(seq[0]), float(seq[1]), float(seq[2]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Area {area_id!r}: {what} contains non-numeric coordinates") from exc


def _box_from_mapping(box: Mapping[str, Any], area_id: AreaId) -> ReviewArea:
    if "min" in box and "max" in box:
        mn = _as_xyz3(box["min"], "min", area_id)
        mx = _as_xyz3(box["max"], "max", area_id)
    elif "mins" in box and "maxs" in box:
        mn = _as_xyz3(box["mins"], "mins", area_id)
        mx = _as_xyz3(box["maxs"], "maxs", area_id)
    else:
        raise ValueError(
            f"Area {area_id!r}: mapping box must contain 'min'/'max' or 'mins'/'maxs'"
        )
    return ReviewArea(area_id, mn, mx)


def coerce_area(item: Any) -> ReviewArea:
    """Coerce one area specification into a :class:`ReviewArea`."""
    if isinstance(item, ReviewArea):
        return item

    # laspy Bounds-like objects (mins/maxs arrays).
    if hasattr(item, "mins") and hasattr(item, "maxs") and not isinstance(item, tuple):
        aid = getattr(item, "area_id", None)
        if aid is None:
            raise ValueError("Area specification with mins/maxs needs an explicit id")
        return ReviewArea(aid, _as_xyz3(item.mins, "mins", aid), _as_xyz3(item.maxs, "maxs", aid))

    if isinstance(item, Mapping):
        aid = item.get("id", item.get("area_id"))
        if aid is None:
            # Also accept a single-entry mapping ``{area_id: box}`` (the same
            # shape used for the whole collection when passed as a dict).
            if len(item) == 1:
                aid, box = next(iter(item.items()))
                return coerce_area((aid, box))
            raise ValueError("Mapping area must include a unique 'id' (or 'area_id')")
        box = item
        if "box" in item:
            box = item["box"]
        if isinstance(box, Mapping):
            area = _box_from_mapping(box, aid)
            return ReviewArea(aid, area.mins, area.maxs)
        if isinstance(box, ReviewArea):
            return ReviewArea(aid, box.mins, box.maxs)
        if hasattr(box, "mins") and hasattr(box, "maxs"):
            return ReviewArea(aid, _as_xyz3(box.mins, "mins", aid),
                              _as_xyz3(box.maxs, "maxs", aid))
        seq = list(box)
        if len(seq) == 6:
            return ReviewArea(aid, tuple(seq[0:3]), tuple(seq[3:6]))  # type: ignore[arg-type]
        if len(seq) == 2:
            return ReviewArea(
                aid,
                _as_xyz3(seq[0], "min", aid),
                _as_xyz3(seq[1], "max", aid),
            )
        raise ValueError(f"Area {aid!r}: cannot interpret box {box!r}")

    if isinstance(item, tuple) or isinstance(item, list):
        seq = list(item)
        # (id, ReviewArea)
        if len(seq) == 2 and isinstance(seq[1], ReviewArea):
            return ReviewArea(seq[0], seq[1].mins, seq[1].maxs)
        # (id, Bounds-like)
        if len(seq) == 2 and hasattr(seq[1], "mins") and hasattr(seq[1], "maxs"):
            b = seq[1]
            return ReviewArea(seq[0], _as_xyz3(b.mins, "mins", seq[0]),
                              _as_xyz3(b.maxs, "maxs", seq[0]))
        # (id, mapping box)
        if len(seq) == 2 and isinstance(seq[1], Mapping):
            area = _box_from_mapping(seq[1], seq[0])
            return ReviewArea(seq[0], area.mins, area.maxs)
        # (id, mins3, maxs3)
        if len(seq) == 3:
            aid, mn, mx = seq
            return ReviewArea(aid, _as_xyz3(mn, "mins", aid), _as_xyz3(mx, "maxs", aid))
        # (id, flat 6-tuple) or (id, sequence-of-2/3 ...)
        if len(seq) == 2:
            aid, box = seq
            if isinstance(box, (tuple, list)):
                bseq = list(box)
                if len(bseq) == 6:
                    return ReviewArea(aid, (float(bseq[0]), float(bseq[1]), float(bseq[2])),
                                      (float(bseq[3]), float(bseq[4]), float(bseq[5])))
                if len(bseq) == 2:
                    return ReviewArea(
                        aid,
                        _as_xyz3(bseq[0], "min", aid),
                        _as_xyz3(bseq[1], "max", aid),
                    )
                if len(bseq) == 3:
                    # Ambiguous: a single 3-vector cannot define a box.
                    raise ValueError(
                        f"Area {aid!r}: a box needs min and max corners; got one 3-vector"
                    )
            raise ValueError(f"Area {aid!r}: cannot interpret box {box!r}")
        # Bare (mins3, maxs3) without id is rejected: ids are mandatory.
        if len(seq) == 2:  # pragma: no cover - handled above
            raise ValueError("Each area must carry a unique id")
        raise ValueError(f"Cannot interpret area specification {item!r}")

    raise TypeError(f"Unsupported area specification type: {type(item).__name__}")


def coerce_areas(areas: Iterable[Any]) -> Tuple[ReviewArea, ...]:
    """Normalize and validate the area collection, enforcing unique ids."""
    if isinstance(areas, Mapping):
        raw_items: Iterable[Any] = list(areas.items())
    else:
        raw_items = list(areas)
    result: List[ReviewArea] = []
    seen: set = set()
    for raw in raw_items:
        area = coerce_area(raw)
        try:
            hash(area.area_id)
        except TypeError as exc:
            raise ValueError(f"Area id {area.area_id!r} must be hashable") from exc
        if area.area_id in seen:
            raise ValueError(f"Duplicate survey area id: {area.area_id!r}")
        seen.add(area.area_id)
        result.append(area)
    if not result:
        raise ValueError("At least one survey area is required")
    return tuple(result)


# ---------------------------------------------------------------------------
# Low-level source metering
# ---------------------------------------------------------------------------

class _MeteredSource:
    """Wrap an addressable binary stream and count bytes actually returned.

    Every byte counted here corresponds to bytes delivered by the underlying
    ``read`` calls; seek/tell do not transfer data and are not counted.
    """

    def __init__(self, stream: Any) -> None:
        self._inner = stream
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            data = self._inner.read()
        else:
            data = self._inner.read(size)
        if data is None:
            data = b""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise CopcBatchError(f"Source.read returned non-bytes data: {type(data)!r}")
        self.bytes_read += len(data)
        return bytes(data)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        return self._inner.seek(offset, whence)

    def tell(self) -> int:
        return self._inner.tell()

    def seekable(self) -> bool:
        seekable = getattr(self._inner, "seekable", None)
        if callable(seekable):
            return bool(seekable())
        return hasattr(self._inner, "seek") and hasattr(self._inner, "tell")

    def fileno(self) -> int:
        return self._inner.fileno()

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _open_source(source: Source) -> Tuple[_MeteredSource, bool, Optional[str]]:
    """Return (metered stream, owned_by_us, display_path)."""
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        fh = open(path, "rb")
        return _MeteredSource(fh), True, path
    if not (hasattr(source, "read") and hasattr(source, "seek") and hasattr(source, "tell")):
        raise CopcFileRejected(
            "source must be a local COPC file path or an addressable binary file object "
            "(with read/seek/tell)"
        )
    meter = _MeteredSource(source)
    if not meter.seekable():
        raise CopcFileRejected("binary file object source must be seekable/addressable")
    return meter, False, None


def _determine_file_size(stream: _MeteredSource) -> Optional[int]:
    try:
        return int(os.fstat(stream.fileno()).st_size)
    except Exception:
        pass
    try:
        current = stream.tell()
        stream.seek(0, io.SEEK_END)
        size = int(stream.tell())
        stream.seek(current, io.SEEK_SET)
        return size
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Hierarchy parsing / geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PEntry:
    key: Key
    offset: int
    byte_size: int
    point_count: int


def parse_page_bytes(data: bytes) -> List[PEntry]:
    if len(data) % ENTRY_SIZE != 0:
        raise ValueError(
            f"hierarchy page of {len(data)} bytes is not a whole number of "
            f"{ENTRY_SIZE}-byte entries"
        )
    entries: List[PEntry] = []
    for i in range(0, len(data), ENTRY_SIZE):
        level, kx, ky, kz, offset, byte_size, point_count = ENTRY_STRUCT.unpack_from(data, i)
        entries.append(
            PEntry((level, kx, ky, kz), int(offset), int(byte_size), int(point_count))
        )
    return entries


def key_bounds(key: Key, root_min: np.ndarray, root_max: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closed cube bounds of an octree voxel in source coordinates."""
    level, kx, ky, kz = key
    root_span = float(root_max[0] - root_min[0])
    if level <= 0:
        side = root_span
    else:
        try:
            divisor = 2.0 ** int(level)
        except OverflowError:
            divisor = float("inf")
        side = root_span / divisor if np.isfinite(divisor) and divisor > 0 else 0.0
    mn = root_min + np.array([kx * side, ky * side, kz * side], dtype=np.float64)
    mx = root_min + np.array(
        [(kx + 1) * side, (ky + 1) * side, (kz + 1) * side], dtype=np.float64
    )
    return mn, mx


def bounds_overlap_closed(
    mn1: np.ndarray, mx1: np.ndarray, mn2: np.ndarray, mx2: np.ndarray
) -> bool:
    return bool(np.all(mn1 <= mx2) and np.all(mx1 >= mn2))


def key_intersects_area(key: Key, area: ReviewArea, root_min: np.ndarray,
                        root_max: np.ndarray) -> bool:
    vmn, vmx = key_bounds(key, root_min, root_max)
    return bounds_overlap_closed(vmn, vmx, area.min_array, area.max_array)


def is_descendant_or_self(child: Key, ancestor: Key) -> bool:
    """Whether ``child`` key lies in the octree subtree rooted at ``ancestor``."""
    cl, cx, cy, cz = child
    al, ax, ay, az = ancestor
    if cl < al:
        return False
    if cx < 0 or cy < 0 or cz < 0 or ax < 0 or ay < 0 or az < 0:
        return False
    shift = cl - al
    # Coordinates are signed int32 in the file; octree coordinates are non
    # negative and fit the key level.  Python shifts make huge levels safe.
    return (cx >> shift) == ax and (cy >> shift) == ay and (cz >> shift) == az


# ---------------------------------------------------------------------------
# Planning tree (built before any point chunk is decoded)
# ---------------------------------------------------------------------------

@dataclass
class Fault:
    key: Key
    loc: ByteRange
    code: str
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Scope:
    """A trusted (or cycle-tainted) hierarchy page reached through one ref."""

    key: Key
    loc: ByteRange
    entries: Tuple[PEntry, ...]
    chunks: List["ChunkPlan"] = field(default_factory=list)
    children: List[Any] = field(default_factory=list)  # Scope | Fault
    tainted_cycle: bool = False


@dataclass(frozen=True)
class ChunkPlan:
    range_id: ByteRange
    keys: Tuple[Key, ...]
    point_count: int
    byte_size: int


class _PlanBuilder:
    """Walks the needed hierarchy once, with per-reference fault isolation."""

    def __init__(self, engine: "_BatchEngine", areas: Sequence[ReviewArea]) -> None:
        self.engine = engine
        self.areas = areas
        self.root_loc = engine.root_loc
        self.root_entries = engine.root_entries
        self.page_bytes_cache: Dict[ByteRange, bytes] = {}
        self.page_read_errors: Dict[ByteRange, Fault] = {}
        self.faults: List[Fault] = []
        self._fault_keys: set = set()

    def key_needed(self, key: Key) -> bool:
        for area in self.areas:
            if key_intersects_area(key, area, self.engine.root_min, self.engine.root_max):
                return True
        return False

    def add_fault(self, fault: Fault) -> None:
        # One unresolved source reference per (code, voxel, byte range); a
        # branch reached through equivalent paths is reported once.
        identity = (fault.code, fault.key, fault.loc)
        if identity in self._fault_keys:
            return
        self._fault_keys.add(identity)
        self.faults.append(fault)

    # -- page loading with read-once cache ----------------------------------

    def load_page_bytes(self, loc: ByteRange, ref_key: Key) -> Tuple[Optional[bytes], Optional[Fault]]:
        off, size = loc
        if loc in self.page_bytes_cache:
            return self.page_bytes_cache[loc], None
        if loc in self.page_read_errors:
            return None, self.page_read_errors[loc]

        file_size = self.engine.file_size
        if size <= 0:
            fault = Fault(
                ref_key, loc, PAGE_TRUNCATED,
                f"hierarchy page at offset {off} declares invalid size {size}",
                {"file_size": file_size},
            )
            self.page_read_errors[loc] = fault
            return None, fault
        if off < 0 or (file_size is not None and off > file_size):
            fault = Fault(
                ref_key, loc, PAGE_OUT_OF_BOUNDS,
                f"hierarchy page offset {off} is outside the source file (size {file_size})",
                {"file_size": file_size},
            )
            self.page_read_errors[loc] = fault
            return None, fault
        if file_size is not None and off + size > file_size:
            # The reference starts inside the file but its declared extent runs
            # past EOF: the page is cut off / truncated.
            available = max(0, file_size - off)
            fault = Fault(
                ref_key, loc, PAGE_TRUNCATED,
                f"hierarchy page at offset {off} declares {size} bytes but the file "
                f"only contains {available} byte(s) from that offset (truncated)",
                {"requested": size, "available": available, "file_size": file_size},
            )
            self.page_read_errors[loc] = fault
            return None, fault

        data = self.engine.read_range(
            off, size, category="hierarchy_page", key=ref_key
        )
        if len(data) < size:
            fault = Fault(
                ref_key, loc, PAGE_TRUNCATED,
                f"hierarchy page at offset {off} requested {size} bytes but only "
                f"{len(data)} could be read (truncated)",
                {"requested": size, "actual": len(data), "file_size": file_size},
            )
            self.page_read_errors[loc] = fault
            return None, fault
        if len(data) % ENTRY_SIZE != 0:
            fault = Fault(
                ref_key, loc, PAGE_TRUNCATED,
                f"hierarchy page at offset {off} has {len(data)} bytes, not a multiple "
                f"of the {ENTRY_SIZE}-byte entry size",
                {"actual": len(data)},
            )
            self.page_read_errors[loc] = fault
            return None, fault
        self.page_bytes_cache[loc] = data
        return data, None

    def validate_page(self, data: bytes, ref_key: Key, loc: ByteRange) -> Tuple[Optional[List[PEntry]], Optional[Fault]]:
        try:
            entries = parse_page_bytes(data)
        except ValueError as exc:
            return None, Fault(ref_key, loc, PAGE_MALFORMED, str(exc))
        if not entries:
            return None, Fault(
                ref_key, loc, PAGE_MALFORMED,
                f"hierarchy page at offset {loc[0]} contains no entries",
            )
        has_root_key = any(e.key == ref_key for e in entries)
        if not has_root_key:
            return None, Fault(
                ref_key, loc, PAGE_BRANCH_MISMATCH,
                f"hierarchy page referenced by branch {ref_key} at offset {loc[0]} "
                f"does not contain an entry for the referenced key itself",
                {"entry_keys": [e.key for e in entries[:16]]},
            )
        foreign = [e.key for e in entries if not is_descendant_or_self(e.key, ref_key)]
        if foreign:
            return None, Fault(
                ref_key, loc, PAGE_BRANCH_MISMATCH,
                f"hierarchy page referenced by branch {ref_key} at offset {loc[0]} "
                f"contains {len(foreign)} entry(ies) belonging to other branches "
                f"(e.g. {foreign[:4]})",
                {"foreign_keys": foreign[:16], "referenced_key": ref_key},
            )
        return entries, None

    # -- recursive, chain-aware resolution ---------------------------------

    def build_ref(self, ref_key: Key, loc: ByteRange,
                  chain: Tuple[ByteRange, ...], depth: int = 0) -> Any:
        """Resolve one pointer entry (pc == -1).

        Returns a :class:`Scope` when the referenced page is readable and
        trustworthy, or a :class:`Fault` describing why the branch is missing.
        ``chain`` is the stack of page locations currently being expanded
        (root page first).  A target location already on the chain is a cycle.
        """
        if depth > _MAX_HIERARCHY_DEPTH:
            return Fault(
                ref_key, loc, PAGE_MALFORMED,
                f"hierarchy reference chain for branch {ref_key} exceeds the "
                f"depth limit of {_MAX_HIERARCHY_DEPTH}; branch left unconfirmed",
            )
        if loc in chain:
            cycle_chain = list(chain[chain.index(loc):]) + [loc]
            fault = Fault(
                ref_key, loc, PAGE_CYCLE,
                f"cyclic hierarchy reference for branch {ref_key}: page location "
                f"{loc} is already on the resolution chain {cycle_chain}",
                {"cycle_chain": cycle_chain},
            )
            return fault

        data, load_fault = self.load_page_bytes(loc, ref_key)
        if load_fault is not None:
            # The cached read error is reported against this reference's key.
            return Fault(
                ref_key, loc, load_fault.code, load_fault.reason, dict(load_fault.details)
            )
        assert data is not None
        entries, invalid = self.validate_page(data, ref_key, loc)
        if invalid is not None:
            return invalid

        scope = Scope(key=ref_key, loc=loc, entries=tuple(entries))
        new_chain = chain + (loc,)
        # Deterministic traversal order regardless of how areas were submitted.
        for entry in sorted(entries, key=lambda e: e.key):
            if not self.key_needed(entry.key):
                continue
            if entry.point_count > 0:
                if entry.byte_size <= 0 or entry.offset < 0:
                    scope.children.append(Fault(
                        entry.key, (entry.offset, entry.byte_size), CHUNK_INVALID,
                        f"entry for voxel {entry.key} declares invalid byte range "
                        f"offset={entry.offset} size={entry.byte_size}",
                    ))
                    continue
                scope.chunks.append(ChunkPlan(
                    range_id=(entry.offset, entry.byte_size),
                    keys=(entry.key,),
                    point_count=int(entry.point_count),
                    byte_size=int(entry.byte_size),
                ))
            elif entry.point_count == 0:
                # Explicit empty node: no chunk, no uncertainty.
                continue
            elif entry.point_count == -1:
                scope.children.append(
                    self.build_ref(
                        entry.key, (entry.offset, entry.byte_size), new_chain,
                        depth=depth + 1,
                    )
                )
            else:
                scope.children.append(Fault(
                    entry.key, (entry.offset, entry.byte_size), ENTRY_INVALID,
                    f"entry for voxel {entry.key} has unsupported point_count="
                    f"{entry.point_count} (expected >= 0 or -1 page pointer)",
                ))
        return scope

    def build(self) -> Tuple[List[ChunkPlan], List[Fault], set]:
        """Build the whole needed plan.

        Returns the committed chunk plans, all faults and the set of page
        locations tainted by a cycle (their own direct entries are not trusted).
        """
        root_chunks: List[ChunkPlan] = []
        root_children: List[Any] = []
        for entry in sorted(self.root_entries, key=lambda e: e.key):
            if not self.key_needed(entry.key):
                continue
            if entry.point_count > 0:
                if entry.byte_size <= 0 or entry.offset < 0:
                    self.add_fault(Fault(
                        entry.key, (entry.offset, entry.byte_size), CHUNK_INVALID,
                        f"root page entry for voxel {entry.key} declares invalid byte "
                        f"range offset={entry.offset} size={entry.byte_size}",
                    ))
                    continue
                root_chunks.append(ChunkPlan(
                    (entry.offset, entry.byte_size), (entry.key,),
                    int(entry.point_count), int(entry.byte_size),
                ))
            elif entry.point_count == 0:
                continue
            elif entry.point_count == -1:
                root_children.append(
                    self.build_ref(entry.key, (entry.offset, entry.byte_size),
                                   chain=(self.root_loc,))
                )
            else:
                self.add_fault(Fault(
                    entry.key, (entry.offset, entry.byte_size), ENTRY_INVALID,
                    f"root page entry for voxel {entry.key} has unsupported "
                    f"point_count={entry.point_count}",
                ))

        # Walk the scope tree: collect faults and cycle-tainted page locs.
        tainted_locs: set = set()
        chunk_by_range: Dict[ByteRange, ChunkPlan] = {}

        def merge_chunk(plan: ChunkPlan) -> None:
            existing = chunk_by_range.get(plan.range_id)
            if existing is None:
                chunk_by_range[plan.range_id] = plan
            else:
                keys = tuple(dict.fromkeys(existing.keys + plan.keys))
                chunk_by_range[plan.range_id] = ChunkPlan(
                    plan.range_id, keys, existing.point_count, existing.byte_size
                )

        def commit_scope(scope: Scope) -> None:
            for child in scope.children:
                if isinstance(child, Fault):
                    self.add_fault(child)
                    if child.code == PAGE_CYCLE:
                        chain = child.details.get("cycle_chain", [])
                        for loc in chain:
                            tainted_locs.add(tuple(loc))
                else:
                    commit_scope(child)
            if scope.loc in tainted_locs:
                # The page participates in a reference cycle: none of its
                # entries may be trusted as a source of points.
                scope.tainted_cycle = True
                self.add_fault(Fault(
                    scope.key, scope.loc, PAGE_CYCLE,
                    f"hierarchy page for branch {scope.key} at offset {scope.loc[0]} "
                    f"is part of a cyclic reference; all its entries are excluded",
                    {"cycle_tainted": True},
                ))
                return
            for plan in scope.chunks:
                merge_chunk(plan)

        for child in root_children:
            if isinstance(child, Fault):
                self.add_fault(child)
                if child.code == PAGE_CYCLE:
                    for loc in child.details.get("cycle_chain", []):
                        tainted_locs.add(tuple(loc))
            else:
                commit_scope(child)

        for plan in root_chunks:
            merge_chunk(plan)

        # Faults emitted while building (e.g. malformed root entries) are already
        # in self.faults; tree faults were added during commit.
        chunks = sorted(chunk_by_range.values(), key=lambda p: (p.range_id[0], p.range_id[1]))
        return chunks, list(self.faults), tainted_locs


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class _BatchEngine:
    def __init__(
        self,
        source: Source,
        areas: Sequence[ReviewArea],
        *,
        source_label: Optional[str],
        max_points_per_chunk: int,
    ) -> None:
        self.areas = tuple(areas)
        self.source_label = source_label
        self.max_points_per_chunk = int(max_points_per_chunk)
        if lazrs is None:
            raise CopcBatchError(
                "COPC batch review requires the 'lazrs' package for LAZ decompression"
            )

        self.stream, self.owned, self.path = _open_source(source)
        self.file_size = _determine_file_size(self.stream)
        # A caller may reuse a file object positioned elsewhere; every batch
        # review is defined over the whole source from its beginning.
        self.stream.seek(0, io.SEEK_SET)
        self.ledger: List[ReadRangeLedgerEntry] = []
        self._laz_selection = DecompressionSelection.all().to_lazrs()

        self.header = self._read_and_validate_header()
        self.laszip_data = self._extract_laszip_vlr()
        self.info = self._extract_copc_info()
        self.root_min = self.info.center - self.info.halfsize
        self.root_max = self.info.center + self.info.halfsize
        self.root_loc = (int(self.info.hierarchy_root_offset),
                          int(self.info.hierarchy_root_size))
        self.root_entries = self._read_root_page()
        self.denominator_bytes = int(self.header.offset_to_point_data) + self.root_loc[1]

    # -- opening / validation (fatal for the whole input) -------------------

    def _reject(self, message: str, cause: Optional[BaseException] = None) -> CopcFileRejected:
        err = CopcFileRejected(message)
        if cause is not None:
            err.__cause__ = cause
        return err

    def _read_and_validate_header(self) -> LasHeader:
        try:
            header = LasHeader.read_from(self.stream)
        except CopcFileRejected:
            raise
        except Exception as exc:
            raise self._reject(
                f"cannot read LAS header of COPC input {self.source_label!r}: {exc}", exc
            )
        if (header.version.major, header.version.minor) != (
            SUPPORTED_VERSION_MAJOR,
            SUPPORTED_VERSION_MINOR,
        ):
            raise CopcFileRejected(
                f"unsupported LAS version {header.version}: this interface accepts "
                f"LAS 1.4 COPC files only"
            )
        pf_id = header.point_format.id
        if pf_id != SUPPORTED_POINT_FORMAT_ID:
            raise CopcFileRejected(
                f"unsupported point record format {pf_id}: this interface accepts the "
                f"standard LAS 1.4 point format 7 ({POINT_RECORD_SIZE}-byte records) only"
            )
        if header.point_format.size != POINT_RECORD_SIZE:
            raise CopcFileRejected(
                f"point format 7 record size is {header.point_format.size} bytes, expected "
                f"{POINT_RECORD_SIZE} (extra dimensions are out of scope)"
            )
        if list(header.point_format.extra_dimensions):
            raise CopcFileRejected(
                "point format 7 with extra bytes/dimensions is out of scope for this "
                "batch interface"
            )
        if not header.are_points_compressed:
            raise CopcFileRejected(
                "source is not a compressed LAZ/COPC file (point data compression flag unset)"
            )
        if not np.all(np.isfinite(header.scales)) or not np.all(np.isfinite(header.offsets)):
            raise CopcFileRejected("LAS header scales/offsets must be finite")
        return header

    def _extract_laszip_vlr(self) -> bytes:
        try:
            idx = self.header.vlrs.index("LasZipVlr")
            vlr = self.header.vlrs[idx]
            data = bytes(vlr.record_data)
        except Exception as exc:
            raise self._reject(
                "COPC input is missing a usable LasZip VLR required to decompress point chunks",
                exc,
            )
        if len(data) < 46:
            raise CopcFileRejected(
                f"LasZip VLR record data is too short ({len(data)} bytes)"
            )
        return data

    def _extract_copc_info(self) -> CopcInfoVlr:
        infos = [v for v in self.header.vlrs if isinstance(v, CopcInfoVlr)]
        if not infos:
            raise CopcFileRejected(
                "not a valid COPC 1.0 file: no COPC Info VLR (user_id='copc', record_id=1)"
            )
        info = infos[0]
        if not (np.all(np.isfinite(info.center)) and np.isfinite(info.halfsize)
                and np.isfinite(info.spacing)):
            raise CopcFileRejected("COPC Info VLR contains non-finite octree parameters")
        if info.halfsize <= 0:
            raise CopcFileRejected("COPC Info VLR halfsize must be positive")
        root_off = int(info.hierarchy_root_offset)
        root_size = int(info.hierarchy_root_size)
        if root_off < 0 or root_size <= 0:
            raise CopcFileRejected(
                f"COPC Info declares invalid root hierarchy location "
                f"offset={root_off} size={root_size}"
            )
        if self.file_size is not None and root_off + root_size > self.file_size:
            raise CopcFileRejected(
                f"COPC root hierarchy range [{root_off}, {root_off + root_size}) is outside "
                f"the file (size {self.file_size})"
            )
        return info

    def read_range(self, offset: int, size: int, category: str = "point_chunk",
                   key: Optional[Key] = None, ledger: bool = True) -> bytes:
        self.stream.seek(int(offset), io.SEEK_SET)
        data = self.stream.read(int(size))
        if ledger:
            self.ledger.append(ReadRangeLedgerEntry(category, int(offset), int(size), key))
        return data

    def _read_root_page(self) -> List[PEntry]:
        off, size = self.root_loc
        try:
            data = self.read_range(off, size, category="root_page",
                                   key=(0, 0, 0, 0))
        except CopcFileRejected:
            raise
        except Exception as exc:
            raise self._reject(f"cannot read COPC root hierarchy page at offset {off}: {exc}", exc)
        if len(data) != size:
            raise CopcFileRejected(
                f"COPC root hierarchy page at offset {off} is truncated: requested {size} "
                f"bytes, read {len(data)}"
            )
        if len(data) % ENTRY_SIZE != 0:
            raise CopcFileRejected(
                f"COPC root hierarchy page at offset {off} has {len(data)} bytes, not a "
                f"multiple of {ENTRY_SIZE}"
            )
        try:
            entries = parse_page_bytes(data)
        except ValueError as exc:
            raise self._reject(f"COPC root hierarchy page is illegal: {exc}")
        if not entries:
            raise CopcFileRejected("COPC root hierarchy page contains no entries")
        # NOTE: we do not require the literal (0,0,0,0) key here: minimal or
        # hand-crafted COPC fixtures may root their hierarchy at other keys,
        # and every root entry is traversed on its own geometry.  Structural
        # read/parse failures above are the fatal root-hierarchy conditions.
        return entries

    # -- chunk decoding -----------------------------------------------------

    def _decode_chunk(self, data: bytes, plan: ChunkPlan) -> np.ndarray:
        pc = plan.point_count
        size = plan.byte_size
        if pc <= 0:
            raise CopcBatchError(f"invalid chunk point count {pc}")
        if pc > self.max_points_per_chunk:
            raise CopcBatchError(
                f"chunk declares {pc} points, above the safety limit "
                f"{self.max_points_per_chunk} (set max_points_per_chunk to override)"
            )

        errors: List[str] = []

        # Strategy 1: explicit chunk table (the classic COPC layout used by
        # laspy's CopcReader and by the shipped COPC test files).
        try:
            out = np.zeros(pc * POINT_RECORD_SIZE, dtype=np.uint8)
            lazrs.decompress_points_with_chunk_table(
                data, self.laszip_data, out, [(pc, size)], self._laz_selection
            )
            if out.size == pc * POINT_RECORD_SIZE:
                return out
            errors.append(f"chunk-table output size {out.size} != {pc * POINT_RECORD_SIZE}")
        except Exception as exc:  # noqa: BLE001 - isolate every decoder failure
            errors.append(f"chunk-table: {type(exc).__name__}: {exc}")

        # Strategy 2: one-shot buffer codec (chunks produced via
        # lazrs.compress_points / laz::compress_buffer).
        try:
            outb = bytearray(pc * POINT_RECORD_SIZE)
            lazrs.decompress_points(data, self.laszip_data, outb, False)
            arr = np.frombuffer(outb, dtype=np.uint8)
            if arr.size == pc * POINT_RECORD_SIZE:
                return arr.copy()
            errors.append(f"one-shot output size {arr.size} != {pc * POINT_RECORD_SIZE}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"one-shot: {type(exc).__name__}: {exc}")

        # Strategy 3: chunk-table with the backend default selection/parallelism.
        try:
            out = np.zeros(pc * POINT_RECORD_SIZE, dtype=np.uint8)
            lazrs.decompress_points_with_chunk_table(
                data, self.laszip_data, out, [(pc, size)], None
            )
            if out.size == pc * POINT_RECORD_SIZE:
                return out
        except Exception as exc:  # noqa: BLE001
            errors.append(f"chunk-table-default: {type(exc).__name__}: {exc}")

        raise CopcBatchError("; ".join(errors) or "all decompression strategies failed")

    def _chunk_missing_faults(self, plan: ChunkPlan, code: str, reason: str,
                              details: Optional[Dict[str, Any]] = None) -> List[Fault]:
        return [
            Fault(key=k, loc=plan.range_id, code=code, reason=reason,
                  details=dict(details or {}))
            for k in plan.keys
        ]

    # -- main run -----------------------------------------------------------

    def run(self) -> BatchReviewResult:
        builder = _PlanBuilder(self, self.areas)
        plans, faults, _tainted = builder.build()

        # Index faults by the voxel key they affect; attribution to areas is a
        # pure geometry query done below, which keeps submission order out of
        # the result.
        area_parts: Dict[AreaId, List[np.ndarray]] = {a.area_id: [] for a in self.areas}
        chunk_faults: List[Fault] = []

        for plan in plans:
            off, size = plan.range_id
            if off < 0 or size <= 0:
                chunk_faults.extend(self._chunk_missing_faults(
                    plan, CHUNK_INVALID,
                    f"point chunk for voxel(s) {list(plan.keys)} has invalid range "
                    f"offset={off} size={size}",
                ))
                continue
            if self.file_size is not None and off > self.file_size:
                chunk_faults.extend(self._chunk_missing_faults(
                    plan, CHUNK_OUT_OF_BOUNDS,
                    f"point chunk for voxel(s) {list(plan.keys)} starts at offset {off} "
                    f"beyond end of file (size {self.file_size})",
                    {"file_size": self.file_size},
                ))
                continue
            # If the declared extent runs past EOF, only the bytes actually
            # present are read; the short-read check below reports truncation.
            read_size = size
            if self.file_size is not None and off + size > self.file_size:
                read_size = max(0, self.file_size - off)
            try:
                data = self.read_range(off, read_size, category="point_chunk",
                                       key=plan.keys[0])
            except Exception as exc:  # noqa: BLE001
                chunk_faults.extend(self._chunk_missing_faults(
                    plan, CHUNK_TRUNCATED,
                    f"could not read point chunk at offset {off} size {size}: {exc}",
                ))
                continue
            if len(data) < size:
                chunk_faults.extend(self._chunk_missing_faults(
                    plan, CHUNK_TRUNCATED,
                    f"point chunk at offset {off} declared {size} bytes but only "
                    f"{len(data)} could be read (truncated)",
                    {"requested": size, "actual": len(data)},
                ))
                continue
            try:
                raw = self._decode_chunk(data, plan)
            except Exception as exc:  # noqa: BLE001 - bad chunk must not kill the batch
                chunk_faults.extend(self._chunk_missing_faults(
                    plan, CHUNK_DECOMPRESS_FAILED,
                    f"point chunk at offset {off} ({size} bytes, declared "
                    f"{plan.point_count} points) could not be fully decompressed: {exc}",
                ))
                continue

            # Decode coordinate words and filter per area in source coordinates.
            n = plan.point_count
            words = raw.view("<i4").reshape(n, POINT_RECORD_SIZE // 4)
            xi = words[:, 0].astype(np.float64) * self.header.scales[0] + self.header.offsets[0]
            yi = words[:, 1].astype(np.float64) * self.header.scales[1] + self.header.offsets[1]
            zi = words[:, 2].astype(np.float64) * self.header.scales[2] + self.header.offsets[2]
            rows = raw.reshape(n, POINT_RECORD_SIZE)

            for area in self.areas:
                if not any(
                    key_intersects_area(k, area, self.root_min, self.root_max)
                    for k in plan.keys
                ):
                    continue
                mask = area.contains_physical(xi, yi, zi)
                if np.any(mask):
                    area_parts[area.area_id].append(np.ascontiguousarray(rows[mask]))

        all_faults = list(faults) + chunk_faults

        results: List[AreaReview] = []
        for area in self.areas:
            missing: List[MissingSource] = []
            for fault in all_faults:
                if key_intersects_area(fault.key, area, self.root_min, self.root_max):
                    missing.append(MissingSource(
                        code=fault.code,
                        reason=fault.reason,
                        level=fault.key[0], x=fault.key[1], y=fault.key[2], z=fault.key[3],
                        byte_offset=fault.loc[0], byte_size=fault.loc[1],
                        details=fault.details,
                    ))
            missing = tuple(sorted(
                missing,
                key=lambda m: (m.code, m.level, m.x, m.y, m.z,
                               m.byte_offset if m.byte_offset is not None else -1,
                               m.byte_size if m.byte_size is not None else -1, m.reason),
            ))
            # De-duplicate identical reports (same branch may be reached via
            # equivalent tree paths in adversarial files).
            deduped: List[MissingSource] = []
            seen_m: set = set()
            for m in missing:
                ident = (m.code, m.voxel, m.byte_offset, m.byte_size, m.reason)
                if ident in seen_m:
                    continue
                seen_m.add(ident)
                deduped.append(m)

            parts = area_parts[area.area_id]
            if parts:
                area_raw = np.concatenate(parts, axis=0)
                flat = np.ascontiguousarray(area_raw).reshape(-1)
                packed = PackedPointRecord.from_buffer(flat, self.header.point_format)
                points = ScaleAwarePointRecord(
                    packed.array, self.header.point_format,
                    self.header.scales, self.header.offsets,
                )
            else:
                points = ScaleAwarePointRecord.empty(header=self.header)

            results.append(AreaReview(
                area_id=area.area_id,
                area=area,
                points=points,
                complete=len(deduped) == 0,
                missing=tuple(deduped),
            ))

        ledger_bytes = sum(e.size for e in self.ledger)
        # Denominator used by the read-budget contract: header + VLR/common
        # metadata region (as prefetched by LasHeader) plus every distinct
        # hierarchy page and every intersecting chunk counted once.
        distinct_page_bytes = 0
        seen_page_ranges: set = set()
        for e in self.ledger:
            if e.category in ("root_page", "hierarchy_page") and e.offset is not None:
                rid = (e.offset, e.size)
                if rid not in seen_page_ranges:
                    seen_page_ranges.add(rid)
                    distinct_page_bytes += e.size
        distinct_chunk_bytes = sum(p.byte_size for p in plans)
        denominator = (
            int(self.header.offset_to_point_data)
            + distinct_page_bytes
            + distinct_chunk_bytes
        )

        return BatchReviewResult(
            source=self.source_label,
            areas=self.areas,
            results=tuple(results),
            header=self.header,
            bytes_read=int(self.stream.bytes_read),
            ledger_bytes=int(ledger_bytes),
            denominator_bytes=int(denominator),
            ledger=tuple(self.ledger),
        )

    def close(self) -> None:
        if self.owned:
            try:
                self.stream.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Public facade
# ---------------------------------------------------------------------------

class BatchCopcReviewer:
    """Reusable handle for batch review of one COPC source.

    The source is opened (or wrapped) on construction; :meth:`review` runs one
    batch over a collection of areas.  Use as a context manager when passing a
    path so the file handle is closed::

        with BatchCopcReviewer("valley.copc.laz") as reviewer:
            result = reviewer.review([(1, (0, 0, 0), (10, 10, 10)), ...])

    When a binary file object is supplied it is never closed by the reviewer.
    """

    def __init__(
        self,
        source: Source,
        *,
        max_points_per_chunk: int = 2_000_000,
    ) -> None:
        self.source = source
        self.max_points_per_chunk = max_points_per_chunk
        self._label = source if isinstance(source, (str, os.PathLike)) else None

    @classmethod
    def open(cls, source: Source, **kwargs: Any) -> "BatchCopcReviewer":
        return cls(source, **kwargs)

    def review(self, areas: Iterable[Any]) -> BatchReviewResult:
        normalized = coerce_areas(areas)
        engine = _BatchEngine(
            self.source,
            normalized,
            source_label=os.fspath(self.source)
            if isinstance(self.source, (str, os.PathLike)) else None,
            max_points_per_chunk=self.max_points_per_chunk,
        )
        try:
            return engine.run()
        finally:
            # The engine owns the meter wrapper; close only path-opened handles.
            engine.close()

    def __enter__(self) -> "BatchCopcReviewer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Path-based handles are closed per review(); nothing persistent here.
        return None


def batch_review(
    source: Source,
    areas: Iterable[Any],
    *,
    max_points_per_chunk: int = 2_000_000,
) -> BatchReviewResult:
    """Batch-review a COPC 1.0 file against multiple numbered 3-D boxes.

    Parameters
    ----------
    source:
        A local COPC 1.0 file path (``str``/``os.PathLike``) or an addressable
        binary file object exposing ``read/seek/tell`` (for example a file
        opened in ``"rb"`` or a metering wrapper around one).  The source is
        only read and is never modified.
    areas:
        A collection of uniquely numbered closed 3-D boxes.  Accepted forms
        include:

        * :class:`ReviewArea` instances;
        * ``(id, min_xyz, max_xyz)`` tuples/lists;
        * ``(id, (x0, y0, z0, x1, y1, z1))`` flat boxes;
        * ``{id: (min_xyz, max_xyz)}`` mappings;
        * mappings with ``{"id": ..., "min": [...], "max": [...]}``;
        * ``(id, laspy.Bounds)`` pairs.

        Coordinates are in the source file coordinate system; points on a box
        face are included.
    max_points_per_chunk:
        Safety cap on the declared point count of a single chunk.  A chunk
        declaring more points is reported as unconfirmable instead of
        allocating an unbounded buffer.

    Returns
    -------
    BatchReviewResult
        One :class:`AreaReview` per area in submission order (also indexable by
        area id via ``result[area_id]``).  Each review carries the verifiable
        points as a scale-aware point-7 record, ``complete`` and the tuple of
        :class:`MissingSource` reports.  ``bytes_read`` is the total number of
        bytes transferred from the source from opening through the finished
        batch (repeated reads included).

    Raises
    ------
    CopcFileRejected
        If the header, COPC metadata or root hierarchy is missing/illegal or
        the file is outside the supported LAS 1.4 format-7 scope.
    ValueError
        If the area collection is empty, ids are duplicated or a box is
        malformed.
    CopcBatchError
        If the lazrs backend is unavailable.
    """
    return BatchCopcReviewer(
        source, max_points_per_chunk=max_points_per_chunk
    ).review(areas)


# Convenience aliases with the same contract.
batch_query_copc = batch_review
review_copc_batch = batch_review
batch_review_copc = batch_review
copc_batch_review = batch_review
batch_query = batch_review
query_copc_batch = batch_review
BatchCopcQueryReader = BatchCopcReviewer
CopcBatchReader = BatchCopcReviewer
CopcBatchReviewer = BatchCopcReviewer
BatchReviewer = BatchCopcReviewer

__all__ = [
    "AreaReview",
    "BatchCopcReviewer",
    "BatchCopcQueryReader",
    "BatchReviewResult",
    "BatchReviewer",
    "CopcBatchError",
    "CopcBatchReader",
    "CopcBatchReviewer",
    "CopcFileRejected",
    "MissingSource",
    "ReadRangeLedgerEntry",
    "ReviewArea",
    "batch_review",
    "batch_query",
    "batch_query_copc",
    "batch_review_copc",
    "copc_batch_review",
    "query_copc_batch",
    "review_copc_batch",
    "coerce_areas",
    "coerce_area",
    "key_bounds",
    "parse_page_bytes",
]
