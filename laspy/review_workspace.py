"""Durable local review workspace for uncompressed LAS 1.4 (point format 6).

This module implements a small, single-process, multi-caller review workspace
that keeps the original LAS file immutable while reviewers stage and confirm
per-point corrections to two fields:

* ``classification`` (the LAS 1.4 standard 8-bit classification), and
* ``withheld`` (the point-format-6 withheld bit).

Design summary
--------------

The source LAS is opened read-only and is never modified.  Confirmed
corrections are stored as an append-only journal of small binary records next
to a compacted overlay.  Readers materialise the confirmed overlay when they
open a view, which gives every transaction a stable snapshot:

* a :class:`Correction` sees the confirmed version captured when it was
  opened, plus its own staged changes;
* a :class:`ReadTransaction` sees the version captured when it was opened;
* a named :class:`Snapshot` is materialised as its own small immutable file,
  so it survives restarts and does not depend on journal segments that
  compaction may later delete.

Confirmation is optimistic but tracks *writes*, not final values.  Each
confirmed field write bumps a per-``(point index, field)`` sequence number.
A correction is rejected as a whole if any field it wants to write was written
by a later confirmed correction, even if that later correction restored the
original value.

Crash safety
------------

Commits are framed records with a CRC appended to the journal and are fsynced
before :meth:`Correction.commit` returns.  A torn trailing record is ignored
and truncated away when the workspace is reopened; records before it remain
intact.  Compaction builds a new base overlay and journal segment, fsyncs
both, and only then atomically replaces the manifest.  Leftover temporary /
unreferenced files are cleaned up on the next open.  Snapshot files are
fsynced before their registration is made durable in the manifest.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import time
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from .errors import LaspyException
from .header import LasHeader
from .point import dims

__all__ = [
    "Conflict",
    "ConflictError",
    "CommitInfo",
    "CompactionInfo",
    "Correction",
    "InvalidSource",
    "PointValues",
    "ReadTransaction",
    "ReviewWorkspace",
    "ReviewWorkspaceError",
    "Snapshot",
    "SnapshotExists",
    "SnapshotInfo",
    "SourceChanged",
    "WorkspaceClosed",
    "WorkspaceCorrupted",
    "WorkspaceExists",
    "WorkspaceInUse",
    "WorkspaceNotFound",
    "create_review_workspace",
    "get_review_workspace",
    "create_workspace",
    "open_workspace",
    "workspace_disk_usage",
    "workspace_storage",
    "open_review_workspace",
]

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

CLASSIFICATION = "classification"
WITHHELD = "withheld"
SUPPORTED_VERSION = (1, 4)
SUPPORTED_POINT_FORMAT_ID = 6
SUPPORTED_POINT_SIZE = 30

WORKSPACE_FORMAT = "laspy-review-workspace"
WORKSPACE_FORMAT_VERSION = 1
_MANIFEST_NAME = "review-workspace.json"

_OVERLAY_MAGIC = b"RVWOVL01"
_OVERLAY_HEADER = struct.Struct("<8sBQQH")
_OVERLAY_KIND_BASE = 1
_OVERLAY_KIND_SNAPSHOT = 2
_OVERLAY_TRAILER = struct.Struct("<I")

_RECORD_MAGIC = b"RVWJ"
_RECORD_HEADER = struct.Struct("<4sI")
_RECORD_TRAILER = struct.Struct("<I")
_RECORD_BODY = struct.Struct("<QI")  # seq, point count
_MAX_RECORD_BYTES = 1 << 31

# File-name prefixes used by the workspace.  Names are deliberately specific
# so that source LAS files or unrelated files sharing the directory are never
# removed by orphan cleanup.
_BASE_PREFIX = "rvw-base-"
_JOURNAL_PREFIX = "rvw-journal-"
_SNAPSHOT_PREFIX = "rvw-snapshot-"
_TMP_PREFIX = "rvw-tmp-"
_OVERLAY_SUFFIX = ".ovl"
_JOURNAL_SUFFIX = ".log"

_MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReviewWorkspaceError(LaspyException):
    """Base class for review workspace errors."""


class InvalidSource(ReviewWorkspaceError):
    """The source is not a fixed uncompressed LAS 1.4 point-format-6 file."""


class SourceChanged(ReviewWorkspaceError):
    """The source file changed since the workspace was created."""


class WorkspaceExists(ReviewWorkspaceError):
    """A workspace manifest already exists at the requested directory."""


class WorkspaceNotFound(ReviewWorkspaceError):
    """No readable workspace manifest exists at the requested directory."""


class WorkspaceCorrupted(ReviewWorkspaceError):
    """A durable workspace file is missing, malformed or fails its checksum."""


class WorkspaceClosed(ReviewWorkspaceError):
    """The workspace or one of its transactions has been closed."""


class WorkspaceInUse(ReviewWorkspaceError):
    """Another process currently owns this workspace."""


class SnapshotExists(ReviewWorkspaceError):
    """A snapshot with this name is already registered."""


class ConflictError(ReviewWorkspaceError):
    """A correction was rejected as a whole.

    ``conflicts`` is a sorted tuple of :class:`Conflict` values giving every
    point index and field whose field was written by another confirmed
    correction after this correction was opened.
    """

    def __init__(self, conflicts: Iterable["Conflict"]) -> None:
        self.conflicts: Tuple[Conflict, ...] = tuple(conflicts)
        if self.conflicts:
            shown = ", ".join(
                f"point {c.point_index} field {c.field}" for c in self.conflicts[:8]
            )
            if len(self.conflicts) > 8:
                shown += f", ... ({len(self.conflicts)} total)"
            message = f"correction rejected due to write conflicts: {shown}"
        else:  # pragma: no cover - only constructed with conflicts
            message = "correction rejected due to write conflicts"
        super().__init__(message)


class Conflict(NamedTuple):
    """One conflicting ``(point index, field)`` pair."""

    point_index: int
    field: str

    @property
    def index(self) -> int:
        """Alias for :attr:`point_index`."""
        return self.point_index


# ---------------------------------------------------------------------------
# Small value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PointValues:
    """Point field values returned by a read.

    All three arrays have the same length and follow the requested point-index
    order.  ``indices`` are zero-based point numbers in the source LAS.
    """

    indices: np.ndarray
    classification: np.ndarray
    withheld: np.ndarray

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    @property
    def point_indices(self) -> np.ndarray:
        """Alias for :attr:`indices`."""
        return self.indices


@dataclass(frozen=True)
class CommitInfo:
    """Result of a successfully confirmed correction."""

    seq: int
    point_count: int
    fields: Tuple[str, ...]


@dataclass(frozen=True)
class SnapshotInfo:
    """A registered, named, read-only snapshot."""

    name: str
    seq: int
    point_count: int
    file: str

    @property
    def path(self) -> str:
        """Snapshot file name (relative to the workspace directory)."""
        return self.file


@dataclass(frozen=True)
class CompactionInfo:
    """Result of :meth:`ReviewWorkspace.compact`."""

    seq: int
    generation: int
    point_count: int
    journal_records: int


# ---------------------------------------------------------------------------
# Durable file primitives
# ---------------------------------------------------------------------------


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:  # pragma: no cover - defensive
            raise OSError("short write while persisting workspace data")
        view = view[written:]


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:  # pragma: no cover - exotic platforms
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - e.g. directory fsync unsupported
        pass
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes, *, mode: int = 0o644) -> None:
    """Write ``data`` to ``path`` via a fsynced temporary file and rename."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp), str(path))
        _fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    data = json.dumps(obj, sort_keys=True, indent=2).encode("utf-8")
    _atomic_write(path, data)


def _read_bytes(path: Path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# Overlay file format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OverlayData:
    kind: int
    seq: int
    name: str
    indices: np.ndarray  # uint64, strictly increasing
    classification: np.ndarray  # uint8
    withheld: np.ndarray  # uint8 (0/1)


def _write_overlay_file(
    path: Path,
    *,
    kind: int,
    seq: int,
    name: str,
    indices: np.ndarray,
    classification: np.ndarray,
    withheld: np.ndarray,
) -> None:
    name_bytes = name.encode("utf-8")
    header = _OVERLAY_HEADER.pack(
        _OVERLAY_MAGIC, int(kind), int(seq), int(indices.size), len(name_bytes)
    )
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        crc = zlib.crc32(header)
        _write_all(fd, header)
        if name_bytes:
            _write_all(fd, name_bytes)
            crc = zlib.crc32(name_bytes, crc)
        for array in (indices, classification, withheld):
            raw = np.ascontiguousarray(array).tobytes()
            _write_all(fd, raw)
            crc = zlib.crc32(raw, crc)
        _write_all(fd, _OVERLAY_TRAILER.pack(crc & 0xFFFFFFFF))
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_overlay_file(
    path: Path,
    *,
    expected_kind: Optional[int] = None,
    expected_name: Optional[str] = None,
) -> _OverlayData:
    try:
        data = _read_bytes(path)
    except FileNotFoundError as exc:
        raise WorkspaceCorrupted(f"workspace file is missing: {path}") from exc
    except OSError as exc:
        raise WorkspaceCorrupted(f"cannot read workspace file {path}: {exc}") from exc

    header_size = _OVERLAY_HEADER.size
    if len(data) < header_size + _OVERLAY_TRAILER.size:
        raise WorkspaceCorrupted(f"truncated workspace file: {path}")
    magic, kind, seq, count, name_len = _OVERLAY_HEADER.unpack_from(data, 0)
    if magic != _OVERLAY_MAGIC:
        raise WorkspaceCorrupted(f"bad magic in workspace file: {path}")
    if expected_kind is not None and kind != expected_kind:
        raise WorkspaceCorrupted(f"wrong kind in workspace file: {path}")
    name_start = header_size
    arrays_start = name_start + name_len
    expected_size = arrays_start + count * 8 + count + count + _OVERLAY_TRAILER.size
    if expected_size != len(data):
        raise WorkspaceCorrupted(
            f"wrong length for workspace file {path}: "
            f"expected {expected_size}, found {len(data)}"
        )
    expected_crc = _OVERLAY_TRAILER.unpack_from(data, len(data) - 4)[0]
    actual_crc = zlib.crc32(data[:-4]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise WorkspaceCorrupted(f"checksum mismatch in workspace file: {path}")
    try:
        name = data[name_start:arrays_start].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WorkspaceCorrupted(f"invalid snapshot name in {path}") from exc
    if expected_name is not None and name != expected_name:
        raise WorkspaceCorrupted(
            f"snapshot name mismatch in {path}: {name!r} != {expected_name!r}"
        )
    indices = np.frombuffer(
        data, dtype="<u8", count=count, offset=arrays_start
    ).copy()
    cls_start = arrays_start + count * 8
    classification = np.frombuffer(
        data, dtype=np.uint8, count=count, offset=cls_start
    ).copy()
    wh_start = cls_start + count
    withheld = np.frombuffer(
        data, dtype=np.uint8, count=count, offset=wh_start
    ).copy()
    if count:
        if np.any(indices[1:] <= indices[:-1]):
            raise WorkspaceCorrupted(f"unsorted point indices in {path}")
        if np.any(withheld > 1):
            raise WorkspaceCorrupted(f"invalid withheld values in {path}")
    return _OverlayData(
        kind=kind,
        seq=int(seq),
        name=name,
        indices=indices,
        classification=classification,
        withheld=withheld,
    )


# ---------------------------------------------------------------------------
# Journal records
# ---------------------------------------------------------------------------


@dataclass
class _CommitRecord:
    seq: int
    indices: np.ndarray  # int64
    masks: np.ndarray  # uint8, bit0 class, bit1 withheld
    classification: np.ndarray  # uint8, value per point (0 if absent)
    withheld: np.ndarray  # uint8, value per point (0 if absent)
    start_offset: int = 0
    end_offset: int = 0


def _encode_commit_record(
    seq: int,
    indices: np.ndarray,
    masks: np.ndarray,
    classification: np.ndarray,
    withheld: np.ndarray,
) -> bytes:
    count = int(indices.size)
    body = _RECORD_BODY.pack(int(seq), count)
    arrays = (
        np.ascontiguousarray(indices, dtype="<u8").tobytes()
        + np.ascontiguousarray(masks, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(classification, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(withheld, dtype=np.uint8).tobytes()
    )
    payload = body + arrays
    return (
        _RECORD_HEADER.pack(_RECORD_MAGIC, len(payload))
        + payload
        + _RECORD_TRAILER.pack(zlib.crc32(payload) & 0xFFFFFFFF)
    )


def _decode_commit_payload(payload: bytes, point_count: int) -> _CommitRecord:
    if len(payload) < _RECORD_BODY.size:
        raise WorkspaceCorrupted("truncated commit record")
    seq, count = _RECORD_BODY.unpack_from(payload, 0)
    start = _RECORD_BODY.size
    expected = start + count * 8 + count + count + count
    if expected != len(payload):
        raise WorkspaceCorrupted("wrong commit record length")
    if count > point_count:
        raise WorkspaceCorrupted("commit record references too many points")
    indices = np.frombuffer(payload, dtype="<u8", count=count, offset=start).astype(
        np.int64
    )
    pos = start + count * 8
    masks = np.frombuffer(payload, dtype=np.uint8, count=count, offset=pos).copy()
    pos += count
    classification = np.frombuffer(
        payload, dtype=np.uint8, count=count, offset=pos
    ).copy()
    pos += count
    withheld = np.frombuffer(payload, dtype=np.uint8, count=count, offset=pos).copy()
    if count:
        if np.any(indices < 0) or np.any(indices >= point_count):
            raise WorkspaceCorrupted("commit record contains an out-of-range point")
        if np.any((masks & 0b11) != masks):
            raise WorkspaceCorrupted("commit record contains an unknown field mask")
        if np.any(withheld > 1):
            raise WorkspaceCorrupted("commit record contains an invalid withheld value")
    return _CommitRecord(
        seq=int(seq),
        indices=indices,
        masks=masks,
        classification=classification,
        withheld=withheld,
    )


def _scan_journal(
    path: Path, point_count: int
) -> Tuple[List[_CommitRecord], int]:
    """Scan the append-only journal, returning valid records and valid length.

    An incomplete or corrupt record at the tail is treated as a torn write and
    ignored.  Its trailing bytes are later truncated by the workspace.
    """
    try:
        data = _read_bytes(path)
    except FileNotFoundError as exc:
        raise WorkspaceCorrupted(f"journal file is missing: {path}") from exc
    except OSError as exc:
        raise WorkspaceCorrupted(f"cannot read journal {path}: {exc}") from exc

    records: List[_CommitRecord] = []
    pos = 0
    while pos < len(data):
        record_start = pos
        try:
            if len(data) - pos < _RECORD_HEADER.size:
                break
            magic, payload_len = _RECORD_HEADER.unpack_from(data, pos)
            if magic != _RECORD_MAGIC or payload_len > _MAX_RECORD_BYTES:
                break
            end = pos + _RECORD_HEADER.size + payload_len + _RECORD_TRAILER.size
            if end > len(data):
                break
            payload = data[
                pos + _RECORD_HEADER.size : pos + _RECORD_HEADER.size + payload_len
            ]
            expected_crc = _RECORD_TRAILER.unpack_from(
                data, pos + _RECORD_HEADER.size + payload_len
            )[0]
            if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
                break
            record = _decode_commit_payload(payload, point_count)
        except WorkspaceCorrupted:
            # A structurally invalid record only ever comes from a torn or
            # damaged tail; everything before it stays valid.
            break
        except (struct.error, ValueError):  # pragma: no cover - defensive
            break
        pos = record_start
        record.start_offset = pos
        record.end_offset = end
        records.append(record)
        pos = end

    previous_seq = -1
    for record in records:
        if record.seq <= previous_seq:
            raise WorkspaceCorrupted("journal commit sequence numbers are not increasing")
        previous_seq = record.seq
    return records, pos


# ---------------------------------------------------------------------------
# Source LAS
# ---------------------------------------------------------------------------


class _Source:
    """Read-only view of the fixed source LAS file."""

    def __init__(self, path: Union[str, os.PathLike[str]]) -> None:
        self.path = Path(path).expanduser().resolve()
        try:
            with open(self.path, "rb") as fh:
                stat = os.fstat(fh.fileno())
                header = LasHeader.read_from(fh, read_evlrs=False)
        except FileNotFoundError as exc:
            raise InvalidSource(f"source LAS file does not exist: {path}") from exc
        except OSError as exc:
            raise InvalidSource(f"cannot open source LAS {path}: {exc}") from exc

        version = (header.version.major, header.version.minor)
        problems: List[str] = []
        if version != SUPPORTED_VERSION:
            problems.append(f"LAS version {header.version} is not 1.4")
        if header.are_points_compressed:
            problems.append("compressed LAZ sources are not supported")
        if header.point_format.id != SUPPORTED_POINT_FORMAT_ID:
            problems.append(
                f"point format {header.point_format.id} is not standard format 6"
            )
        if header.point_format.size != SUPPORTED_POINT_SIZE:
            problems.append(
                f"point record size {header.point_format.size} is not {SUPPORTED_POINT_SIZE}"
            )
        if header.point_format.num_extra_bytes:
            problems.append("extra point dimensions are not supported")
        end_of_points = header.offset_to_point_data + (
            header.point_count * header.point_format.size
        )
        if end_of_points > stat.st_size:
            problems.append(
                f"source is truncated: points end at {end_of_points}, "
                f"file size is {stat.st_size}"
            )
        if problems:
            raise InvalidSource(
                f"{self.path} is outside the supported review-source scope: "
                + "; ".join(problems)
            )

        self.header = header
        self.size = int(stat.st_size)
        self.point_count = int(header.point_count)
        self.point_format_id = int(header.point_format.id)
        self.point_size = int(header.point_format.size)
        self.offset_to_point_data = int(header.offset_to_point_data)
        self.version = version
        self.scales = [float(v) for v in header.scales]
        self.offsets = [float(v) for v in header.offsets]

        dtype = header.point_format.dtype()
        # Field offsets are derived from laspy's own point format definition
        # rather than hard-coded, but the scope check above pins it to the
        # standard 30-byte layout.
        self._class_offset = int(dtype.fields[CLASSIFICATION][1])
        self._flags_offset = int(dtype.fields["classification_flags"][1])
        _, withheld_subfield = dims.get_sub_fields_dict(
            SUPPORTED_POINT_FORMAT_ID
        )[WITHHELD]
        self._withheld_mask = int(withheld_subfield.mask)
        self._dtype = dtype

        if self.point_count:
            self._array: Optional[np.ndarray] = np.memmap(
                str(self.path),
                dtype=dtype,
                mode="r",
                offset=self.offset_to_point_data,
                shape=(self.point_count,),
            )
        else:
            self._array = None
        self._classification = (
            None if self._array is None else self._array[CLASSIFICATION]
        )
        self._flags = (
            None if self._array is None else self._array["classification_flags"]
        )

    def fingerprint(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "size": self.size,
            "version": f"{self.version[0]}.{self.version[1]}",
            "point_format_id": self.point_format_id,
            "point_size": self.point_size,
            "point_count": self.point_count,
            "offset_to_point_data": self.offset_to_point_data,
            "scales": self.scales,
            "offsets": self.offsets,
        }

    def _require_open(self) -> None:
        if self._array is None and self.point_count:
            raise WorkspaceClosed(
                "the source mapping was released when the workspace was closed"
            )

    def classification(self, indices: np.ndarray) -> np.ndarray:
        if indices.size == 0:
            return np.empty(0, dtype=np.uint8)
        self._require_open()
        if self._classification is None:  # pragma: no cover - empty source
            raise IndexError("point index out of range for an empty source")
        return np.asarray(self._classification[indices], dtype=np.uint8).copy()

    def withheld(self, indices: np.ndarray) -> np.ndarray:
        if indices.size == 0:
            return np.empty(0, dtype=bool)
        self._require_open()
        if self._flags is None:  # pragma: no cover - empty source
            raise IndexError("point index out of range for an empty source")
        return (
            (np.asarray(self._flags[indices], dtype=np.uint8) & self._withheld_mask)
            != 0
        )

    def close(self) -> None:
        self._classification = None
        self._flags = None
        self._array = None


# ---------------------------------------------------------------------------
# Vectorised overlay application
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Sorted sparse overlay
# ---------------------------------------------------------------------------


class _Overlay:
    """Sparse, sorted map ``point index -> (classification, withheld)``.

    Either field may be absent.  When applied to an array of point values,
    absent fields leave the underlying value untouched, present fields
    overwrite it.  Lookups use :func:`numpy.searchsorted` over a sorted copy
    of the keys, so applying an overlay to millions of points is vectorised.
    """

    __slots__ = ("_keys", "_cls", "_wh", "_cls_present", "_wh_present", "_len")

    def __init__(
        self,
        mapping: Optional[Mapping[int, Tuple[Optional[int], Optional[bool]]]] = None,
        *,
        all_fields: bool = False,
    ) -> None:
        if mapping is None:
            mapping = {}
        if not mapping:
            self._keys = np.empty(0, dtype=np.uint64)
            self._cls = np.empty(0, dtype=np.uint8)
            self._wh = np.empty(0, dtype=np.uint8)
            self._cls_present = np.empty(0, dtype=bool)
            self._wh_present = np.empty(0, dtype=bool)
            self._len = 0
            return

        indices = np.fromiter(mapping.keys(), dtype=np.uint64, count=len(mapping))
        order = np.argsort(indices, kind="stable")
        keys = indices[order]
        n = keys.size
        cls = np.empty(n, dtype=np.uint8)
        wh = np.empty(n, dtype=np.uint8)
        cls_present = np.empty(n, dtype=bool)
        wh_present = np.empty(n, dtype=bool)
        for out_pos in range(n):
            c, w = mapping[int(keys[out_pos])]
            cls[out_pos] = 0 if c is None else int(c)
            wh[out_pos] = 0 if w is None else (1 if w else 0)
            cls_present[out_pos] = bool(all_fields or c is not None)
            wh_present[out_pos] = bool(all_fields or w is not None)
        self._keys = keys
        self._cls = cls
        self._wh = wh
        self._cls_present = cls_present
        self._wh_present = wh_present
        self._len = int(n)

    # -- construction helpers ------------------------------------------------

    @classmethod
    def from_arrays(
        cls,
        indices: np.ndarray,
        classification: np.ndarray,
        withheld: np.ndarray,
    ) -> "_Overlay":
        self = cls.__new__(cls)
        self._keys = np.ascontiguousarray(indices, dtype=np.uint64)
        self._cls = np.ascontiguousarray(classification, dtype=np.uint8)
        self._wh = np.ascontiguousarray(withheld, dtype=np.uint8)
        self._cls_present = np.ones(self._keys.size, dtype=bool)
        self._wh_present = np.ones(self._keys.size, dtype=bool)
        self._len = int(self._keys.size)
        return self

    def copy(self) -> "_Overlay":
        clone = _Overlay.__new__(_Overlay)
        clone._keys = self._keys.copy()
        clone._cls = self._cls.copy()
        clone._wh = self._wh.copy()
        clone._cls_present = self._cls_present.copy()
        clone._wh_present = self._wh_present.copy()
        clone._len = self._len
        return clone

    # -- queries -------------------------------------------------------------

    def __len__(self) -> int:
        return self._len

    def __bool__(self) -> bool:
        return self._len > 0

    @property
    def keys(self) -> np.ndarray:
        return self._keys

    @property
    def classification(self) -> np.ndarray:
        return self._cls

    @property
    def withheld(self) -> np.ndarray:
        return self._wh

    def get(self, index: int) -> Optional[Tuple[int, bool]]:
        pos = int(np.searchsorted(self._keys, np.uint64(index)))
        if pos < self._len and int(self._keys[pos]) == index:
            return (int(self._cls[pos]), bool(self._wh[pos]))
        return None

    # -- application ---------------------------------------------------------

    def apply(
        self,
        indices: np.ndarray,
        classification: np.ndarray,
        withheld: np.ndarray,
    ) -> None:
        if not self._len or indices.size == 0:
            return
        positions = np.searchsorted(self._keys, indices.astype(np.uint64))
        clipped = np.minimum(positions, self._len - 1)
        hit = (positions < self._len) & (
            self._keys[clipped] == indices.astype(np.uint64)
        )
        if not np.any(hit):
            return
        hit_positions = np.flatnonzero(hit)
        cls_targets = hit_positions[self._cls_present[clipped[hit]]]
        if cls_targets.size:
            classification[cls_targets] = self._cls[clipped[cls_targets]]
        wh_targets = hit_positions[self._wh_present[clipped[hit]]]
        if wh_targets.size:
            withheld[wh_targets] = self._wh[clipped[wh_targets]] != 0


# ---------------------------------------------------------------------------
# Overlay persistence
# ---------------------------------------------------------------------------


def _materialise_overlay(overlay: _Overlay, source: "_Source") -> _Overlay:
    """Fill absent fields from the immutable source.

    Persisted overlays (compacted base and snapshots) therefore always carry a
    fully defined value for every listed point, which keeps loading simple and
    avoids losing field presence across a restart.
    """
    if not overlay:
        return overlay
    out = overlay.copy()
    if np.any(~out._cls_present):
        missing = out.keys[~out._cls_present].astype(np.int64)
        out._cls[~out._cls_present] = source.classification(missing)
        out._cls_present[:] = True
    if np.any(~out._wh_present):
        missing = out.keys[~out._wh_present].astype(np.int64)
        out._wh[~out._wh_present] = source.withheld(missing).astype(np.uint8)
        out._wh_present[:] = True
    return out


def _persist_overlay(path: Path, overlay: _Overlay, *, kind: int, seq: int, name: str = "") -> None:
    _write_overlay_file(
        path,
        kind=kind,
        seq=seq,
        name=name,
        indices=overlay.keys,
        classification=overlay.classification,
        withheld=overlay.withheld,
    )


def _load_overlay(
    path: Path,
    *,
    expected_kind: Optional[int] = None,
    expected_name: Optional[str] = None,
) -> _OverlayData:
    return _read_overlay_file(
        path, expected_kind=expected_kind, expected_name=expected_name
    )


def _overlay_from_data(data: _OverlayData) -> _Overlay:
    return _Overlay.from_arrays(data.indices, data.classification, data.withheld)


# ---------------------------------------------------------------------------
# Conflict tracking
# ---------------------------------------------------------------------------


class _WriteTracker:
    """Per ``(point, field)`` sequence numbers of the latest confirmed write.

    Sequence 0 means "never written".  A write in commit ``seq`` records
    ``seq``; a later commit that restores the original value still records its
    own sequence, which is what makes write-write detection independent of the
    final value.
    """

    __slots__ = ("_seq", "_cls_seq", "_wh_seq")

    def __init__(self, seq: np.ndarray, cls_seq: np.ndarray, wh_seq: np.ndarray):
        self._seq = seq
        self._cls_seq = cls_seq
        self._wh_seq = wh_seq

    @classmethod
    def empty(cls, _point_count: int = 0) -> "_WriteTracker":
        return cls(
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
        )

    @classmethod
    def from_records(cls, records: Sequence[_CommitRecord]) -> "_WriteTracker":
        if not records:
            return cls.empty(0)
        parts_keys: List[np.ndarray] = []
        parts_cls: List[np.ndarray] = []
        parts_wh: List[np.ndarray] = []
        for record in records:
            cls_mask = (record.masks & 0b01) != 0
            wh_mask = (record.masks & 0b10) != 0
            keep = cls_mask | wh_mask
            if not np.any(keep):
                continue
            seq_values = np.full(int(record.indices.size), record.seq, dtype=np.uint64)
            parts_keys.append(record.indices[keep].astype(np.uint64))
            parts_cls.append(np.where(cls_mask[keep], seq_values[keep], np.uint64(0)))
            parts_wh.append(np.where(wh_mask[keep], seq_values[keep], np.uint64(0)))
        if not parts_keys:  # pragma: no cover - only when records carry no fields
            return cls.empty(0)
        keys = np.concatenate(parts_keys)
        cls_vals = np.concatenate(parts_cls)
        wh_vals = np.concatenate(parts_wh)
        order = np.argsort(keys, kind="stable")
        keys, cls_vals, wh_vals = keys[order], cls_vals[order], wh_vals[order]
        unique_keys, starts = np.unique(keys, return_index=True)
        return cls(
            unique_keys,
            np.maximum.reduceat(cls_vals, starts),
            np.maximum.reduceat(wh_vals, starts),
        )

    def lookup(self, indices: np.ndarray) -> np.ndarray:
        """Return a ``(n, 2)`` array of last-write sequences for the fields."""
        result = np.zeros((indices.size, 2), dtype=np.uint64)
        if self._seq.size == 0 or indices.size == 0:
            return result
        positions = np.searchsorted(self._seq, indices.astype(np.uint64))
        clipped = np.minimum(positions, self._seq.size - 1)
        hit = (positions < self._seq.size) & (
            self._seq[clipped] == indices.astype(np.uint64)
        )
        if np.any(hit):
            result[hit, 0] = self._cls_seq[clipped[hit]]
            result[hit, 1] = self._wh_seq[clipped[hit]]
        return result

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._seq.copy(), self._cls_seq.copy(), self._wh_seq.copy()


    @classmethod
    def from_arrays(
        cls, seq: np.ndarray, cls_seq: np.ndarray, wh_seq: np.ndarray
    ) -> "_WriteTracker":
        return cls(
            np.ascontiguousarray(seq, dtype=np.uint64),
            np.ascontiguousarray(cls_seq, dtype=np.uint64),
            np.ascontiguousarray(wh_seq, dtype=np.uint64),
        )


# ---------------------------------------------------------------------------
# Base overlay file (values + per-field write sequence numbers)
# ---------------------------------------------------------------------------

_BASE_MAGIC = b"RVWBAS01"
_BASE_HEADER = struct.Struct("<8sBQQQ")
_BASE_VERSION = 1


def _write_base_file(
    path: Path, overlay: _Overlay, tracker: _WriteTracker, seq: int, point_count: int
) -> None:
    header = _BASE_HEADER.pack(
        _BASE_MAGIC,
        _BASE_VERSION,
        int(seq),
        int(point_count),
        int(len(overlay)),
    )
    t_seq, t_cls, t_wh = tracker.to_arrays()
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        crc = zlib.crc32(header)
        _write_all(fd, header)
        for raw in (
            overlay.keys.astype("<u8").tobytes(),
            overlay.classification.astype(np.uint8).tobytes(),
            overlay.withheld.astype(np.uint8).tobytes(),
            t_seq.astype("<u8").tobytes(),
            t_cls.astype("<u8").tobytes(),
            t_wh.astype("<u8").tobytes(),
        ):
            _write_all(fd, raw)
            crc = zlib.crc32(raw, crc)
        _write_all(fd, _OVERLAY_TRAILER.pack(crc & 0xFFFFFFFF))
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_base_file(
    path: Path,
) -> Tuple[_Overlay, _WriteTracker, int, int]:
    try:
        data = _read_bytes(path)
    except FileNotFoundError as exc:
        raise WorkspaceCorrupted(f"workspace base file is missing: {path}") from exc
    except OSError as exc:
        raise WorkspaceCorrupted(f"cannot read workspace base {path}: {exc}") from exc

    header_size = _BASE_HEADER.size
    if len(data) < header_size + _OVERLAY_TRAILER.size:
        raise WorkspaceCorrupted(f"truncated workspace base file: {path}")
    magic, version, seq, point_count, count = _BASE_HEADER.unpack_from(data, 0)
    if magic != _BASE_MAGIC or version != _BASE_VERSION:
        raise WorkspaceCorrupted(f"bad workspace base header: {path}")
    arrays_start = header_size
    expected = (
        arrays_start + count * 8 + count + count + count * 8 + count * 8 + count * 8
        + _OVERLAY_TRAILER.size
    )
    if expected != len(data):
        raise WorkspaceCorrupted(f"wrong length for workspace base {path}")
    expected_crc = _OVERLAY_TRAILER.unpack_from(data, len(data) - 4)[0]
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != expected_crc:
        raise WorkspaceCorrupted(f"checksum mismatch in workspace base: {path}")

    def take(dtype: str, n: int, offset: int) -> np.ndarray:
        return np.frombuffer(data, dtype=dtype, count=n, offset=offset).copy()

    pos = arrays_start
    indices = take("<u8", count, pos); pos += count * 8
    classification = take(np.uint8, count, pos); pos += count
    withheld = take(np.uint8, count, pos); pos += count
    t_seq = take("<u8", count, pos); pos += count * 8
    t_cls = take("<u8", count, pos); pos += count * 8
    t_wh = take("<u8", count, pos)
    if count:
        if np.any(indices[1:] <= indices[:-1]):
            raise WorkspaceCorrupted(f"unsorted point indices in base {path}")
        if np.any(indices >= point_count):
            raise WorkspaceCorrupted(f"out-of-range point index in base {path}")
        if np.any(withheld > 1):
            raise WorkspaceCorrupted(f"invalid withheld values in base {path}")
    return (
        _Overlay.from_arrays(indices, classification, withheld),
        _WriteTracker.from_arrays(t_seq, t_cls, t_wh),
        int(seq),
        int(point_count),
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

_DEFAULT_MANIFEST = {
    "format": WORKSPACE_FORMAT,
    "format_version": WORKSPACE_FORMAT_VERSION,
}


def _validate_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("snapshot name must be a string")
    if not name or name in (".", "..") or "/" in name or os.sep in name:
        raise ValueError(f"invalid snapshot name: {name!r}")
    if len(name.encode("utf-8")) > 4096:
        raise ValueError("snapshot name is too long")
    return name


def _new_file_name(prefix: str, directory: Path, suffix: str) -> str:
    while True:
        candidate = f"{prefix}{uuid.uuid4().hex}{suffix}"
        if not (directory / candidate).exists():
            return candidate


class _State:
    """In-memory, lock-protected state of one workspace."""

    def __init__(
        self,
        directory: Path,
        manifest: Dict[str, Any],
        source: _Source,
        base_overlay: _Overlay,
        base_tracker: _WriteTracker,
        base_seq: int,
        journals: List[Tuple[str, List[_CommitRecord]]],
    ) -> None:
        self.directory = directory
        self.manifest = manifest
        self.source = source
        self.base_overlay = base_overlay
        self.base_tracker = base_tracker
        self.base_seq = base_seq
        self._journals = journals  # [(file name, records)]
        self._journal_records: List[_CommitRecord] = [
            record for _, records in journals for record in records
        ]
        self._journal_files = [name for name, _ in journals]
        self.seq = max(
            [base_seq] + [record.seq for record in self._journal_records]
        )
        self._active_journal_index = len(self._journal_files) - 1
        self.lock = threading.RLock()
        self.closed = False
        self._overlay_cache: Optional[_Overlay] = None
        self._tracker_cache: Optional[_WriteTracker] = None
        self._journal_fd: Optional[int] = None
        self._compacting = False
        # Guards state transitions that must not interleave across threads
        # (journal swaps, commits, compaction's manifest swap).
        self.state_lock = threading.RLock()
        self._open_journal_fd()

    # -- journal file handle -------------------------------------------------

    def _active_journal_path(self) -> Path:
        return self.directory / self._journal_files[self._active_journal_index]

    def _open_journal_fd(self) -> None:
        if self._journal_fd is not None:
            os.close(self._journal_fd)
            self._journal_fd = None
        path = self._active_journal_path()
        # Different workspace handles in one process may target the same
        # directory, so take an exclusive advisory lease on the journal.  It is
        # released automatically when the descriptor is closed or the process
        # dies, which keeps a killed process from blocking the next open.
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX
            pass
        except OSError as exc:
            os.close(fd)
            raise WorkspaceInUse(
                f"review workspace {self.directory} is held by another process"
            ) from exc
        self._journal_fd = fd

    # -- materialised views --------------------------------------------------

    def _invalidate(self) -> None:
        self._overlay_cache = None
        self._tracker_cache = None

    def current_overlay(self) -> _Overlay:
        if self._overlay_cache is None:
            self._overlay_cache = _overlay_from_base_and_records(
                self.base_overlay, self._journal_records
            )
        return self._overlay_cache

    def current_tracker(self) -> _WriteTracker:
        if self._tracker_cache is None:
            self._tracker_cache = _tracker_from_base_and_records(
                self.base_tracker, self._journal_records
            )
        return self._tracker_cache

    def snapshot_names(self) -> Dict[str, Dict[str, Any]]:
        return dict(self.manifest.get("snapshots", {}))

    def check_open(self) -> None:
        if self.closed:
            raise WorkspaceClosed("the review workspace has been closed")

    # -- commit --------------------------------------------------------------

    def commit(self, record: _CommitRecord) -> CommitInfo:
        with self.lock, self.state_lock:
            self.check_open()
            path = self._active_journal_path()
            encoded = _encode_commit_record(
                record.seq,
                record.indices,
                record.masks,
                record.classification,
                record.withheld,
            )
            fd = self._journal_fd
            assert fd is not None
            start = os.lseek(fd, 0, os.SEEK_END)
            try:
                _write_all(fd, encoded)
                os.fsync(fd)
            except BaseException:
                # Roll back a partial append so the in-memory state and the
                # on-disk journal stay in agreement.
                try:
                    os.ftruncate(fd, start)
                    os.fsync(fd)
                except OSError:  # pragma: no cover - best effort
                    pass
                raise
            record.start_offset = start
            record.end_offset = start + len(encoded)
            self._journal_records.append(record)
            self.seq = record.seq
            self._invalidate()
            return CommitInfo(
                seq=record.seq,
                point_count=int(record.indices.size),
                fields=tuple(
                    field
                    for bit, field in ((0b01, CLASSIFICATION), (0b10, WITHHELD))
                    if np.any(record.masks & bit)
                ),
            )

    # -- journal lifecycle ---------------------------------------------------

    def ensure_journal(self) -> None:
        """Create the first journal segment if the workspace has none."""
        if self._journal_files:
            return
        name = _new_file_name(_JOURNAL_PREFIX, self.directory, _JOURNAL_SUFFIX)
        path = self.directory / name
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_directory(self.directory)
        manifest = dict(self.manifest)
        manifest["journals"] = [name]
        _atomic_write_json(self.directory / _MANIFEST_NAME, manifest)
        self.manifest = manifest
        self._journal_files = [name]
        self._active_journal_index = 0
        self._open_journal_fd()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._journal_fd is not None:
            try:
                os.close(self._journal_fd)
            except OSError:  # pragma: no cover
                pass
            self._journal_fd = None
        self.source.close()
        self._overlay_cache = None
        self._tracker_cache = None

    # -- compaction ----------------------------------------------------------

    def compact(self) -> CompactionInfo:
        if self.closed:
            raise WorkspaceClosed("the review workspace has been closed")
        if self._compacting:
            raise ReviewWorkspaceError("a compaction is already in progress")
        self._compacting = True
        try:
            with self.lock, self.state_lock:
                self.check_open()
                overlay = self.current_overlay()
                tracker = self.current_tracker()
                seq = self.seq
                base_name = _new_file_name(
                    _BASE_PREFIX, self.directory, _OVERLAY_SUFFIX
                )
                journal_name = _new_file_name(
                    _JOURNAL_PREFIX, self.directory, _JOURNAL_SUFFIX
                )
                point_count = self.source.point_count
                source_fingerprint = dict(self.manifest.get("source", {}))
                base_path = self.directory / base_name
                journal_path = self.directory / journal_name

            # Slow part (writing the compacted base) runs without the lock so
            # other corrections can still be confirmed concurrently.
            _write_base_file(
                base_path,
                _materialise_overlay(overlay, self.source),
                tracker,
                seq,
                point_count,
            )
            fd = os.open(
                str(journal_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
            )
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            _fsync_directory(self.directory)

            with self.lock, self.state_lock:
                self.check_open()
                # Commits confirmed while the base was being written live in
                # the old journal; carry them into the new segment.
                extra = [r for r in self._journal_records if r.seq > seq]
                if extra:
                    fd = os.open(str(journal_path), os.O_WRONLY | os.O_APPEND)
                    try:
                        for record in extra:
                            _write_all(
                                fd,
                                _encode_commit_record(
                                    record.seq,
                                    record.indices,
                                    record.masks,
                                    record.classification,
                                    record.withheld,
                                ),
                            )
                        os.fsync(fd)
                    finally:
                        os.close(fd)

                manifest = {
                    "format": WORKSPACE_FORMAT,
                    "format_version": WORKSPACE_FORMAT_VERSION,
                    "source": source_fingerprint,
                    "base": base_name,
                    "journals": [journal_name],
                    # Re-read under the state lock: snapshots registered while
                    # the compacted base was being written must be preserved.
                    "snapshots": dict(self.manifest.get("snapshots", {})),
                    "created_ns": self.manifest.get("created_ns", time.time_ns()),
                    "compactions": int(self.manifest.get("compactions", 0)) + 1,
                }
                # The manifest swap is the durable commit point of compaction.
                _atomic_write_json(self.directory / _MANIFEST_NAME, manifest)
                old_files = [self.manifest.get("base")] + list(self._journal_files)
                if self._journal_fd is not None:
                    os.close(self._journal_fd)
                    self._journal_fd = None
                self.base_overlay = overlay
                self.base_tracker = tracker
                self.base_seq = seq
                self._journal_records = list(extra)
                self._journal_files = [journal_name]
                self._active_journal_index = 0
                self.manifest = manifest
                self._invalidate()
                self._open_journal_fd()

            _fsync_directory(self.directory)
            for name in old_files:
                if not name:
                    continue
                try:
                    (self.directory / name).unlink()
                except FileNotFoundError:
                    pass
                except OSError:  # pragma: no cover - best effort
                    pass
            _fsync_directory(self.directory)
            return CompactionInfo(
                seq=self.seq,
                generation=int(manifest.get("compactions", 0)),
                point_count=int(overlay.keys.size),
                journal_records=len(self._journal_records),
            )
        finally:
            self._compacting = False


# ---------------------------------------------------------------------------
# Rebuilding overlays from a base + journal records
# ---------------------------------------------------------------------------


def _merge_writes(
    parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge ``(keys, cls_seq, wh_seq)`` pieces keeping the highest sequence.

    ``cls_seq`` / ``wh_seq`` may be ``None`` for a piece to mean "no value",
    in which case zeros are used.  The result has strictly increasing keys.
    """
    keys_parts = [p[0] for p in parts if p[0].size]
    if not keys_parts:
        return (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
        )
    keys = np.concatenate(keys_parts)
    cls = np.concatenate([p[1] for p in parts if p[0].size])
    wh = np.concatenate([p[2] for p in parts if p[0].size])
    order = np.argsort(keys, kind="stable")
    keys, cls, wh = keys[order], cls[order], wh[order]
    unique_keys, starts = np.unique(keys, return_index=True)
    # Each field keeps its own highest sequence number.
    cls_max = np.maximum.reduceat(cls, starts)
    wh_max = np.maximum.reduceat(wh, starts)
    return unique_keys, cls_max, wh_max


def _records_write_parts(
    records: Sequence[_CommitRecord],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for record in records:
        cls_mask = (record.masks & 0b01) != 0
        wh_mask = (record.masks & 0b10) != 0
        keep = cls_mask | wh_mask
        if not np.any(keep):
            continue
        seq_values = np.full(int(record.indices.size), record.seq, dtype=np.uint64)
        parts.append(
            (
                record.indices[keep].astype(np.uint64),
                np.where(cls_mask[keep], seq_values[keep], np.uint64(0)),
                np.where(wh_mask[keep], seq_values[keep], np.uint64(0)),
            )
        )
    return parts


def _tracker_from_base_and_records(
    base: _WriteTracker, records: Sequence[_CommitRecord]
) -> _WriteTracker:
    if not records:
        return base
    keys, cls, wh = _merge_writes([base.to_arrays()] + _records_write_parts(records))
    return _WriteTracker(keys, cls, wh)


def _overlay_from_base_and_records(
    base: _Overlay, records: Sequence[_CommitRecord]
) -> _Overlay:
    """Apply journal records on top of ``base``.

    ``base`` already contains the merged values of every earlier commit.  For
    a point written by both a base entry and a later journal record the last
    write wins *per field*; while applying the journal records from oldest to
    newest, a field that a record does not write keeps its previous value.
    """
    if not records:
        return base
    overlay = base
    for record in records:
        overlay = _apply_record(overlay, record)
    return overlay


def _apply_record(base: _Overlay, record: _CommitRecord) -> _Overlay:
    cls_mask = (record.masks & 0b01) != 0
    wh_mask = (record.masks & 0b10) != 0
    if not np.any(cls_mask) and not np.any(wh_mask):
        return base
    touched = np.union1d(base.keys, record.indices.astype(np.uint64))
    n = touched.size
    out_cls = np.zeros(n, dtype=np.uint8)
    out_wh = np.zeros(n, dtype=np.uint8)
    out_cls_p = np.zeros(n, dtype=bool)
    out_wh_p = np.zeros(n, dtype=bool)

    # Start from the existing overlay.
    positions = np.searchsorted(touched, base.keys)
    out_cls[positions] = base.classification
    out_wh[positions] = base.withheld
    out_cls_p[positions] = base._cls_present
    out_wh_p[positions] = base._wh_present

    positions = np.searchsorted(touched, record.indices.astype(np.uint64))
    out_cls[positions[cls_mask]] = record.classification[cls_mask]
    out_wh[positions[wh_mask]] = record.withheld[wh_mask]
    out_cls_p[positions[cls_mask]] = True
    out_wh_p[positions[wh_mask]] = True

    overlay = _Overlay.__new__(_Overlay)
    overlay._keys = touched
    overlay._cls = out_cls
    overlay._wh = out_wh
    overlay._cls_present = out_cls_p
    overlay._wh_present = out_wh_p
    overlay._len = int(n)
    # Values only matter where the field is present.
    overlay._cls[~out_cls_p] = 0
    overlay._wh[~out_wh_p] = 0
    return overlay


# ---------------------------------------------------------------------------
# Journal/segment bookkeeping helpers
# ---------------------------------------------------------------------------


def _load_journals(
    directory: Path, names: Sequence[str], point_count: int
) -> Tuple[List[Tuple[str, List[_CommitRecord]]], Dict[str, int]]:
    loaded: List[Tuple[str, List[_CommitRecord]]] = []
    truncated: Dict[str, int] = {}
    for name in names:
        path = directory / name
        records, valid_length = _scan_journal(path, point_count)
        actual = path.stat().st_size
        if actual != valid_length:
            truncated[name] = valid_length
        loaded.append((name, records))
    return loaded, truncated


def _recover_truncated_journals(
    directory: Path, loaded: Sequence[Tuple[str, List[_CommitRecord]]],
    truncated: Mapping[str, int],
) -> None:
    for name, valid_length in truncated.items():
        path = directory / name
        with open(path, "r+b") as fh:
            fh.truncate(valid_length)
            fh.flush()
            os.fsync(fh.fileno())




# ---------------------------------------------------------------------------
# Read views (labels; actual reading lives on ReviewWorkspace)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Public workspace
# ---------------------------------------------------------------------------


class ReviewWorkspace:
    """A single-process review workspace over one fixed LAS 1.4 file.

    The source LAS is never written.  Confirmed corrections live in a small
    overlay journal in ``directory``; ``source`` and ``directory`` may be the
    same directory.  Use :func:`create_review_workspace` or
    :func:`open_review_workspace` instead of calling the constructor directly.
    """

    def __init__(
        self,
        directory: Union[str, os.PathLike[str]],
        source: Union[str, os.PathLike[str]],
        *,
        state: _State,
        owned: bool = True,
    ) -> None:
        self._directory = Path(directory)
        self._source_path = Path(source)
        self._state = state
        self._source = state.source
        self._point_count = state.source.point_count
        self._owned = owned
        self._public_lock = threading.RLock()

    # -- identity / introspection -------------------------------------------

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def source_path(self) -> Path:
        return self._source_path

    @property
    def point_count(self) -> int:
        """Number of points in the source LAS (zero-based indices ``0..n-1``)."""
        return self._point_count

    @property
    def classification_values(self) -> Tuple[int, ...]:
        return tuple(range(256))

    @property
    def current_seq(self) -> int:
        """Sequence number of the latest confirmed correction (0 if none)."""
        with self._state.lock:
            self._state.check_open()
            return self._state.seq

    @property
    def is_compacting(self) -> bool:
        with self._state.lock:
            return self._state._compacting

    def _ensure_source_matches(self, source: Union[str, os.PathLike[str]]) -> None:
        path = Path(source).expanduser().resolve()
        if path != self._source_path:
            raise WorkspaceNotFound(
                f"workspace {self._directory} belongs to {self._source_path}, "
                f"not {path}"
            )

    def _ensure_open(self) -> None:
        self._state.check_open()
        if self._owned and self._state.closed:
            raise WorkspaceClosed("the review workspace has been closed")

    # -- opening views -------------------------------------------------------

    def begin_correction(self) -> "Correction":
        """Open a new correction pinned to the current confirmed version."""
        with self._state.lock:
            self._state.check_open()
            base = self._state.current_overlay()
            tracker = self._state.current_tracker()
            return Correction(
                workspace=self,
                base_seq=self._state.seq,
                base_overlay=base,
                base_tracker=tracker,
            )

    #: Alias for :meth:`begin_correction`.
    correction = begin_correction

    def begin_read(self) -> "ReadTransaction":
        """Open a read transaction pinned to the current confirmed version."""
        with self._state.lock:
            self._state.check_open()
            return ReadTransaction(
                workspace=self,
                seq=self._state.seq,
                overlay=self._state.current_overlay(),
            )

    #: Alias for :meth:`begin_read`.
    read = begin_read
    #: Alias spelling used in some integrations.
    reader = begin_read
    #: Alias spelling used in some integrations.
    open_read = begin_read

    #: Alias for :meth:`begin_correction`.
    open_correction = begin_correction

    def read_points(
        self, indices: Optional[Iterable[int]] = None
    ) -> PointValues:
        """Convenience read of the *current* confirmed version."""
        view = self.begin_read()
        try:
            return view.read(indices)
        finally:
            view.close()

    def current(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(indices, classification, withheld)`` for reviewed points.

        Lists every point that has a confirmed correction in either field, in
        ascending point order, with the values of the current confirmed
        version.
        """
        with self._state.lock:
            self._state.check_open()
            overlay = self._state.current_overlay()
        if not overlay:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=bool),
            )
        indices = overlay.keys.astype(np.int64)
        cls = overlay.classification.copy()
        wh = overlay.withheld.astype(bool)
        return indices, cls, wh

    def point_values(self, indices: Iterable[int]) -> PointValues:
        return self.read_points(indices)

    # -- snapshots -----------------------------------------------------------

    def create_snapshot(self, name: str, *, open: bool = False):
        """Register the current confirmed version under ``name``.

        Returns a :class:`SnapshotInfo` by default, or an already open
        :class:`Snapshot` view when ``open=True``.
        """
        name = _validate_name(name)
        with self._state.lock, self._state.state_lock:
            self._state.check_open()
            snapshots = self._state.snapshot_names()
            if name in snapshots:
                raise SnapshotExists(f"a snapshot named {name!r} already exists")
            seq = self._state.seq
            overlay = _materialise_overlay(
                self._state.current_overlay(), self._state.source
            )
            file_name = _new_file_name(
                _SNAPSHOT_PREFIX, self._directory, _OVERLAY_SUFFIX
            )
            target = self._directory / file_name
            _persist_overlay(target, overlay, kind=_OVERLAY_KIND_SNAPSHOT, seq=seq, name=name)
            _fsync_directory(self._directory)
            snapshots[name] = {
                "seq": seq,
                "point_count": int(overlay.keys.size),
                "file": file_name,
                "created_ns": time.time_ns(),
            }
            manifest = dict(self._state.manifest)
            manifest["snapshots"] = snapshots
            _atomic_write_json(self._directory / _MANIFEST_NAME, manifest)
            self._state.manifest = manifest
            info = SnapshotInfo(
                name=name, seq=seq, point_count=int(overlay.keys.size), file=file_name
            )
            if not open:
                return info
        return self.open_snapshot(name)

    #: Alias for :meth:`create_snapshot`.
    snapshot = create_snapshot
    #: Alias spelling used in some integrations.
    register_snapshot = create_snapshot
    #: Alias spelling used in some integrations.
    take_snapshot = create_snapshot

    def snapshot_names(self) -> Tuple[str, ...]:
        with self._state.lock:
            self._state.check_open()
            manifest = _read_manifest(self._directory)
            return tuple(sorted(manifest.get("snapshots", {})))

    def list_snapshots(self) -> Tuple[SnapshotInfo, ...]:
        with self._state.lock:
            self._state.check_open()
            manifest = _read_manifest(self._directory)
            return tuple(
                SnapshotInfo(
                    name=name,
                    seq=int(entry["seq"]),
                    point_count=int(entry["point_count"]),
                    file=entry["file"],
                )
                for name, entry in sorted(manifest.get("snapshots", {}).items())
            )

    def open_snapshot(self, name: str) -> "Snapshot":
        """Open a previously registered snapshot by name."""
        name = _validate_name(name)
        with self._state.lock:
            self._state.check_open()
            manifest = _read_manifest(self._directory)
            snapshots = manifest.get("snapshots", {})
            if name not in snapshots:
                raise WorkspaceNotFound(f"no snapshot named {name!r}")
            entry = snapshots[name]
            data = _load_overlay(
                self._directory / entry["file"],
                expected_kind=_OVERLAY_KIND_SNAPSHOT,
                expected_name=name,
            )
            if int(data.seq) != int(entry["seq"]):
                raise WorkspaceCorrupted(
                    f"snapshot {name!r} sequence does not match its registration"
                )
            return Snapshot(
                workspace=self,
                name=name,
                seq=int(entry["seq"]),
                overlay=_overlay_from_data(data),
                file_name=entry["file"],
            )

    #: Alias for :meth:`open_snapshot`.
    reopen_snapshot = open_snapshot

    def delete_snapshot(self, name: str) -> None:
        """Remove a registered snapshot and its file."""
        name = _validate_name(name)
        with self._state.lock, self._state.state_lock:
            self._state.check_open()
            manifest = dict(self._state.manifest)
            snapshots = dict(manifest.get("snapshots", {}))
            if name not in snapshots:
                raise WorkspaceNotFound(f"no snapshot named {name!r}")
            file_name = snapshots.pop(name)["file"]
            manifest["snapshots"] = snapshots
            _atomic_write_json(self._directory / _MANIFEST_NAME, manifest)
            self._state.manifest = manifest
            try:
                (self._directory / file_name).unlink()
            except FileNotFoundError:
                pass
            _fsync_directory(self._directory)

    # -- source access -------------------------------------------------------

    def source_classification(self, indices: Iterable[int]) -> np.ndarray:
        arr = _normalise_indices(indices, self._point_count)
        return self._source.classification(arr)

    def source_withheld(self, indices: Iterable[int]) -> np.ndarray:
        arr = _normalise_indices(indices, self._point_count)
        return self._source.withheld(arr)

    # -- compaction ----------------------------------------------------------

    def compact(self) -> CompactionInfo:
        """Rewrite the workspace so accumulated correction data stays small.

        Existing read transactions and snapshots keep reading their pinned
        versions; corrections can be confirmed while compaction runs.  All
        corrections confirmed up to the moment the manifest is swapped are
        included in the compacted view.
        """
        with self._state.lock:
            self._state.check_open()
        return self._state.compact()

    #: Alias spelling used in some integrations.
    compact_workspace = compact
    #: Alias spelling used in some integrations.
    tidy = compact

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        with self._state.lock:
            if self._state.closed:
                return
            self._state.close()

    def __enter__(self) -> "ReviewWorkspace":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"<ReviewWorkspace source={str(self._source_path)!r} "
            f"points={self._point_count} seq={self._state.seq}>"
        )


# ---------------------------------------------------------------------------
# Index normalisation and reads
# ---------------------------------------------------------------------------


def _normalise_indices(indices: Any, point_count: int) -> np.ndarray:
    if isinstance(indices, (int, np.integer)):
        arr = np.asarray([int(indices)], dtype=np.int64)
    else:
        arr = np.asarray(indices)
        if arr.dtype == bool:
            arr = np.flatnonzero(arr).astype(np.int64)
        elif arr.ndim == 0:
            arr = arr.reshape(1).astype(np.int64)
        else:
            arr = arr.astype(np.int64, copy=False)
    if arr.size:
        if np.any(arr < 0) or np.any(arr >= point_count):
            bad = int(arr[(arr < 0) | (arr >= point_count)][0])
            raise IndexError(
                f"point index {bad} is out of range for {point_count} points"
            )
    return arr


def _read_points(
    source: _Source,
    overlay: _Overlay,
    indices: np.ndarray,
) -> PointValues:
    if indices.size == 0:
        return PointValues(
            indices=np.empty(0, dtype=np.int64),
            classification=np.empty(0, dtype=np.uint8),
            withheld=np.empty(0, dtype=bool),
        )
    classification = source.classification(indices)
    withheld = source.withheld(indices)
    overlay.apply(indices, classification, withheld)
    return PointValues(indices=indices, classification=classification, withheld=withheld)


# ---------------------------------------------------------------------------
# Read transaction
# ---------------------------------------------------------------------------


class ReadTransaction:
    """A read-only view pinned to the confirmed version it was opened on."""

    def __init__(
        self, workspace: ReviewWorkspace, seq: int, overlay: _Overlay
    ) -> None:
        self._workspace = workspace
        self._seq = int(seq)
        self._overlay = overlay
        self._closed = False
        self._lock = threading.Lock()

    @property
    def workspace(self) -> ReviewWorkspace:
        return self._workspace

    @property
    def seq(self) -> int:
        """Sequence number of the confirmed version this view reads."""
        return self._seq

    @property
    def point_count(self) -> int:
        return self._workspace.point_count

    def _check_open(self) -> None:
        if self._closed:
            raise WorkspaceClosed("this read transaction has been closed")

    def read(self, indices: Optional[Iterable[int]] = None) -> PointValues:
        """Read classification/withheld for ``indices`` (all points if None)."""
        with self._lock:
            self._check_open()
            source = self._workspace._source
            if indices is None:
                arr = np.arange(self.point_count, dtype=np.int64)
            else:
                arr = _normalise_indices(indices, self.point_count)
            return _read_points(source, self._overlay, arr)

    def classification(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).classification

    def withheld(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).withheld

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "ReadTransaction":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<ReadTransaction seq={self._seq} points={self.point_count}>"


# ---------------------------------------------------------------------------
# Snapshot view
# ---------------------------------------------------------------------------


class Snapshot:
    """A named, read-only, durable view of an older confirmed version.

    The view keeps working after compaction (which never deletes a snapshot
    file) and after the workspace is closed for new corrections; the snapshot
    file itself is independent of the journal segments.
    """

    def __init__(
        self,
        workspace: ReviewWorkspace,
        name: str,
        seq: int,
        overlay: _Overlay,
        file_name: str,
    ) -> None:
        self._workspace = workspace
        self._name = name
        self._seq = int(seq)
        self._overlay = overlay
        self._file_name = file_name
        self._closed = False
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._name

    @property
    def seq(self) -> int:
        """Sequence number of the confirmed version captured by this snapshot."""
        return self._seq

    @property
    def point_count(self) -> int:
        return self._workspace.point_count

    @property
    def path(self) -> Path:
        return self._workspace.directory / self._file_name

    def read(self, indices: Optional[Iterable[int]] = None) -> PointValues:
        with self._lock:
            if self._closed:
                raise WorkspaceClosed("this snapshot view has been closed")
            if indices is None:
                arr = np.arange(self.point_count, dtype=np.int64)
            else:
                arr = _normalise_indices(indices, self.point_count)
            return _read_points(self._workspace._source, self._overlay, arr)

    def classification(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).classification

    def withheld(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).withheld

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "Snapshot":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<Snapshot {self._name!r} seq={self._seq} points={self.point_count}>"


# ---------------------------------------------------------------------------
# Correction (write transaction)
# ---------------------------------------------------------------------------


class Correction:
    """A staged, not-yet-confirmed set of field writes.

    A correction is pinned to the confirmed version from when it was opened.
    Its reads see that version plus its own staged writes.  :meth:`commit`
    refuses the whole set if any field it writes was also written by a later
    confirmed correction (write-write conflict), even if the value ended up
    unchanged.
    """

    def __init__(
        self,
        *,
        workspace: ReviewWorkspace,
        base_seq: int,
        base_overlay: _Overlay,
        base_tracker: _WriteTracker,
    ) -> None:
        self._workspace = workspace
        self._base_seq = int(base_seq)
        self._base_overlay = base_overlay
        self._base_tracker = base_tracker
        self._staged: Dict[int, Tuple[Optional[int], Optional[bool]]] = {}
        self._staged_version = 0
        self._cached_base_overlay: Optional[_Overlay] = None
        self._cached_staged_version = -1
        self._cached_view_overlay: Optional[_Overlay] = None
        self._closed = False
        self._committed = False
        self._lock = threading.Lock()

    # -- introspection -------------------------------------------------------

    @property
    def base_seq(self) -> int:
        """Sequence number the correction was opened on."""
        return self._base_seq

    @property
    def workspace(self) -> ReviewWorkspace:
        return self._workspace

    @property
    def point_count(self) -> int:
        return self._workspace.point_count

    def _check_writeable(self) -> None:
        if self._closed:
            raise WorkspaceClosed("this correction has been closed")
        if self._committed:
            raise ReviewWorkspaceError("this correction has already been confirmed")

    # -- staging -------------------------------------------------------------

    def _staged_set(self, index: int, value: Any, field: str) -> None:
        old_cls, old_wh = self._staged.get(index, (None, None))
        if field == CLASSIFICATION:
            self._staged[index] = (int(value), old_wh)
        else:
            self._staged[index] = (old_cls, bool(value))
        self._staged_version += 1

    def set_classification(
        self, indices: int | Iterable[int], values: int | Iterable[int] | np.ndarray
    ) -> None:
        """Stage classification values for one or many points."""
        with self._lock:
            self._check_writeable()
            arr = _normalise_indices(indices, self.point_count)
            if np.isscalar(values) or isinstance(values, (int, np.integer)):
                vals = np.full(arr.size, int(values), dtype=np.int64)
            else:
                vals = np.asarray(values)
                if vals.ndim == 0:
                    vals = np.full(arr.size, int(vals), dtype=np.int64)
                else:
                    if vals.size != arr.size:
                        raise ValueError(
                            f"got {vals.size} classification values for {arr.size} points"
                        )
                    vals = vals.astype(np.int64, copy=False)
            if vals.size and (np.any(vals < 0) or np.any(vals > 255)):
                raise ValueError("classification values must be in 0..255")
            for index, value in zip(arr, vals):
                self._staged_set(int(index), int(value), CLASSIFICATION)

    #: Alias for :meth:`set_classification`.
    set_classifications = set_classification
    #: Alias spelling used in some integrations.
    classify = set_classification

    def set_withheld(
        self, indices: int | Iterable[int], values: bool | Iterable[bool] | np.ndarray
    ) -> None:
        """Stage withheld flags for one or many points."""
        with self._lock:
            self._check_writeable()
            arr = _normalise_indices(indices, self.point_count)
            if isinstance(values, (bool, np.bool_)) or np.isscalar(values):
                flags = np.full(arr.size, bool(values), dtype=bool)
            else:
                flags = np.asarray(values, dtype=bool)
                if flags.ndim == 0:
                    flags = np.full(arr.size, bool(flags), dtype=bool)
                elif flags.size != arr.size:
                    raise ValueError(
                        f"got {flags.size} withheld values for {arr.size} points"
                    )
            for index, flag in zip(arr, flags):
                self._staged_set(int(index), bool(flag), WITHHELD)

    #: Alias for :meth:`set_withheld`.
    set_withheld_flags = set_withheld
    #: Alias spelling used in some integrations.
    withhold = set_withheld

    def set_field(
        self,
        field: str,
        indices: int | Iterable[int],
        values: Any,
    ) -> None:
        """Stage writes addressed by field name (``classification``/``withheld``)."""
        if field == CLASSIFICATION:
            self.set_classification(indices, values)
        elif field == WITHHELD:
            self.set_withheld(indices, values)
        else:
            raise ValueError(
                f"field must be {CLASSIFICATION!r} or {WITHHELD!r}, got {field!r}"
            )

    def clear(self) -> None:
        """Drop all staged writes."""
        with self._lock:
            self._check_writeable()
            self._staged.clear()
            self._staged_version += 1

    @property
    def staged_point_count(self) -> int:
        with self._lock:
            return len(self._staged)

    # -- reading -------------------------------------------------------------

    def _view_overlay(self) -> _Overlay:
        if (
            self._cached_view_overlay is not None
            and self._cached_base_overlay is self._base_overlay
            and self._cached_staged_version == self._staged_version
        ):
            return self._cached_view_overlay
        view = _apply_staged(self._base_overlay, self._staged)
        self._cached_base_overlay = self._base_overlay
        self._cached_staged_version = self._staged_version
        self._cached_view_overlay = view
        return view

    def read(self, indices: Optional[Iterable[int]] = None) -> PointValues:
        """Read the base version plus this correction's staged writes."""
        with self._lock:
            self._check_writeable()
            if indices is None:
                arr = np.arange(self.point_count, dtype=np.int64)
            else:
                arr = _normalise_indices(indices, self.point_count)
            return _read_points(
                self._workspace._source, self._view_overlay(), arr
            )

    def classification(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).classification

    def withheld(self, indices: Optional[Iterable[int]] = None) -> np.ndarray:
        return self.read(indices).withheld

    def staged_values(
        self, indices: Optional[Iterable[int]] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Return ``(indices, values)`` arrays for each staged field."""
        with self._lock:
            self._check_writeable()
            if indices is None:
                keys = np.asarray(sorted(self._staged), dtype=np.int64)
            else:
                arr = _normalise_indices(indices, self.point_count)
                keys = np.asarray(
                    [int(i) for i in arr if int(i) in self._staged], dtype=np.int64
                )
            out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            cls_keys = [k for k in keys if self._staged[int(k)][0] is not None]
            wh_keys = [k for k in keys if self._staged[int(k)][1] is not None]
            if cls_keys:
                out[CLASSIFICATION] = (
                    np.asarray(cls_keys, dtype=np.int64),
                    np.asarray([self._staged[k][0] for k in cls_keys], dtype=np.uint8),
                )
            if wh_keys:
                out[WITHHELD] = (
                    np.asarray(wh_keys, dtype=np.int64),
                    np.asarray([self._staged[k][1] for k in wh_keys], dtype=bool),
                )
            return out

    # -- conflicts -----------------------------------------------------------

    def conflicts(self) -> Tuple[Conflict, ...]:
        """All current conflicts as sorted ``(point index, field)`` pairs."""
        with self._lock:
            self._check_writeable()
            state = self._workspace._state
            with state.lock:
                state.check_open()
                current = state.current_tracker()
                return self._compute_conflicts(current)

    def _compute_conflicts(self, current: _WriteTracker) -> Tuple[Conflict, ...]:
        if not self._staged:
            return ()
        indices = np.fromiter(
            sorted(self._staged.keys()), dtype=np.int64, count=len(self._staged)
        )
        cls_written = np.asarray(
            [self._staged[int(i)][0] is not None for i in indices], dtype=bool
        )
        wh_written = np.asarray(
            [self._staged[int(i)][1] is not None for i in indices], dtype=bool
        )
        latest = current.lookup(indices)
        out: List[Conflict] = []
        cls_conflict = cls_written & (latest[:, 0] > np.uint64(self._base_seq))
        wh_conflict = wh_written & (latest[:, 1] > np.uint64(self._base_seq))
        conflicting_positions = np.flatnonzero(cls_conflict | wh_conflict)
        for pos in conflicting_positions:
            index = int(indices[pos])
            if cls_conflict[pos]:
                out.append(Conflict(index, CLASSIFICATION))
            if wh_conflict[pos]:
                out.append(Conflict(index, WITHHELD))
        return tuple(out)

    # -- commit --------------------------------------------------------------

    def commit(self) -> CommitInfo:
        """Confirm the whole correction, or raise :class:`ConflictError`."""
        with self._lock:
            self._check_writeable()
            state = self._workspace._state
            with state.lock:
                state.check_open()
                current = state.current_tracker()
                conflicts = self._compute_conflicts(current)
                if conflicts:
                    raise ConflictError(conflicts)

                indices = np.fromiter(
                    sorted(self._staged.keys()),
                    dtype=np.int64,
                    count=len(self._staged),
                )
                masks = np.zeros(indices.size, dtype=np.uint8)
                cls_vals = np.zeros(indices.size, dtype=np.uint8)
                wh_vals = np.zeros(indices.size, dtype=np.uint8)
                for pos, index in enumerate(indices):
                    value = self._staged[int(index)]
                    if value[0] is not None:
                        masks[pos] |= 0b01
                        cls_vals[pos] = value[0]
                    if value[1] is not None:
                        masks[pos] |= 0b10
                        wh_vals[pos] = 1 if value[1] else 0

                # Validate the final values against the source before writing.
                if np.any(cls_vals[masks.astype(bool)] > 255):  # pragma: no cover
                    raise ValueError("classification values must be in 0..255")

                seq = state.seq + 1
                record = _CommitRecord(
                    seq=seq,
                    indices=indices,
                    masks=masks,
                    classification=cls_vals,
                    withheld=wh_vals,
                )
                if indices.size:
                    info = state.commit(record)
                else:
                    # An empty correction is a no-op but still gets a sequence
                    # number so ordering stays well defined.
                    state.seq = seq
                    info = CommitInfo(seq=seq, point_count=0, fields=())
                self._committed = True
                self._closed = True
                return info

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "Correction":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None and not self._committed:
            try:
                self.commit()
            except BaseException:
                self.close()
                raise
        else:
            self.close()

    def __repr__(self) -> str:
        return (
            f"<Correction base_seq={self._base_seq} "
            f"staged={len(self._staged)} points>"
        )


def _apply_staged(
    base: _Overlay, staged: Mapping[int, Tuple[Optional[int], Optional[bool]]]
) -> _Overlay:
    """Return ``base`` with the staged writes layered on top."""
    if not staged:
        return base
    return _apply_record(base, _staged_as_record(staged))


def _staged_as_record(
    staged: Mapping[int, Tuple[Optional[int], Optional[bool]]]
) -> _CommitRecord:
    indices = np.fromiter(sorted(staged.keys()), dtype=np.int64, count=len(staged))
    masks = np.zeros(indices.size, dtype=np.uint8)
    cls_vals = np.zeros(indices.size, dtype=np.uint8)
    wh_vals = np.zeros(indices.size, dtype=np.uint8)
    for pos, index in enumerate(indices):
        cls, wh = staged[int(index)]
        if cls is not None:
            masks[pos] |= 0b01
            cls_vals[pos] = int(cls)
        if wh is not None:
            masks[pos] |= 0b10
            wh_vals[pos] = 1 if wh else 0
    return _CommitRecord(
        seq=0,
        indices=indices,
        masks=masks,
        classification=cls_vals,
        withheld=wh_vals,
    )


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------


def _read_manifest(directory: Path) -> Dict[str, Any]:
    path = directory / _MANIFEST_NAME
    try:
        raw = _read_bytes(path)
    except FileNotFoundError as exc:
        raise WorkspaceNotFound(f"no review workspace at {directory}") from exc
    except OSError as exc:
        raise WorkspaceCorrupted(f"cannot read workspace manifest {path}: {exc}") from exc
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkspaceCorrupted(f"corrupt workspace manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise WorkspaceCorrupted(f"corrupt workspace manifest {path}")
    if manifest.get("format") != WORKSPACE_FORMAT:
        raise WorkspaceCorrupted(f"unrecognised workspace format in {path}")
    if manifest.get("format_version") != WORKSPACE_FORMAT_VERSION:
        raise WorkspaceCorrupted(
            f"unsupported workspace format version {manifest.get('format_version')!r}"
        )
    return manifest


def _cleanup_orphans(directory: Path, manifest: Mapping[str, Any]) -> None:
    """Remove temporary and unreferenced workspace files.

    Only files whose names match the workspace's own prefixes are considered,
    so a source LAS or unrelated file in the same directory is never touched.
    Files belonging to a snapshot that is registered but whose manifest write
    did not complete are also removed; an fsynced snapshot only becomes
    visible through the manifest.
    """
    referenced = set(manifest.get("journals", []))
    base = manifest.get("base")
    if base:
        referenced.add(base)
    for entry in manifest.get("snapshots", {}).values():
        referenced.add(entry["file"])
    for path in directory.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if not (
            name.startswith(_BASE_PREFIX)
            or name.startswith(_JOURNAL_PREFIX)
            or name.startswith(_SNAPSHOT_PREFIX)
            or name.startswith(_TMP_PREFIX)
            or (name.startswith(".") and ".tmp-" in name)
        ):
            continue
        if name in referenced:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:  # pragma: no cover - best effort cleanup
            pass


# ---------------------------------------------------------------------------
# Workspace state: open, compact, close
# ---------------------------------------------------------------------------


def _state_open(directory: Path, source: _Source) -> _State:
    manifest = _read_manifest(directory)
    fingerprint = manifest.get("source", {})
    if fingerprint.get("path") != str(source.path):
        raise WorkspaceNotFound(
            f"workspace {directory} belongs to {fingerprint.get('path')!r}, "
            f"not {str(source.path)!r}"
        )
    if fingerprint.get("size") != source.size:
        raise SourceChanged(
            f"source {source.path} changed size since the workspace was created "
            f"({fingerprint.get('size')} -> {source.size})"
        )
    if fingerprint.get("point_count") != source.point_count:
        raise SourceChanged(
            f"source {source.path} changed point count since the workspace was "
            "created"
        )

    _cleanup_orphans(directory, manifest)

    base_name = manifest.get("base")
    if not base_name:
        raise WorkspaceCorrupted(f"workspace manifest {directory} has no base file")
    base_overlay, base_tracker, base_seq, base_points = _read_base_file(
        directory / base_name
    )
    if base_points != source.point_count:
        raise WorkspaceCorrupted(
            f"workspace base point count {base_points} != source point count "
            f"{source.point_count}"
        )

    journal_names = list(manifest.get("journals", []))
    for name in journal_names:
        if not (directory / name).exists():
            raise WorkspaceCorrupted(f"workspace journal is missing: {name}")
    loaded, truncated = _load_journals(directory, journal_names, source.point_count)
    if truncated:
        _recover_truncated_journals(directory, loaded, truncated)

    state = _State(
        directory=directory,
        manifest=manifest,
        source=source,
        base_overlay=base_overlay,
        base_tracker=base_tracker,
        base_seq=base_seq,
        journals=loaded,
    )
    # A journal is started eagerly for the next commits.
    state.ensure_journal()
    return state



# ---------------------------------------------------------------------------
# Opening and creating workspaces
# ---------------------------------------------------------------------------


_WORKSPACES_BY_DIRECTORY: Dict[str, ReviewWorkspace] = {}
_WORKSPACE_REGISTRY_LOCK = threading.RLock()


def _register_workspace(workspace: ReviewWorkspace) -> None:
    """Remember the live workspace for each directory.

    Independent callers (threads, nested code) get the same object, so they
    share one journal handle and one in-memory confirmed version.  A workspace
    closed by a caller is reopened transparently on the next use.
    """
    key = str(workspace.directory)
    with _WORKSPACE_REGISTRY_LOCK:
        existing = _WORKSPACES_BY_DIRECTORY.get(key)
        if existing is not None and not existing._state.closed:
            # Hand our duplicate handle's lease back; the registered one owns it.
            duplicate = workspace
            _WORKSPACES_BY_DIRECTORY[key] = existing
            duplicate._state.source.close()
            duplicate._state.closed = True
            return
        _WORKSPACES_BY_DIRECTORY[key] = workspace


def _lookup_workspace(key: str) -> Optional[ReviewWorkspace]:
    with _WORKSPACE_REGISTRY_LOCK:
        workspace = _WORKSPACES_BY_DIRECTORY.get(key)
        if workspace is None or workspace._state.closed:
            _WORKSPACES_BY_DIRECTORY.pop(key, None)
            return None
        return workspace


def get_review_workspace(
    source: Union[str, os.PathLike[str]], directory: Union[str, os.PathLike[str], None] = None
) -> ReviewWorkspace:
    """Return the live workspace for a directory, opening it if needed.

    Used when multiple independent callers inside one process should share the
    same confirmed version.  :func:`open_review_workspace` always creates a new
    handle; this helper reuses an existing, still-open one.
    """
    directory_path = (
        Path(directory).expanduser().resolve()
        if directory is not None
        else Path(source).expanduser().resolve().parent
    )
    existing = _lookup_workspace(str(directory_path))
    if existing is not None:
        return existing
    return open_review_workspace(source, directory_path)


def create_review_workspace(
    source: Union[str, os.PathLike[str]],
    directory: Union[str, os.PathLike[str], None] = None,
    *,
    overwrite: bool = False,
) -> ReviewWorkspace:
    """Create a review workspace for ``source``.

    Parameters
    ----------
    source:
        Path to an uncompressed LAS 1.4 file with standard point format 6.
    directory:
        Directory for the workspace files.  Defaults to the source's
        directory.  The source LAS itself is never modified.
    overwrite:
        Remove an existing workspace's files before creating a new one.  This
        only touches files owned by the workspace (manifest, base, journals,
        snapshots, temporaries); the source LAS is never removed.
    """
    source_obj = _Source(source)
    directory_path = (
        Path(directory).expanduser().resolve()
        if directory is not None
        else source_obj.path.parent
    )
    directory_path.mkdir(parents=True, exist_ok=True)
    manifest_path = directory_path / _MANIFEST_NAME

    live = _lookup_workspace(str(directory_path))
    if live is not None:
        if not overwrite:
            raise WorkspaceExists(
                f"a review workspace already exists at {directory_path}"
            )
        live.close()
    if manifest_path.exists():
        if not overwrite:
            raise WorkspaceExists(f"a review workspace already exists at {directory_path}")
        old = _read_manifest(directory_path)
        _remove_workspace_files(directory_path, old)

    base_name = _new_file_name(_BASE_PREFIX, directory_path, _OVERLAY_SUFFIX)
    journal_name = _new_file_name(_JOURNAL_PREFIX, directory_path, _JOURNAL_SUFFIX)
    empty = _Overlay()
    empty_tracker = _WriteTracker.empty(source_obj.point_count)
    _write_base_file(
        directory_path / base_name, empty, empty_tracker, 0, source_obj.point_count
    )
    fd = os.open(
        str(directory_path / journal_name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
    )
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_directory(directory_path)

    manifest = {
        "format": WORKSPACE_FORMAT,
        "format_version": WORKSPACE_FORMAT_VERSION,
        "source": source_obj.fingerprint(),
        "base": base_name,
        "journals": [journal_name],
        "snapshots": {},
        "created_ns": time.time_ns(),
        "compactions": 0,
    }
    _atomic_write_json(manifest_path, manifest)

    state = _State(
        directory=directory_path,
        manifest=manifest,
        source=source_obj,
        base_overlay=empty,
        base_tracker=empty_tracker,
        base_seq=0,
        journals=[(journal_name, [])],
    )
    workspace = ReviewWorkspace(directory_path, source_obj.path, state=state)
    _register_workspace(workspace)
    return workspace


def open_review_workspace(
    source: Union[str, os.PathLike[str]],
    directory: Union[str, os.PathLike[str], None] = None,
) -> ReviewWorkspace:
    """Reopen an existing review workspace for ``source``.

    All confirmed corrections, snapshots and their point values are recovered;
    any torn trailing journal record is discarded.  If the workspace lives in
    the source's directory (the default) ``directory`` may be omitted.
    """
    directory_path = (
        Path(directory).expanduser().resolve()
        if directory is not None
        else Path(source).expanduser().resolve().parent
    )
    existing = _lookup_workspace(str(directory_path))
    if existing is not None:
        existing._ensure_source_matches(source)
        return existing
    source_obj = _Source(source)
    try:
        state = _state_open(directory_path, source_obj)
    except BaseException:
        source_obj.close()
        raise
    workspace = ReviewWorkspace(directory_path, source_obj.path, state=state)
    _register_workspace(workspace)
    return workspace


def _remove_workspace_files(directory: Path, manifest: Mapping[str, Any]) -> None:
    names = set(manifest.get("journals", []))
    if manifest.get("base"):
        names.add(manifest["base"])
    for entry in manifest.get("snapshots", {}).values():
        names.add(entry["file"])
    names.add(_MANIFEST_NAME)
    for name in names:
        try:
            (directory / name).unlink()
        except FileNotFoundError:
            continue
        except OSError:  # pragma: no cover - best effort
            continue
    _cleanup_orphans(directory, {"journals": [], "base": None, "snapshots": {}})
    _fsync_directory(directory)


#: Convenience alias matching ``laspy.open`` naming.
open_workspace = open_review_workspace
create_workspace = create_review_workspace


# ---------------------------------------------------------------------------
# Disk accounting helpers
# ---------------------------------------------------------------------------


def workspace_storage(directory: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    """Return logical sizes of every file kept for the workspace.

    Counts the manifest, base overlay, journal segments and every registered
    snapshot, plus any leftover temporary files.  Files with the workspace's
    naming prefixes that are not referenced are included too, because they
    still occupy disk until the next open/compaction removes them.  The source
    LAS itself is deliberately *not* counted.
    """
    directory_path = Path(directory)
    manifest = _read_manifest(directory_path)
    referenced = set(manifest.get("journals", []))
    if manifest.get("base"):
        referenced.add(manifest["base"])
    for entry in manifest.get("snapshots", {}).values():
        referenced.add(entry["file"])
    referenced.add(_MANIFEST_NAME)

    files: Dict[str, int] = {}
    for path in directory_path.iterdir():
        if not path.is_file():
            continue
        name = path.name
        owned = (
            name in referenced
            or name.startswith(_BASE_PREFIX)
            or name.startswith(_JOURNAL_PREFIX)
            or name.startswith(_SNAPSHOT_PREFIX)
            or name.startswith(_TMP_PREFIX)
            or (name.startswith(".") and ".tmp-" in name)
        )
        if not owned:
            continue
        try:
            files[name] = path.stat().st_size
        except FileNotFoundError:
            continue
    return {
        "directory": str(directory_path),
        "files": files,
        "total": sum(files.values()),
        "snapshots": dict(manifest.get("snapshots", {})),
    }


def workspace_disk_usage(directory: Union[str, os.PathLike[str]]) -> int:
    """Total logical bytes of the files kept for the workspace."""
    return int(workspace_storage(directory)["total"])
