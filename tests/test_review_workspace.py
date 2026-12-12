"""Tests for :mod:`laspy.review_workspace`.

The workspace keeps the source LAS immutable and records reviewer
corrections in a small durable journal/overlay.  These tests cover the
semantics required by the on-site review workflow: correction isolation,
write-write conflict detection, named snapshots, compaction, and crash
recovery.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

import laspy
from laspy import review_workspace as RW


N_POINTS = 500
SCALES = [0.001, 0.001, 0.001]
OFFSETS = [1000.0, 2000.0, 0.0]


def make_source(path: Path, n: int = N_POINTS, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = SCALES
    header.offsets = OFFSETS
    dtype = laspy.PointFormat(6).dtype()
    array = np.zeros(n, dtype=dtype)
    array["X"] = rng.integers(-100_000, 100_000, n, dtype=np.int32)
    array["Y"] = rng.integers(-100_000, 100_000, n, dtype=np.int32)
    array["Z"] = rng.integers(0, 10_000, n, dtype=np.int32)
    array["intensity"] = rng.integers(0, 65_536, n, dtype=np.uint16)
    array["bit_fields"] = rng.integers(0, 256, n, dtype=np.uint8)
    array["classification_flags"] = rng.integers(0, 16, n, dtype=np.uint8)
    array["classification"] = rng.integers(0, 32, n, dtype=np.uint8)
    array["user_data"] = rng.integers(0, 256, n, dtype=np.uint8)
    array["scan_angle"] = rng.integers(-30_000, 30_000, n, dtype=np.int16)
    array["point_source_id"] = rng.integers(0, 65_536, n, dtype=np.uint16)
    array["gps_time"] = rng.random(n)
    header.point_count = n
    las = laspy.LasData(header)
    las.points = laspy.ScaleAwarePointRecord(
        array.copy(), header.point_format, header.scales, header.offsets
    )
    las.write(str(path))
    return array


@pytest.fixture()
def source(tmp_path: Path) -> Path:
    path = tmp_path / "survey.las"
    make_source(path)
    return path


@pytest.fixture()
def workspace(source: Path, tmp_path: Path):
    ws = RW.create_review_workspace(str(source), str(tmp_path / "ws"))
    yield ws
    ws.close()


def read_all(ws) -> tuple[np.ndarray, np.ndarray]:
    view = ws.begin_read()
    try:
        values = view.read()
    finally:
        view.close()
    return values.classification, values.withheld


def withheld_bit(array: np.ndarray) -> np.ndarray:
    return (array["classification_flags"] & 0b100) != 0


# ---------------------------------------------------------------------------
# Source handling
# ---------------------------------------------------------------------------


def test_source_must_be_point_format_6(tmp_path: Path):
    path = tmp_path / "fmt7.las"
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.point_count = 4
    las = laspy.LasData(header)
    las.points = laspy.ScaleAwarePointRecord.zeros(4, header=header)
    las.write(str(path))
    with pytest.raises(RW.InvalidSource):
        RW.create_review_workspace(str(path), str(tmp_path / "ws"))


def test_source_must_be_uncompressed_las(tmp_path: Path):
    with pytest.raises(RW.InvalidSource):
        RW.create_review_workspace(
            str(Path(__file__).parent / "data" / "simple.laz"),
            str(tmp_path / "ws"),
        )


def test_source_must_exist(tmp_path: Path):
    with pytest.raises(RW.InvalidSource):
        RW.create_review_workspace(str(tmp_path / "nope.las"), str(tmp_path / "ws"))


def test_source_las_is_never_modified(source: Path, workspace, tmp_path: Path):
    before = source.read_bytes()
    correction = workspace.begin_correction()
    correction.set_classification([0, 1, 2], 17)
    correction.set_withheld([0], True)
    correction.commit()
    workspace.compact()
    workspace.close()
    assert source.read_bytes() == before


# ---------------------------------------------------------------------------
# Correction reads/writes
# ---------------------------------------------------------------------------


def test_reads_are_zero_based_and_see_base_plus_own_changes(workspace, source):
    las = laspy.read(str(source))
    source_cls = np.asarray(las.classification, dtype=np.uint8)
    source_wh = withheld_bit(las.points.array)

    correction = workspace.begin_correction()
    fresh = correction.read([0, 250, 499])
    assert np.array_equal(fresh.classification, source_cls[[0, 250, 499]])
    assert np.array_equal(fresh.withheld, source_wh[[0, 250, 499]])

    correction.set_classification([0, 499], 200)
    correction.set_withheld([250], True)
    values = correction.read([0, 250, 499])
    assert values.classification.tolist() == [200, source_cls[250], 200]
    assert values.withheld.tolist() == [
        bool(source_wh[0]),
        True,
        bool(source_wh[499]),
    ]

    # Another correction opened now does not see the uncommitted writes.
    other = workspace.begin_correction()
    assert other.read([0]).classification.tolist() == [int(source_cls[0])]


def test_commit_is_visible_to_new_readers_only(workspace, source):
    stale = workspace.begin_read()
    correction = workspace.begin_correction()
    correction.set_classification([10], 99)
    correction.commit()
    fresh = workspace.begin_read()
    assert fresh.read([10]).classification.tolist() == [99]
    assert stale.read([10]).classification.tolist() != [99]
    stale.close()
    fresh.close()


def test_uncommitted_correction_does_not_leak(workspace, source):
    original = np.asarray(laspy.read(str(source)).classification, dtype=np.uint8)
    correction = workspace.begin_correction()
    correction.set_classification([3], 123)
    correction.close()
    assert np.array_equal(read_all(workspace)[0], original)


def test_other_point_fields_stay_at_source_values(workspace, source):
    array = np.fromfile(
        str(source),
        dtype=laspy.PointFormat(6).dtype(),
        offset=laspy.open(str(source)).header.offset_to_point_data,
    )
    correction = workspace.begin_correction()
    correction.set_classification(range(20), 30)
    correction.set_withheld(range(20), True)
    correction.commit()
    after = np.fromfile(
        str(source),
        dtype=laspy.PointFormat(6).dtype(),
        offset=laspy.open(str(source)).header.offset_to_point_data,
    )
    for field in array.dtype.names:
        if field in ("classification", "classification_flags"):
            continue
        assert np.array_equal(after[field], array[field])
    # Withheld lives in classification_flags: only that bit may change.
    changed = array["classification_flags"][:20] ^ after["classification_flags"][:20]
    assert np.all(changed & 0b11111011 == 0)


def test_invalid_indices_and_values_are_rejected(workspace):
    correction = workspace.begin_correction()
    with pytest.raises(IndexError):
        correction.read([N_POINTS])
    with pytest.raises(IndexError):
        correction.read([-1])
    with pytest.raises(IndexError):
        correction.set_classification([N_POINTS], 3)
    with pytest.raises(ValueError):
        correction.set_classification([0], 256)
    with pytest.raises(ValueError):
        correction.set_classification([0, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        correction.set_field("intensity", [0], 1)


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------


def test_write_write_conflict_rejects_whole_correction(workspace, source):
    source_cls = int(np.asarray(laspy.read(str(source)).classification)[7])
    first = workspace.begin_correction()
    second = workspace.begin_correction()

    first.set_classification([7], 12)
    first.commit()

    second.set_classification([7], 13)
    second.set_withheld([9], True)  # unrelated write must not be applied either
    conflicts = second.conflicts()
    assert conflicts == (RW.Conflict(7, RW.CLASSIFICATION),)
    with pytest.raises(RW.ConflictError) as info:
        second.commit()
    assert info.value.conflicts == (RW.Conflict(7, RW.CLASSIFICATION),)

    values = workspace.read_points([7, 9])
    assert values.classification[0] == 12
    assert values.withheld[1].item() == bool(
        withheld_bit(laspy.read(str(source)).points.array)[9]
    )
    assert source_cls != 12


def test_restoring_original_value_still_conflicts(workspace, source):
    source_cls = int(np.asarray(laspy.read(str(source)).classification)[7])
    stale = workspace.begin_correction()

    changer = workspace.begin_correction()
    changer.set_classification([7], 21)
    changer.commit()
    restorer = workspace.begin_correction()
    restorer.set_classification([7], source_cls)
    restorer.commit()
    assert workspace.read_points([7]).classification[0] == source_cls

    stale.set_classification([7], 22)
    with pytest.raises(RW.ConflictError) as info:
        stale.commit()
    assert info.value.conflicts == (RW.Conflict(7, RW.CLASSIFICATION),)


def test_different_fields_on_same_point_both_succeed(workspace):
    left = workspace.begin_correction()
    right = workspace.begin_correction()
    left.set_classification([4], 11)
    right.set_withheld([4], True)
    left.commit()
    right.commit()
    values = workspace.read_points([4])
    assert values.classification[0] == 11
    assert bool(values.withheld[0]) is True


def test_same_value_write_still_conflicts(workspace):
    a = workspace.begin_correction()
    b = workspace.begin_correction()
    a.set_classification([2], 5)
    a.commit()
    b.set_classification([2], 5)
    with pytest.raises(RW.ConflictError):
        b.commit()


def test_conflict_reports_every_point_and_field(workspace):
    a = workspace.begin_correction()
    b = workspace.begin_correction()
    a.set_classification([1, 2], 3)
    a.set_withheld([2], True)
    a.commit()
    b.set_classification([1, 2], 4)
    b.set_withheld([2], False)
    b.set_classification([], 0) if False else None
    with pytest.raises(RW.ConflictError) as info:
        b.commit()
    assert info.value.conflicts == (
        RW.Conflict(1, RW.CLASSIFICATION),
        RW.Conflict(2, RW.CLASSIFICATION),
        RW.Conflict(2, RW.WITHHELD),
    )


def test_correction_cannot_be_committed_twice(workspace):
    correction = workspace.begin_correction()
    correction.set_classification([0], 2)
    correction.commit()
    with pytest.raises(RW.ReviewWorkspaceError):
        correction.commit()


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def test_two_snapshots_keep_their_own_values(workspace):
    first = workspace.begin_correction()
    first.set_classification([1], 40)
    first.commit()
    snap_a = workspace.create_snapshot("a", open=True)

    second = workspace.begin_correction()
    second.set_classification([1], 41)
    second.set_withheld([1], True)
    second.commit()
    snap_b = workspace.create_snapshot("b", open=True)

    third = workspace.begin_correction()
    third.set_classification([1], 42)
    third.commit()

    assert snap_a.read([1]).classification.tolist() == [40]
    assert snap_a.read([1]).withheld.tolist() == [False] or snap_a.read(
        [1]
    ).withheld.tolist() == [bool(workspace.source_withheld([1])[0])]
    assert snap_b.read([1]).classification.tolist() == [41]
    assert snap_b.read([1]).withheld.tolist() == [True]
    assert workspace.read_points([1]).classification.tolist() == [42]


def test_snapshots_survive_restart(workspace, source, tmp_path):
    first = workspace.begin_correction()
    first.set_classification([3, 4], [10, 11])
    first.commit()
    workspace.create_snapshot("morning")
    second = workspace.begin_correction()
    second.set_classification([3, 4], [20, 21])
    second.commit()
    workspace.create_snapshot("evening")
    workspace.close()

    reopened = RW.open_review_workspace(str(source), str(tmp_path / "ws"))
    try:
        assert reopened.open_snapshot("morning").read([3, 4]).classification.tolist() == [
            10,
            11,
        ]
        assert reopened.open_snapshot("evening").read([3, 4]).classification.tolist() == [
            20,
            21,
        ]
        assert reopened.read_points([3, 4]).classification.tolist() == [20, 21]
    finally:
        reopened.close()


def test_duplicate_snapshot_name_is_rejected(workspace):
    workspace.create_snapshot("same")
    with pytest.raises(RW.SnapshotExists):
        workspace.create_snapshot("same")


def test_unknown_snapshot_name(workspace):
    with pytest.raises(RW.WorkspaceNotFound):
        workspace.open_snapshot("missing")


def test_snapshot_keeps_working_after_compaction(workspace):
    correction = workspace.begin_correction()
    correction.set_withheld([5], True)
    correction.commit()
    snapshot = workspace.create_snapshot("before", open=True)
    later = workspace.begin_correction()
    later.set_withheld([5], False)
    later.commit()
    workspace.compact()
    assert snapshot.read([5]).withheld.tolist() == [True]
    assert workspace.read_points([5]).withheld.tolist() == [False]


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------


def test_compaction_keeps_confirmed_values(workspace, source):
    rng = np.random.default_rng(3)
    expected_cls = np.asarray(laspy.read(str(source)).classification, dtype=np.uint8).copy()
    expected_wh = withheld_bit(laspy.read(str(source)).points.array).copy()
    for _ in range(20):
        indices = rng.choice(N_POINTS, size=17, replace=False)
        classes = rng.integers(0, 64, size=indices.size).astype(np.uint8)
        flags = rng.integers(0, 2, size=indices.size).astype(bool)
        correction = workspace.begin_correction()
        correction.set_classification(indices, classes)
        correction.set_withheld(indices, flags)
        correction.commit()
        expected_cls[indices] = classes
        expected_wh[indices] = flags

    workspace.compact()
    got_cls, got_wh = read_all(workspace)
    assert np.array_equal(got_cls, expected_cls)
    assert np.array_equal(got_wh, expected_wh)

    workspace.close()
    reopened = RW.open_review_workspace(
        str(source), str(workspace.directory)
    )
    try:
        got_cls, got_wh = read_all(reopened)
        assert np.array_equal(got_cls, expected_cls)
        assert np.array_equal(got_wh, expected_wh)
    finally:
        reopened.close()


def test_compaction_reduces_storage(workspace):
    for i in range(40):
        correction = workspace.begin_correction()
        correction.set_classification([i % N_POINTS], i % 255 + 1)
        correction.set_withheld([i % N_POINTS], bool(i % 2))
        correction.commit()
    before = RW.workspace_disk_usage(str(workspace.directory))
    workspace.compact()
    after = RW.workspace_disk_usage(str(workspace.directory))
    assert after < before
    assert len(
        [name for name in os.listdir(workspace.directory) if name.startswith("rvw-journal-")]
    ) == 1


def test_commit_during_compaction_is_kept(workspace, monkeypatch):
    correction = workspace.begin_correction()
    correction.set_classification([0], 7)
    correction.commit()

    original_write_base = RW._write_base_file
    gate = threading.Event()
    release = threading.Event()

    def slow_write(*args, **kwargs):
        gate.set()
        release.wait(timeout=10)
        return original_write_base(*args, **kwargs)

    monkeypatch.setattr(RW, "_write_base_file", slow_write)
    result = {}

    def run_compaction():
        result["info"] = workspace.compact()

    thread = threading.Thread(target=run_compaction)
    thread.start()
    assert gate.wait(timeout=10)
    # While compaction is mid-flight a correction can still be confirmed and
    # existing readers/snapshots can still read.
    snapshot = workspace.create_snapshot("mid", open=True)
    mid = workspace.begin_correction()
    mid.set_withheld([0], True)
    mid.set_classification([1], 9)
    mid.commit()
    release.set()
    thread.join(timeout=20)
    monkeypatch.undo()

    assert not thread.is_alive()
    assert result["info"].seq == 2
    assert workspace.read_points([0, 1]).classification.tolist() == [7, 9]
    assert workspace.read_points([0]).withheld.tolist() == [True]
    assert snapshot.read([0]).withheld.tolist() == [bool(workspace.source_withheld([0])[0])]

    workspace.close()
    reopened = RW.open_review_workspace(str(workspace.source_path), str(workspace.directory))
    try:
        assert reopened.read_points([0, 1]).classification.tolist() == [7, 9]
        assert "mid" in reopened.snapshot_names()
    finally:
        reopened.close()


def test_old_read_transaction_survives_compaction(workspace):
    correction = workspace.begin_correction()
    correction.set_classification([6], 8)
    correction.commit()
    view = workspace.begin_read()
    later = workspace.begin_correction()
    later.set_classification([6], 9)
    later.commit()
    workspace.compact()
    assert view.read([6]).classification.tolist() == [8]
    assert workspace.read_points([6]).classification.tolist() == [9]
    view.close()


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------


def test_torn_journal_tail_is_discarded(workspace, source):
    correction = workspace.begin_correction()
    correction.set_classification([0], 5)
    correction.commit()
    journal = next(
        workspace.directory / name
        for name in os.listdir(workspace.directory)
        if name.startswith("rvw-journal-")
    )
    workspace.close()

    with open(journal, "ab") as fh:
        fh.write(b"\x00\x00\x00\x00partial")
        fh.flush()
        os.fsync(fh.fileno())

    reopened = RW.open_review_workspace(str(source), str(workspace.directory))
    try:
        assert reopened.current_seq == 1
        assert reopened.read_points([0]).classification.tolist() == [5]
        # The torn tail was truncated, so new commits append cleanly.
        follow_up = reopened.begin_correction()
        follow_up.set_classification([1], 6)
        follow_up.commit()
    finally:
        reopened.close()

    again = RW.open_review_workspace(str(source), str(workspace.directory))
    try:
        assert again.current_seq == 2
        assert again.read_points([0, 1]).classification.tolist() == [5, 6]
    finally:
        again.close()


def test_hard_kill_during_commit_and_compaction(source: Path, tmp_path: Path):
    """Kill -9 a subprocess inside a commit / compaction and verify recovery."""
    workspace_dir = tmp_path / "ws"
    script = textwrap.dedent(
        f"""
        import os, sys
        sys.path.insert(0, {str(Path(RW.__file__).resolve().parent.parent)!r})
        import laspy.review_workspace as RW
        mode = sys.argv[1]
        ws = RW.open_review_workspace({str(source)!r}, {str(workspace_dir)!r})
        correction = ws.begin_correction()
        correction.set_classification([0, 1, 2], 33)
        correction.set_withheld([0], True)
        correction.commit()
        if mode == "compact":
            ws.compact()
        os.kill(os.getpid(), 9)
        """
    )
    env = dict(os.environ)

    RW.create_review_workspace(str(source), str(workspace_dir)).close()
    subprocess.run(
        [sys.executable, "-c", script, "commit"],
        check=False,
        env=env,
    )
    reopened = RW.open_review_workspace(str(source), str(workspace_dir))
    assert reopened.read_points([0, 1, 2]).classification.tolist() == [33, 33, 33]
    assert reopened.read_points([0]).withheld.tolist() == [True]
    reopened.close()

    subprocess.run(
        [sys.executable, "-c", script, "compact"],
        check=False,
        env=env,
    )
    recovered = RW.open_review_workspace(str(source), str(workspace_dir))
    try:
        assert recovered.read_points([0, 1, 2]).classification.tolist() == [33, 33, 33]
        follow_up = recovered.begin_correction()
        follow_up.set_classification([3], 44)
        follow_up.commit()
        assert recovered.compact().seq >= 1
    finally:
        recovered.close()


def test_bad_manifest_reports_workspace_corrupted(source, workspace):
    workspace.close()
    manifest = workspace.directory / "review-workspace.json"
    manifest.write_text("{not json", encoding="utf-8")
    with pytest.raises(RW.WorkspaceCorrupted):
        RW.open_review_workspace(str(source), str(workspace.directory))


def test_source_changed_is_detected(source, workspace):
    workspace.close()
    with open(source, "ab") as fh:
        fh.write(b"\x00" * 4)
    with pytest.raises(RW.SourceChanged):
        RW.open_review_workspace(str(source), str(workspace.directory))


# ---------------------------------------------------------------------------
# Workspace lifecycle / accounting
# ---------------------------------------------------------------------------


def test_workspace_refuses_to_overwrite(source, tmp_path):
    RW.create_review_workspace(str(source), str(tmp_path / "ws")).close()
    with pytest.raises(RW.WorkspaceExists):
        RW.create_review_workspace(str(source), str(tmp_path / "ws"))


def test_workspace_storage_excludes_source(workspace, source):
    correction = workspace.begin_correction()
    correction.set_classification([0], 1)
    correction.commit()
    workspace.create_snapshot("s")
    storage = RW.workspace_storage(str(workspace.directory))
    assert storage["total"] > 0
    assert str(source) not in storage["files"]
    assert storage["total"] == sum(storage["files"].values())


def test_open_again_inside_process_shares_one_handle(source, tmp_path):
    RW.create_review_workspace(str(source), str(tmp_path / "ws")).close()
    first = RW.open_review_workspace(str(source), str(tmp_path / "ws"))
    try:
        second = RW.open_review_workspace(str(source), str(tmp_path / "ws"))
        assert second is first
        assert RW.get_review_workspace(str(source), str(tmp_path / "ws")) is first
    finally:
        first.close()


def test_workspace_is_not_shared_between_handles_after_close(source, tmp_path):
    RW.create_review_workspace(str(source), str(tmp_path / "ws")).close()
    first = RW.open_review_workspace(str(source), str(tmp_path / "ws"))
    first.close()
    second = RW.open_review_workspace(str(source), str(tmp_path / "ws"))
    try:
        assert second is not first
    finally:
        second.close()


def test_closed_workspace_rejects_work(source, tmp_path):
    ws = RW.create_review_workspace(str(source), str(tmp_path / "ws"))
    ws.close()
    with pytest.raises(RW.WorkspaceClosed):
        ws.begin_correction()


def test_compact_with_large_point_count_is_small(tmp_path):
    """A larger 100k-point source keeps workspace overhead tiny."""
    path = tmp_path / "big.las"
    make_source(path, n=100_000)
    ws = RW.create_review_workspace(str(path), str(tmp_path / "ws"))
    try:
        rng = np.random.default_rng(0)
        indices = np.sort(rng.choice(100_000, size=4_096, replace=False))
        for batch in range(8):
            correction = ws.begin_correction()
            correction.set_classification(
                indices, rng.integers(1, 32, size=indices.size).astype(np.uint8)
            )
            correction.set_withheld(indices, rng.integers(0, 2, size=indices.size) > 0)
            correction.commit()
        ws.create_snapshot("one")
        ws.compact()
        assert RW.workspace_disk_usage(str(ws.directory)) < 4 * 1024 * 1024
    finally:
        ws.close()
