#!/usr/bin/env python3
"""Acceptance harness for :mod:`laspy.review_workspace`.

Builds the on-site scenario:

* a fixed uncompressed LAS 1.4 point-format-6 file with 2,000,000 points;
* 8,192 scattered points receive 96 consecutive confirmed corrections, each
  changing both classification and withheld;
* a snapshot is registered after correction 16 and after correction 48;
* a compaction runs after all 96 corrections.

It then verifies the current version and both snapshots read correctly and
that everything kept for the workspace (source LAS excluded) is <= 4 MiB,
including recovery data and temporaries that survive compaction.

Usage:
    python scripts/review_workspace_acceptance.py --workdir /tmp/rvw-accept
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import laspy  # noqa: E402
from laspy import review_workspace as RW  # noqa: E402

MIB = 1024 * 1024
POINT_COUNT = 2_000_000
CORRECTED_POINTS = 8_192
BATCHES = 96
SNAPSHOT_AFTER = (16, 48)
LIMIT_BYTES = 4 * MIB

FORMAT6_FIELDS = (
    "X", "Y", "Z", "intensity", "bit_fields", "classification_flags",
    "classification", "user_data", "scan_angle", "point_source_id", "gps_time",
)


def build_source(path: Path, seed: int = 20261212) -> np.ndarray:
    """Write the 2M-point fixed source and return its point-format-6 array."""
    rng = np.random.default_rng(seed)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [1e-3, 1e-3, 1e-3]
    header.offsets = [500000.0, 4000000.0, 0.0]
    n = POINT_COUNT
    xs = rng.integers(-200_000, 200_000, n, dtype=np.int32)
    ys = rng.integers(-200_000, 200_000, n, dtype=np.int32)
    zs = rng.integers(0, 50_000, n, dtype=np.int32)
    intensity = rng.integers(0, 65_536, n, dtype=np.uint16)
    bit_fields = rng.integers(0, 256, n, dtype=np.uint8) & 0b1010_0000
    flags = rng.integers(0, 16, n, dtype=np.uint8)
    classification = rng.integers(0, 64, n, dtype=np.uint8)
    user_data = rng.integers(0, 256, n, dtype=np.uint8)
    scan_angle = rng.integers(-30_000, 30_000, n, dtype=np.int16)
    point_source_id = rng.integers(0, 65_536, n, dtype=np.uint16)
    gps_time = rng.random(n).astype(np.float64) * 1e9

    dtype = laspy.PointFormat(6).dtype()
    array = np.empty(n, dtype=dtype)
    array["X"] = xs
    array["Y"] = ys
    array["Z"] = zs
    array["intensity"] = intensity
    array["bit_fields"] = bit_fields
    array["classification_flags"] = flags
    array["classification"] = classification
    array["user_data"] = user_data
    array["scan_angle"] = scan_angle
    array["point_source_id"] = point_source_id
    array["gps_time"] = gps_time
    header.point_count = n
    with laspy.open(str(path), mode="w", header=header, do_compress=False) as writer:
        chunk = 500_000
        for start in range(0, n, chunk):
            writer.write_points(
                laspy.ScaleAwarePointRecord(
                    array[start : start + chunk].copy(),
                    header.point_format,
                    header.scales,
                    header.offsets,
                )
            )
    return array


def plan_batches(rng: np.random.Generator) -> Tuple[np.ndarray, List[Dict[str, Tuple[int, int, int]]]]:
    """Return corrected indices and per-batch target values.

    Every batch changes both fields of the same 8,192 scattered points, so
    each correction after the first must merge cleanly rather than racing.
    """
    indices = np.sort(
        rng.choice(POINT_COUNT, size=CORRECTED_POINTS, replace=False)
    ).astype(np.int64)
    batches: List[Dict[str, Tuple[int, int, int]]] = []
    for b in range(BATCHES):
        classes = rng.integers(1, 32, size=indices.size).astype(np.uint8)
        withheld = rng.integers(0, 2, size=indices.size).astype(bool)
        batches.append({"classification": classes, "withheld": withheld})
    return indices, batches


def apply_batches(workspace: RW.ReviewWorkspace, indices: np.ndarray, batches, snapshots: Dict[int, Tuple[str, RW.Snapshot]]) -> None:
    for number, batch in enumerate(batches, start=1):
        correction = workspace.begin_correction()
        correction.set_classification(indices, batch["classification"])
        correction.set_withheld(indices, batch["withheld"])
        correction.commit()
        if number in SNAPSHOT_AFTER:
            name = f"after-{number:02d}"
            snapshots[number] = (name, workspace.create_snapshot(name, open=True))


def check(name: str, ok: bool, detail: str, report: List[Dict]) -> None:
    report.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="/tmp/rvw-accept")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    workdir = Path(args.workdir).expanduser().resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    source_path = workdir / "survey.las"
    workspace_dir = workdir / "workspace"
    workspace_dir.mkdir()

    report: List[Dict] = []
    timings: Dict[str, float] = {}
    rng = np.random.default_rng(args.seed)

    started = time.time()
    source_array = build_source(source_path, seed=args.seed)
    timings["build_source_s"] = round(time.time() - started, 2)
    with laspy.open(str(source_path)) as reader:
        source_header = reader.header
    offset_to_points = source_header.offset_to_point_data
    check(
        "source is LAS 1.4 point format 6",
        source_header.version == "1.4"
        and source_header.point_format.id == 6
        and source_path.stat().st_size == offset_to_points + POINT_COUNT * 30,
        f"{source_path.stat().st_size} bytes, points at {offset_to_points}",
        report,
    )

    started = time.time()
    workspace = RW.create_review_workspace(str(source_path), str(workspace_dir))
    timings["create_s"] = round(time.time() - started, 3)

    indices, batches = plan_batches(rng)
    snapshots: Dict[int, Tuple[str, RW.Snapshot]] = {}
    started = time.time()
    apply_batches(workspace, indices, batches, snapshots)
    timings["corrections_s"] = round(time.time() - started, 2)
    check(
        "all 96 corrections confirmed",
        workspace.current_seq == BATCHES,
        f"seq={workspace.current_seq}",
        report,
    )

    started = time.time()
    info = workspace.compact()
    timings["compact_s"] = round(time.time() - started, 3)
    check(
        "compaction completed after all corrections",
        info.seq == BATCHES and info.point_count == CORRECTED_POINTS,
        str(info),
        report,
    )

    # ---- correctness of current version and both snapshots ----------------
    current = workspace.begin_read()
    got = current.read(indices)
    check(
        "current version has final batch values",
        np.array_equal(got.classification, batches[-1]["classification"])
        and np.array_equal(got.withheld, batches[-1]["withheld"]),
        f"{indices.size} points",
        report,
    )

    for number, (name, snapshot) in snapshots.items():
        values = snapshot.read(indices)
        expected = batches[number - 1]
        check(
            f"snapshot {name} reads batch-{number} values",
            snapshot.seq == number
            and np.array_equal(values.classification, expected["classification"])
            and np.array_equal(values.withheld, expected["withheld"]),
            f"seq={snapshot.seq}",
            report,
        )

    # Source file and untouched fields of corrected points stay intact.
    source_again = np.fromfile(
        source_path, dtype=laspy.PointFormat(6).dtype(), offset=offset_to_points
    )
    check(
        "source LAS is byte-for-byte unchanged",
        np.array_equal(source_again, source_array),
        "all 2,000,000 records identical",
        report,
    )
    for field in FORMAT6_FIELDS:
        if field in ("classification", "classification_flags"):
            continue
        if not np.array_equal(source_again[field], source_array[field]):
            check(f"source field {field} untouched", False, "", report)
            break
    else:
        check("all non-corrected fields untouched", True, "", report)

    # ---- storage accounting ------------------------------------------------
    storage = RW.workspace_storage(str(workspace_dir))
    check(
        "workspace files (source excluded) <= 4 MiB",
        storage["total"] <= LIMIT_BYTES,
        f"{storage['total']} bytes = {storage['total'] / MIB:.3f} MiB "
        f"({len(storage['files'])} files)",
        report,
    )
    for name, size in sorted(storage["files"].items()):
        print(f"    {size:>9} B  {name}")

    # ---- restart recovery --------------------------------------------------
    workspace.close()
    for snapshot in snapshots.values():
        snapshot[1].close()
    reopened = RW.open_review_workspace(str(source_path), str(workspace_dir))
    check(
        "reopened workspace keeps every confirmed correction",
        reopened.current_seq == BATCHES,
        f"seq={reopened.current_seq}",
        report,
    )
    got = reopened.read_points(indices)
    check(
        "reopened current version matches final batch",
        np.array_equal(got.classification, batches[-1]["classification"])
        and np.array_equal(got.withheld, batches[-1]["withheld"]),
        "",
        report,
    )
    for number, (name, _) in snapshots.items():
        view = reopened.open_snapshot(name)
        values = view.read(indices)
        expected = batches[number - 1]
        check(
            f"reopened snapshot {name} still reads registration-time values",
            np.array_equal(values.classification, expected["classification"])
            and np.array_equal(values.withheld, expected["withheld"]),
            "",
            report,
        )
        view.close()

    storage_after = RW.workspace_storage(str(workspace_dir))
    check(
        "storage after reopen still <= 4 MiB",
        storage_after["total"] <= LIMIT_BYTES,
        f"{storage_after['total']} bytes",
        report,
    )

    reopened.close()
    summary = {
        "ok": all(entry["ok"] for entry in report),
        "checks": report,
        "timings_s": timings,
        "storage": storage_after,
    }
    print("\nsummary:")
    print(json.dumps({k: summary[k] for k in ("ok", "timings_s")}, indent=2))
    print(
        f"workspace total: {storage_after['total']} B "
        f"({storage_after['total'] / MIB:.3f} MiB)"
    )
    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
