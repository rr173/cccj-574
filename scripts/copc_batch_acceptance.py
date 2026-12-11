#!/usr/bin/env python3
"""Acceptance harness for laspy.copc_batch.batch_review.

Builds the legal 24-area river-valley COPC fixture with the exact scale the
task mandates, then verifies:

1. compressed point chunks total >= 16 MiB; pages + common metadata <= 256 KiB;
2. >= 1/4 of compressed chunk bytes come from chunks needed by >= 2 areas and
   >= 1/4 from chunks disjoint from every area;
3. batch delivery equals ground-truth records and an independent per-area
   decoder;
4. actual source bytes read (metered from open to result) <= 1.25x the
   unique-range denominator;
5. submission order does not change per-area points / completeness;
6. the same process still reviews a legal file after a rejected bad file.

Usage:
    python scripts/copc_batch_acceptance.py --workdir /tmp/copc-accept [--keep]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))

import copc_fixture_factory as F  # noqa: E402
import laspy  # noqa: E402
from laspy import batch_review, CopcFileRejected  # noqa: E402

MiB = 1024 * 1024


class CountingFile:
    """Binary file object that counts bytes returned by ``read``."""

    def __init__(self, path: str) -> None:
        self._fh = open(path, "rb")
        self.bytes_read = 0
        self.read_calls = 0

    def read(self, size: int = -1) -> bytes:
        data = self._fh.read(size)
        if not isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        self.bytes_read += len(data)
        self.read_calls += 1
        return bytes(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        return self._fh.tell()

    def seekable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._fh.fileno()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# 24 partially overlapping survey boxes along a winding river
# ---------------------------------------------------------------------------

ROOT_SIDE = 16384.0
LEVEL = 4
VOXEL_SIDE = ROOT_SIDE / (2 ** LEVEL)  # 1024


def river_center_y(x: float) -> float:
    return 8192.0 + 520.0 * np.sin(x / 1500.0)


def design_areas() -> List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]]:
    areas: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]] = []
    for i in range(24):
        cx = 500.0 + i * 640.0
        cy = float(river_center_y(cx))
        half_x = 760.0 + (i % 3) * 60.0       # 760..880
        half_y = 880.0 + (i % 4) * 40.0       # 880..1000
        mn = (cx - half_x, cy - half_y, -60.0)
        mx = (cx + half_x, cy + half_y, 320.0)
        areas.append((i + 1, mn, mx))
    return areas


def voxel_intersects_box(key: F.Key, box) -> bool:
    rmin = np.zeros(3)
    rmax = np.full(3, ROOT_SIDE)
    vmn, vmx = F.voxel_physical_bounds(key, rmin, rmax)
    mn = np.asarray(box[1], dtype=np.float64)
    mx = np.asarray(box[2], dtype=np.float64)
    return bool(np.all(vmn <= mx) and np.all(vmx >= mn))


def classify_nodes(keys: Sequence[F.Key], areas) -> Dict[F.Key, List[int]]:
    need: Dict[F.Key, List[int]] = {}
    for key in keys:
        ids = [aid for aid, mn, mx in areas if voxel_intersects_box(key, (aid, mn, mx))]
        need[key] = ids
    return need


def design_node_keys(areas) -> List[F.Key]:
    keys: List[F.Key] = [(0, 0, 0, 0)]  # root node chunk (small, shared by all)
    # River corridor: level-4 cells x=0..15, y=6..9, z=0.
    for kx in range(16):
        for ky in (6, 7, 8, 9):
            keys.append((LEVEL, kx, ky, 0))
    # Distant disjoint block: x=0..3, y=12..15, z=0.
    for kx in range(4):
        for ky in range(12, 16):
            keys.append((LEVEL, kx, ky, 0))
    # Deterministic unique order.
    seen = set()
    uniq = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            uniq.append(k)
    return uniq


# ---------------------------------------------------------------------------
# Fixture construction with byte-class balancing
# ---------------------------------------------------------------------------

def gen_records_for_key(key: F.Key, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rmin = np.zeros(3)
    rmax = np.full(3, ROOT_SIDE)
    vmn, vmx = F.voxel_physical_bounds(key, rmin, rmax)
    if key == (0, 0, 0, 0):
        # Sparse root-level points spread along the river corridor.
        xs = rng.uniform(0, ROOT_SIDE, n)
        ys = river_center_y(xs) + rng.normal(0, 260, n)
        zs = rng.uniform(20, 220, n)
        rec = F.make_format7_records(
            n, rng,
            int_x=np.rint(xs * 100).astype(np.int32),
            int_y=np.rint(ys * 100).astype(np.int32),
            int_z=np.rint(zs * 100).astype(np.int32),
        )
        return rec
    return F.make_format7_records(n, rng, spatial=(vmn, vmx))


def calibrate_bpp(builder: F.CopcBuilder, style_key: F.Key, n: int = 20000) -> float:
    """Compressed bytes per point for the given voxel's record generator."""
    rec = gen_records_for_key(style_key, n, seed=999)
    comp = builder.compress_chunk(rec)
    return len(comp) / n


def _class_lists(keys: Sequence[F.Key], need: Dict[F.Key, List[int]]) -> Dict[str, List[F.Key]]:
    classes = {"shared": [], "single": [], "disjoint": []}
    for k in keys:
        nids = len(need[k])
        if k == (0, 0, 0, 0) or nids >= 2:
            classes["shared"].append(k)
        elif nids == 1:
            classes["single"].append(k)
        else:
            classes["disjoint"].append(k)
    return classes


def construct_fixture(
    path: str,
    areas,
    counts: Dict[F.Key, int],
) -> Tuple[F.CopcBuilder, Dict[str, Any]]:
    keys = design_node_keys(areas)
    builder = F.CopcBuilder(
        scales=(0.01, 0.01, 0.01), offsets=(0.0, 0.0, 0.0),
        center=(ROOT_SIDE / 2, ROOT_SIDE / 2, ROOT_SIDE / 2),
        halfsize=ROOT_SIDE / 2, spacing=VOXEL_SIDE,
    )
    seed_base = 1234
    for idx, k in enumerate(keys):
        rec = gen_records_for_key(k, counts[k], seed=seed_base + idx)
        builder.add_chunk(k, rec)

    root_entries = [
        (m.key, m.offset, m.size, m.point_count)
        for m in sorted(builder.chunks, key=lambda m: m.key)
    ]
    root_bytes = builder.pack_entries(root_entries)
    root_off = builder.append_bytes(root_bytes)
    root_size = len(root_bytes)
    import struct
    struct.pack_into("<QQ", builder.out, builder._root_field_pos, root_off, root_size)
    struct.pack_into("<Q", builder.out, 247, builder.total_points)
    with open(path, "wb") as fh:
        fh.write(bytes(builder.out))

    layout = {
        "path": path,
        "offset_to_point_data": builder.offset_to_point_data,
        "root_offset": root_off,
        "root_size": root_size,
        "entry_count": len(root_entries),
        "file_size": os.path.getsize(path),
        "point_count": builder.total_points,
    }
    return builder, layout


def build_fixture(path: str, areas, report: Dict[str, Any]) -> F.CopcBuilder:
    keys = design_node_keys(areas)
    need = classify_nodes(keys, areas)
    classes = _class_lists(keys, need)

    cal = F.CopcBuilder(
        scales=(0.01, 0.01, 0.01), offsets=(0.0, 0.0, 0.0),
        center=(ROOT_SIDE / 2, ROOT_SIDE / 2, ROOT_SIDE / 2),
        halfsize=ROOT_SIDE / 2, spacing=VOXEL_SIDE,
    )
    bpp_river = calibrate_bpp(cal, (LEVEL, 7, 8, 0))
    bpp_far = calibrate_bpp(cal, (LEVEL, 1, 13, 0))
    report["calibrated_bytes_per_point"] = {"river": round(bpp_river, 2),
                                            "far": round(bpp_far, 2)}

    target_total = 22 * MiB
    shares = {"shared": 0.38, "disjoint": 0.38, "single": 0.24}
    bpp = {"shared": bpp_river, "single": bpp_river, "disjoint": bpp_far}
    counts: Dict[F.Key, int] = {}
    for cls, ks in classes.items():
        per_chunk = int(shares[cls] * target_total / max(1, len(ks)) / bpp[cls])
        per_chunk = max(2000, per_chunk)
        for k in ks:
            counts[k] = 4000 if k == (0, 0, 0, 0) else per_chunk

    attempts: List[Dict[str, Any]] = []
    builder = layout = totals = None
    for attempt in range(5):
        builder, layout = construct_fixture(path, areas, counts)
        totals = class_byte_totals(builder, areas)
        total = sum(totals.values())
        fs = totals["shared"] / total
        fd = totals["disjoint"] / total
        attempts.append({
            "attempt": attempt, "total_mib": round(total / MiB, 2),
            "shared_fraction": round(fs, 4), "disjoint_fraction": round(fd, 4),
            "counts": {f"{k[0]},{k[1]},{k[2]},{k[3]}": v for k, v in counts.items()
                       if k != (0, 0, 0, 0)} ,
        })
        if total >= 16 * MiB and fs >= 0.26 and fd >= 0.26:
            break
        # Feedback rescale per class toward its byte share target.
        for cls in ("shared", "single", "disjoint"):
            cur = max(1, totals[cls])
            want = shares[cls] * target_total
            factor = want / cur
            for k in classes[cls]:
                if k == (0, 0, 0, 0):
                    continue
                counts[k] = max(2000, int(counts[k] * factor * 1.05))

    report["build_attempts"] = attempts
    assert builder is not None and layout is not None and totals is not None
    report["layout"] = {
        **layout,
        "class_chunk_counts": {c: len(v) for c, v in classes.items()},
        "class_point_counts": {
            c: int(sum(counts[k] for k in ks)) for c, ks in classes.items()
        },
    }
    return builder


def class_byte_totals(builder: F.CopcBuilder, areas) -> Dict[str, int]:
    need = classify_nodes([m.key for m in builder.chunks], areas)
    totals = {"shared": 0, "single": 0, "disjoint": 0}
    per_chunk_class: Dict[F.Key, str] = {}
    for m in builder.chunks:
        nids = len(need[m.key])
        if m.key == (0, 0, 0, 0) or nids >= 2:
            cls = "shared"
        elif nids == 1:
            cls = "single"
        else:
            cls = "disjoint"
        per_chunk_class[m.key] = cls
        totals[cls] += m.size
    return totals


# ---------------------------------------------------------------------------
# Independent per-area reference (standalone decoder, no copc_batch code)
# ---------------------------------------------------------------------------

def independent_per_area(path: str, areas) -> Dict[int, Counter]:
    """Straightforward per-area reference: parse root page from COPC info and
    decode each needed chunk directly with lazrs one-shot codec."""
    import lazrs
    with open(path, "rb") as fh:
        header = laspy.header.LasHeader.read_from(fh)
        info = [v for v in header.vlrs if isinstance(v, laspy.copc.CopcInfoVlr)][0]
        lz = header.vlrs[header.vlrs.index("LasZipVlr")].record_data
        fh.seek(info.hierarchy_root_offset)
        root = F.parse_page_bytes(fh.read(info.hierarchy_root_size))
        root_min = info.center - info.halfsize
        root_max = info.center + info.halfsize
        out: Dict[int, Counter] = {}
        total_read_per_area = 0
        for aid, mn, mx in areas:
            cnt: Counter = Counter()
            mn_a = np.asarray(mn)
            mx_a = np.asarray(mx)
            for e in root:
                vmn, vmx = F.voxel_physical_bounds(e.key, root_min, root_max)
                if not (np.all(vmn <= mx_a) and np.all(vmx >= mn_a)):
                    continue
                if e.point_count <= 0:
                    continue
                fh.seek(e.offset)
                chunk = fh.read(e.byte_size)
                total_read_per_area += len(chunk)
                buf = bytearray(e.point_count * 36)
                try:
                    lazrs.decompress_points(chunk, lz, buf, False)
                    recs = np.frombuffer(buf, dtype=np.uint8).reshape(e.point_count, 36)
                except Exception:
                    # buffer-format chunks decode via one-shot; if that fails
                    # try the chunk-table path.
                    outn = np.zeros(e.point_count * 36, dtype=np.uint8)
                    from laspy.compression import DecompressionSelection
                    lazrs.decompress_points_with_chunk_table(
                        chunk, lz, outn, [(e.point_count, e.byte_size)],
                        DecompressionSelection.all().to_lazrs())
                    recs = outn.reshape(e.point_count, 36)
                words = recs.reshape(-1).view("<i4").reshape(e.point_count, 9)
                xs = words[:, 0].astype(np.float64) * header.scales[0] + header.offsets[0]
                ys = words[:, 1].astype(np.float64) * header.scales[1] + header.offsets[1]
                zs = words[:, 2].astype(np.float64) * header.scales[2] + header.offsets[2]
                mask = ((xs >= mn_a[0]) & (xs <= mx_a[0]) &
                        (ys >= mn_a[1]) & (ys <= mx_a[1]) &
                        (zs >= mn_a[2]) & (zs <= mx_a[2]))
                for row in recs[mask]:
                    cnt[bytes(row)] += 1
            out[aid] = cnt
        out["_naive_bytes"] = total_read_per_area  # type: ignore[assignment]
        return out


def ground_truth(builder: F.CopcBuilder, areas) -> Dict[int, Counter]:
    root_min = builder.root_min
    root_max = builder.root_max
    expected: Dict[int, Counter] = {aid: Counter() for aid, _, _ in areas}
    for m in builder.chunks:
        recs = m.raw.reshape(m.point_count, 36)
        words = recs.reshape(-1).view("<i4").reshape(m.point_count, 9)
        xs = words[:, 0].astype(np.float64) * builder.scales[0] + builder.offsets[0]
        ys = words[:, 1].astype(np.float64) * builder.scales[1] + builder.offsets[1]
        zs = words[:, 2].astype(np.float64) * builder.scales[2] + builder.offsets[2]
        for aid, mn, mx in areas:
            vmn, vmx = F.voxel_physical_bounds(m.key, root_min, root_max)
            mna = np.asarray(mn)
            mxa = np.asarray(mx)
            if not (np.all(vmn <= mxa) and np.all(vmx >= mna)):
                continue
            mask = ((xs >= mna[0]) & (xs <= mxa[0]) &
                    (ys >= mna[1]) & (ys <= mxa[1]) &
                    (zs >= mna[2]) & (zs <= mxa[2]))
            for row in recs[mask]:
                expected[aid][bytes(row)] += 1
    return expected


# ---------------------------------------------------------------------------
# Main acceptance
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/home/node/taskwork/acceptance")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    workdir = Path(args.workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    path = str(workdir / "valley24.copc.laz")
    report: Dict[str, Any] = {"checks": []}
    failures: List[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            failures.append(name)

    areas = design_areas()
    t0 = time.time()
    builder = build_fixture(path, areas, report)
    build_secs = time.time() - t0
    print(f"fixture built in {build_secs:.1f}s -> {path}")

    totals = class_byte_totals(builder, areas)
    total_chunk_bytes = sum(m.size for m in builder.chunks)
    meta_bytes = builder.offset_to_point_data + report["layout"]["root_size"]
    report["byte_classes"] = {k: v for k, v in totals.items()}
    report["totals"] = {
        "compressed_chunk_bytes": total_chunk_bytes,
        "pages_and_metadata_bytes": meta_bytes,
        "shared_fraction": totals["shared"] / total_chunk_bytes,
        "disjoint_fraction": totals["disjoint"] / total_chunk_bytes,
    }
    print("byte totals:", totals, "total MiB", round(total_chunk_bytes / MiB, 2))
    print("fractions shared=%.3f disjoint=%.3f; meta bytes=%d" % (
        totals["shared"] / total_chunk_bytes, totals["disjoint"] / total_chunk_bytes, meta_bytes))

    check("chunk bytes >= 16 MiB", total_chunk_bytes >= 16 * MiB,
          f"{total_chunk_bytes / MiB:.2f} MiB")
    check("pages+metadata <= 256 KiB", meta_bytes <= 256 * 1024, f"{meta_bytes} bytes")
    check("shared chunk bytes >= 1/4",
          totals["shared"] >= 0.25 * total_chunk_bytes,
          f"{totals['shared'] / total_chunk_bytes:.4f}")
    check("disjoint chunk bytes >= 1/4",
          totals["disjoint"] >= 0.25 * total_chunk_bytes,
          f"{totals['disjoint'] / total_chunk_bytes:.4f}")

    expected = ground_truth(builder, areas)

    # Batch through a metered file object (meter starts at open).
    cf = CountingFile(path)
    t0 = time.time()
    result = batch_review(cf, areas)
    batch_secs = time.time() - t0
    cf.close()
    report["batch_seconds"] = batch_secs
    report["metered_bytes"] = cf.bytes_read
    report["result_bytes_read"] = result.bytes_read
    check("meter wrapper count equals result meter", cf.bytes_read == result.bytes_read,
          f"{cf.bytes_read} vs {result.bytes_read}")
    check("all 24 areas complete on legal file",
          all(r.complete and not r.missing for r in result.results),
          f"incomplete={[r.area_id for r in result.results if not r.complete]}")

    mismatches = []
    for r in result.results:
        got = Counter(bytes(r.points.array[i]) for i in range(r.point_count))
        exp = expected[r.area_id]
        if got != exp:
            mismatches.append((r.area_id, sum(got.values()), sum(exp.values()),
                               sum((got - exp).values()), sum((exp - got).values())))
    check("batch points equal ground truth for all 24 areas", not mismatches,
          f"mismatches={mismatches[:5]}")

    # Overlap semantics: every record shared by overlapping boxes appears in
    # each covering area exactly once (Counter equality already proves this).
    overlap_records = 0
    for m in builder.chunks:
        need = classify_nodes([m.key], areas)[m.key]
        if len(need) >= 2:
            overlap_records += m.point_count
    report["shared_chunk_points"] = overlap_records

    # Independent per-area file reference.
    ref = independent_per_area(path, areas)
    naive_bytes = ref.pop("_naive_bytes")
    ref_mismatch = []
    for aid, _mn, _mx in areas:
        got = Counter(bytes(result[aid].points.array[i]) for i in range(result[aid].point_count))
        if got != ref[aid]:
            ref_mismatch.append(aid)
    check("batch matches independent per-area decoder", not ref_mismatch,
          f"areas={ref_mismatch}")
    report["naive_per_area_bytes"] = naive_bytes
    report["overlap_saving_ratio"] = naive_bytes / max(1, result.bytes_read)
    print(f"naive per-area reads={naive_bytes} batch reads={result.bytes_read} "
          f"saving x{naive_bytes / result.bytes_read:.2f}")

    # Budget denominator per the task formula, computed from the manifest.
    needed_keys = set()
    for k, ids in classify_nodes([m.key for m in builder.chunks], areas).items():
        if ids:
            needed_keys.add(k)
    needed_chunk_bytes = sum(m.size for m in builder.chunks if m.key in needed_keys)
    denom = builder.offset_to_point_data + report["layout"]["root_size"] + needed_chunk_bytes
    report["budget_denominator"] = denom
    report["budget_ratio_meter"] = cf.bytes_read / denom
    report["budget_ratio_result"] = result.bytes_read / denom
    check("read bytes <= 1.25x unique denominator (meter)",
          cf.bytes_read <= 1.25 * denom,
          f"read={cf.bytes_read} denom={denom} ratio={cf.bytes_read / denom:.4f}")
    check("result meter <= 1.25x unique denominator",
          result.bytes_read <= 1.25 * denom,
          f"ratio={result.bytes_read / denom:.4f}")

    # Path input as well (internal meter).
    res_path = batch_review(path, areas)
    check("path input same point counts",
          [r.point_count for r in res_path.results] ==
          [r.point_count for r in result.results])
    check("path meter within budget", res_path.bytes_read <= 1.25 * denom,
          f"ratio={res_path.bytes_read / denom:.4f}")

    # Order independence.
    shuffled = areas[:]
    random.Random(20261211).shuffle(shuffled)
    res_order = batch_review(path, shuffled)
    order_bad = []
    for aid, _mn, _mx in areas:
        a = result[aid]
        b = res_order[aid]
        ca = Counter(bytes(a.points.array[i]) for i in range(a.point_count))
        cb = Counter(bytes(b.points.array[i]) for i in range(b.point_count))
        ma = [(m.code, m.voxel, m.byte_offset, m.byte_size, m.reason) for m in a.missing]
        mb = [(m.code, m.voxel, m.byte_offset, m.byte_size, m.reason) for m in b.missing]
        if ca != cb or ma != mb or a.complete != b.complete:
            order_bad.append(aid)
    check("submission order independence", not order_bad, f"bad areas={order_bad}")

    # Process/state isolation: a rejected bad file must not poison later calls.
    bad_path = workdir / "bad_header.copc.laz"
    bad_path.write_bytes(b"NOT A LAS FILE" + b"\x00" * 200)
    rejected = False
    try:
        batch_review(str(bad_path), areas[:2])
    except CopcFileRejected:
        rejected = True
    except Exception as exc:  # noqa: BLE001
        report["bad_header_error"] = f"{type(exc).__name__}: {exc}"
    check("bad header raises CopcFileRejected", rejected)
    res_after = batch_review(path, areas[:3])
    check("legal file still reviewable after bad file in same process",
          all(r.complete for r in res_after.results) and
          sum(r.point_count for r in res_after.results) > 0)

    # Write report.
    report["ok"] = not failures
    report_path = workdir / "acceptance_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nreport -> {report_path}")
    print("RESULT:", "ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}")
    if not args.keep:
        # Keep the fixture and report; only note location.
        pass
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
