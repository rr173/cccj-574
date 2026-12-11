"""Tests for :mod:`laspy.copc_batch` — the batch COPC review interface.

The first group checks the implementation against the repository's shipped
classic COPC fixtures and ``laspy.CopcReader`` (per-area reference).  The
second group builds small deterministic COPC files with the helper factory
under ``scripts/`` and exercises every corruption / reporting rule from the
task specification.
"""

from __future__ import annotations

import os
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lazrs")

import laspy  # noqa: E402
from laspy import (  # noqa: E402
    BatchCopcReviewer,
    CopcFileRejected,
    ReviewArea,
    batch_review,
)
from laspy.copc import Bounds  # noqa: E402
from laspy.copc_batch import is_descendant_or_self  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import copc_fixture_factory as cf  # noqa: E402  (test infrastructure)

SIMPLE_COPC = REPO_ROOT / "tests" / "data" / "simple.copc.laz"
PAGED_COPC = REPO_ROOT / "tests" / "data" / "simple_with_page.copc.laz"

# Small synthetic octree: root cube [0, 1024]^3, level 2 voxels of side 256.
ROOT_CENTER = (512.0, 512.0, 512.0)
ROOT_HALF = 512.0
SCALES = (0.01, 0.01, 0.01)
OFFSETS = (0.0, 0.0, 0.0)
L2 = 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def voxel_box(key, expand: float = 1e-6):
    mn, mx = cf.voxel_physical_bounds(key, np.zeros(3), np.full(3, 1024.0))
    return (tuple(float(v) - expand for v in mn),
            tuple(float(v) + expand for v in mx))


def records_for(key, n, seed):
    rng = np.random.default_rng(seed)
    mn, mx = cf.voxel_physical_bounds(key, np.zeros(3), np.full(3, 1024.0))
    return cf.make_format7_records(n, rng, spatial=(mn, mx))


def record_counter(record) -> Counter:
    return Counter(bytes(record.array[i]) for i in range(len(record)))


class MiniCopc:
    """Assemble a small COPC with explicit regions and root entries."""

    def __init__(self):
        self.b = cf.CopcBuilder(
            scales=SCALES, offsets=OFFSETS, center=ROOT_CENTER, halfsize=ROOT_HALF,
            spacing=256.0,
        )
        self.prefix = bytes(self.b.out)
        self.regions = []
        self.pos = len(self.prefix)
        self.chunk_records = {}

    def region(self, name, data):
        data = bytes(data)
        off = self.pos
        self.regions.append((name, off, data))
        self.pos += len(data)
        return off, len(data)

    def chunk(self, key, n=2000, seed=0, records=None):
        rec = records if records is not None else records_for(key, n, seed)
        self.chunk_records[key] = rec
        comp = self.b.compress_chunk(rec)
        off, size = self.region(f"chunk:{key}", comp)
        return (key, off, size, int(rec.shape[0]))

    def page(self, name, entries_bytes):
        return self.region(name, entries_bytes)

    def write(self, path, root_entries):
        root_bytes = self.b.pack_entries(root_entries)
        roff, rsize = self.region("root-page", root_bytes)
        out = bytearray(self.prefix)
        for _name, _off, data in self.regions:
            out += data
        assert len(out) == self.pos
        struct.pack_into("<QQ", out, self.b._root_field_pos, roff, rsize)
        struct.pack_into("<Q", out, 247, sum(r.shape[0] for r in self.chunk_records.values()))
        Path(path).write_bytes(out)
        return {"root_off": roff, "root_size": rsize, "size": len(out)}


def entry(key, off, size, pc):
    return (key, off, size, pc)


class CountingFile:
    def __init__(self, path):
        self.fh = open(path, "rb")
        self.bytes_read = 0

    def read(self, n=-1):
        data = self.fh.read(n)
        self.bytes_read += len(data)
        return data

    def seek(self, o, w=os.SEEK_SET):
        return self.fh.seek(o, w)

    def tell(self):
        return self.fh.tell()

    def seekable(self):
        return True

    def close(self):
        self.fh.close()


class ShortReadAt:
    """File wrapper that returns half bytes for reads starting at ``target_off``."""

    def __init__(self, path, target_off):
        self.fh = open(path, "rb")
        self.target_off = target_off

    def read(self, n=-1):
        if n and n > 0 and self.fh.tell() == self.target_off:
            n = max(1, n // 2)
        return self.fh.read(n)

    def seek(self, o, w=os.SEEK_SET):
        return self.fh.seek(o, w)

    def tell(self):
        return self.fh.tell()

    def seekable(self):
        return True

    def close(self):
        self.fh.close()


# ---------------------------------------------------------------------------
# Parity with laspy's per-area CopcReader on shipped fixtures
# ---------------------------------------------------------------------------

PARITY_BOXES = [
    (1, (635619.85, 848899.70, 406.59), (637000.00, 850500.00, 1200.0)),
    (2, (636000.00, 849000.00, 400.0), (639000.00, 853000.00, 3000.0)),
    (3, (638000.00, 851000.00, 1000.0), (640255.58, 853535.43, 5042.32)),
]


@pytest.mark.parametrize("copc_path", [SIMPLE_COPC, PAGED_COPC])
def test_batch_matches_laspy_per_area(copc_path):
    result = batch_review(str(copc_path), PARITY_BOXES)
    assert all(r.complete and not r.missing for r in result.results)
    with laspy.CopcReader.open(str(copc_path)) as reader:
        for aid, mn, mx in PARITY_BOXES:
            ref = reader.query(Bounds(np.asarray(mn, np.float64), np.asarray(mx, np.float64)))
            got = result[aid].points
            assert record_counter(got) == Counter(
                bytes(ref.array[i]) for i in range(len(ref))
            )


def test_paged_fixture_hits_child_page_branch():
    # Box 5 is exactly the L2(0,0,0) subtree that lives in the child page of
    # simple_with_page.copc.laz.
    areas = [(5, (635619.85, 848899.70, 406.59), (636200.00, 849500.00, 990.0))]
    result = batch_review(str(PAGED_COPC), areas)
    r = result[5]
    assert r.complete and r.point_count == 25
    with laspy.CopcReader.open(str(PAGED_COPC)) as reader:
        ref = reader.query(Bounds(
            np.array(areas[0][1]), np.array(areas[0][2])))
    assert record_counter(r.points) == Counter(
        bytes(ref.array[i]) for i in range(len(ref)))


def test_overlapping_areas_each_get_record_once():
    # Two overlapping boxes over the same region of the simple fixture.
    areas = [
        (11, (635900.0, 849200.0, 400.0), (636400.0, 849800.0, 900.0)),
        (12, (636100.0, 849400.0, 400.0), (636600.0, 850000.0, 900.0)),
    ]
    result = batch_review(str(SIMPLE_COPC), areas)
    c1 = record_counter(result[11].points)
    c2 = record_counter(result[12].points)
    assert result[11].point_count > 0 and result[12].point_count > 0
    # Every source record appears at most once inside each area result.
    assert all(v == 1 for v in c1.values())
    assert all(v == 1 for v in c2.values())
    # Records in the geometric overlap must be present in both results.
    with laspy.CopcReader.open(str(SIMPLE_COPC)) as reader:
        ref = reader.query(Bounds(np.array(areas[1][1]), np.array(areas[1][2])))
    overlap_records = Counter(bytes(ref.array[i]) for i in range(len(ref)))
    # The second box is contained-ish in the first's region here; its records
    # must all be delivered to area 12 and the shared subset to area 11.
    assert c2 == overlap_records
    assert sum((c1 & overlap_records).values()) > 0


def test_outside_domain_is_complete_empty():
    result = batch_review(str(SIMPLE_COPC), [
        (99, (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
    ])
    r = result[99]
    assert r.complete is True
    assert r.point_count == 0
    assert r.missing == ()


def test_metered_file_object_and_result_indexing():
    cf = CountingFile(str(SIMPLE_COPC))
    try:
        result = batch_review(cf, PARITY_BOXES[:1])
        assert result.bytes_read == cf.bytes_read
        assert result[1].point_count == 142
        assert result.get(999) is None
        summary = result.summary()
        assert summary["area_count"] == 1 and summary["read_ratio"] <= 1.25
    finally:
        cf.close()


def test_reviewer_class_and_context_manager():
    with BatchCopcReviewer(str(SIMPLE_COPC)) as reviewer:
        result = reviewer.review([ReviewArea(7, PARITY_BOXES[0][1], PARITY_BOXES[0][2])])
    assert result[7].point_count == 142
    assert isinstance(result.results[0].points, laspy.ScaleAwarePointRecord)
    assert np.allclose(result[7].points.scales, [0.01, 0.01, 0.01])


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_duplicate_area_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        batch_review(str(SIMPLE_COPC), [
            (1, (0, 0, 0), (1, 1, 1)),
            (1, (2, 2, 2), (3, 3, 3)),
        ])


def test_malformed_boxes_rejected():
    with pytest.raises(ValueError):
        ReviewArea(1, (1, 1, 1), (0, 2, 2))  # min > max
    with pytest.raises(ValueError):
        ReviewArea(1, (1, 1), (2, 2, 2))  # only 2 components


def test_empty_area_collection_rejected():
    with pytest.raises(ValueError):
        batch_review(str(SIMPLE_COPC), [])


def test_area_input_forms():
    areas = [
        ReviewArea("a", (635619.85, 848899.70, 406.59), (637000.0, 850500.0, 1200.0)),
        ("b", (635619.85, 848899.70, 406.59, 637000.0, 850500.0, 1200.0)),
        {"id": "c", "min": (635619.85, 848899.70, 406.59),
         "max": (637000.0, 850500.0, 1200.0)},
        ("d", Bounds(np.array((635619.85, 848899.70, 406.59)),
                     np.array((637000.0, 850500.0, 1200.0)))),
        {"e": ((635619.85, 848899.70, 406.59), (637000.0, 850500.0, 1200.0))},
    ]
    result = batch_review(str(SIMPLE_COPC), areas)
    assert {r.area_id for r in result.results} == {"a", "b", "c", "d", "e"}
    assert all(r.point_count == 142 for r in result.results)


def test_non_addressable_source_rejected(tmp_path):
    class NoSeek:
        def read(self, n=-1):
            return b""
    with pytest.raises(CopcFileRejected):
        batch_review(NoSeek(), [(1, (0, 0, 0), (1, 1, 1))])


def test_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        batch_review(str(REPO_ROOT / "no-such-copc.laz"), [(1, (0, 0, 0), (1, 1, 1))])


# ---------------------------------------------------------------------------
# Fatal header / root rejection
# ---------------------------------------------------------------------------

def test_garbage_header_rejected(tmp_path):
    p = tmp_path / "garbage.laz"
    p.write_bytes(b"not a las file" + b"\x00" * 512)
    with pytest.raises(CopcFileRejected):
        batch_review(str(p), [(1, voxel_box((L2, 0, 0, 0))[0], voxel_box((L2, 0, 0, 0))[1])])


def test_truncated_root_page_rejected(tmp_path):
    mc = MiniCopc()
    ka, kb = (L2, 0, 0, 0), (L2, 1, 0, 0)
    ca = mc.chunk(ka, 1000, 1)
    cb = mc.chunk(kb, 1000, 2)
    manifest = mc.write(tmp_path / "rootcut.laz", [
        entry(ka, ca[1], ca[2], ca[3]),
        entry(kb, cb[1], cb[2], cb[3]),
    ])
    raw = bytearray((tmp_path / "rootcut.laz").read_bytes())
    # Cut inside the root page (root page is the last region).
    del raw[manifest["root_off"] + 8:]
    (tmp_path / "rootcut.laz").write_bytes(bytes(raw))
    with pytest.raises(CopcFileRejected, match="root hierarchy"):
        batch_review(str(tmp_path / "rootcut.laz"),
                     [(1, *voxel_box(ka))])


def test_illegal_root_size_rejected(tmp_path):
    mc = MiniCopc()
    ka = (L2, 0, 0, 0)
    ca = mc.chunk(ka, 500, 3)
    mc.write(tmp_path / "badrootsize.laz",
             [entry(ka, ca[1], ca[2], ca[3])])
    p = tmp_path / "badrootsize.laz"
    raw = bytearray(p.read_bytes())
    # CopcInfo root_size field is at root_field_pos + 8 in the file.
    struct.pack_into("<Q", raw, mc.b._root_field_pos + 8, 33)  # not a multiple of 32
    p.write_bytes(bytes(raw))
    with pytest.raises(CopcFileRejected):
        batch_review(str(p), [(1, *voxel_box(ka))])


@pytest.mark.parametrize("patch_offset,patch_value,match", [
    (25, 2, "LAS version"),          # minor version 4 -> 2
    (104, 0x86, "point record"),     # compressed format 7 -> 6
])
def test_unsupported_version_or_format_rejected(tmp_path, patch_offset, patch_value, match):
    raw = bytearray(SIMPLE_COPC.read_bytes())
    raw[patch_offset] = patch_value
    p = tmp_path / "scope.laz"
    p.write_bytes(bytes(raw))
    with pytest.raises(CopcFileRejected, match=match):
        batch_review(str(p), [(1, *PARITY_BOXES[0][1:])])


# ---------------------------------------------------------------------------
# Chunk-level fault isolation
# ---------------------------------------------------------------------------

def _two_chunk_file(tmp_path, name="two.laz"):
    mc = MiniCopc()
    # Non-adjacent level-2 voxels (x cells 0 and 2) so exact voxel boxes do
    # not touch at a shared face and fault attribution stays isolated.
    ka = (L2, 0, 0, 0)
    kb = (L2, 2, 0, 0)
    ca = mc.chunk(ka, 3000, 11)
    cb = mc.chunk(kb, 3000, 22)
    path = tmp_path / name
    mc.write(path, [entry(ka, ca[1], ca[2], ca[3]),
                    entry(kb, cb[1], cb[2], cb[3])])
    return path, mc, ka, kb, ca, cb


def test_corrupt_chunk_isolated_and_reported(tmp_path):
    path, mc, ka, kb, ca, cb = _two_chunk_file(tmp_path)
    raw = bytearray(path.read_bytes())
    rng = np.random.default_rng(7)
    raw[ca[1]:ca[1] + ca[2]] = rng.bytes(ca[2])
    bad = tmp_path / "corrupt.laz"
    bad.write_bytes(bytes(raw))

    box_a = voxel_box(ka)
    box_b = voxel_box(kb)
    result = batch_review(str(bad), [
        (1, box_a[0], box_a[1]),
        (2, box_b[0], box_b[1]),
    ])
    ra, rb = result[1], result[2]

    assert ra.complete is False and ra.point_count == 0
    assert len(ra.missing) == 1
    m = ra.missing[0]
    assert m.code == "chunk_decompress_failed"
    assert m.voxel == ka
    assert m.byte_offset == ca[1] and m.byte_size == ca[2]
    assert "decompress" in m.reason.lower() or "could not" in m.reason.lower()

    assert rb.complete is True and not rb.missing
    assert record_counter(rb.points) == Counter(
        bytes(r) for r in mc.chunk_records[kb])
    # The bad chunk's good sibling is still fully delivered.
    assert rb.point_count == 3000


def test_chunk_out_of_bounds_reported(tmp_path):
    mc = MiniCopc()
    ka = (L2, 0, 0, 0)
    kb = (L2, 2, 0, 0)  # non-adjacent: no closed-face cross-attribution
    cb = mc.chunk(kb, 1500, 5)
    path = tmp_path / "oobchunk.laz"
    fake_off = mc.pos + 10_000
    mc.write(path, [
        entry(ka, fake_off, 4096, 3000),  # reference starts beyond EOF
        entry(kb, cb[1], cb[2], cb[3]),
    ])
    file_size = path.stat().st_size
    box_a = voxel_box(ka)
    box_b = voxel_box(kb)
    result = batch_review(str(path), [(1, box_a[0], box_a[1]), (2, box_b[0], box_b[1])])
    ra, rb = result[1], result[2]
    assert ra.complete is False and ra.point_count == 0
    assert ra.missing[0].code == "chunk_out_of_bounds"
    assert ra.missing[0].byte_offset == fake_off
    assert ra.missing[0].details["file_size"] == file_size
    assert rb.complete is True and rb.point_count == 1500


def test_chunk_truncated_short_read_reported(tmp_path):
    path, mc, ka, kb, ca, cb = _two_chunk_file(tmp_path, "truncchunk.laz")
    wrapper = ShortReadAt(str(path), ca[1])
    try:
        box_a = voxel_box(ka)
        result = batch_review(wrapper, [(1, box_a[0], box_a[1])])
    finally:
        wrapper.close()
    r = result[1]
    assert r.complete is False and r.point_count == 0
    codes = [m.code for m in r.missing]
    assert "chunk_truncated" in codes
    m = next(m for m in r.missing if m.code == "chunk_truncated")
    assert m.voxel == ka and m.byte_offset == ca[1]
    assert m.details["actual"] < m.byte_size


def test_empty_area_with_missing_distinguished(tmp_path):
    # Only a corrupted branch exists in the queried box: empty + incomplete.
    path, mc, ka, kb, ca, cb = _two_chunk_file(tmp_path, "empty-missing.laz")
    raw = bytearray(path.read_bytes())
    raw[ca[1]:ca[1] + ca[2]] = np.random.default_rng(1).bytes(ca[2])
    bad = tmp_path / "empty-missing-bad.laz"
    bad.write_bytes(bytes(raw))
    # Box covering ka only, plus a box far outside the octree.
    result = batch_review(str(bad), [
        (1, *voxel_box(ka)),
        (2, (5000.0, 5000.0, 5000.0), (6000.0, 6000.0, 6000.0)),
    ])
    assert result[1].point_count == 0 and result[1].complete is False
    assert result[1].missing and result[1].missing[0].voxel == ka
    assert result[2].point_count == 0 and result[2].complete is True
    assert result[2].missing == ()


# ---------------------------------------------------------------------------
# Hierarchy page faults
# ---------------------------------------------------------------------------

def _page_cycle_file(tmp_path, mode):
    """Root has a good sibling chunk KS plus a pointer into a cyclic page."""
    mc = MiniCopc()
    ks = (L2, 2, 0, 0)
    cs = mc.chunk(ks, 1200, 31)

    kc = (L2, 0, 0, 0)                 # branch represented by the root pointer
    kchild = (3, 0, 0, 0)               # descendant used inside page A
    kc_chunk = (L2, 0, 0, 0)
    cc = mc.chunk(kc_chunk, 1800, 41)  # real chunk listed inside the cyclic page

    if mode == "self":
        # Page P lists the real KC chunk and a self-referential pointer.
        poff = mc.pos
        page_entries = [
            entry(kc, cc[1], cc[2], cc[3]),
            entry(kc, poff, cf.ENTRY_SIZE * 2, -1),
        ]
        page_bytes = mc.b.pack_entries(page_entries)
        poff2, psize = mc.page("cycle-self", page_bytes)
        assert (poff2, psize) == (poff, len(page_bytes))
        root_ptrs = [entry(kc, poff2, psize, -1)]
    else:  # mutual A <-> B, laid out as [A page (64B)][B page (32B)]
        a_off = mc.pos
        a_size = cf.ENTRY_SIZE * 2          # A lists the KC chunk + B pointer
        b_off = a_off + a_size
        b_bytes = mc.b.pack_entries([entry(kchild, a_off, a_size, -1)])
        a_bytes = mc.b.pack_entries([
            entry(kc, cc[1], cc[2], cc[3]),
            entry(kchild, b_off, cf.ENTRY_SIZE, -1),
        ])
        a_off2, a_size2 = mc.page("cycle-a", a_bytes)
        assert (a_off2, a_size2) == (a_off, a_size)
        b_off2, b_size = mc.page("cycle-b", b_bytes)
        assert (b_off2, b_size) == (b_off, cf.ENTRY_SIZE)
        root_ptrs = [entry(kc, a_off2, a_size2, -1)]

    path = tmp_path / f"cycle-{mode}.laz"
    manifest = mc.write(path, [entry(ks, cs[1], cs[2], cs[3])] + root_ptrs)
    return path, mc, ks, kc, cs, cc, manifest


@pytest.mark.parametrize("mode", ["self", "mutual"])
def test_cyclic_page_rejects_branch_but_keeps_parent_and_other_branches(tmp_path, mode):
    path, mc, ks, kc, cs, cc, manifest = _page_cycle_file(tmp_path, mode)
    areas = [
        (1, *voxel_box(kc)),
        (2, *voxel_box(ks)),
    ]
    result = batch_review(str(path), areas)
    rc, rs = result[1], result[2]

    assert rc.complete is False
    cycle_reports = [m for m in rc.missing if m.code == "hierarchy_page_cycle"]
    assert cycle_reports, [(m.code, m.reason) for m in rc.missing]
    assert any(m.voxel == kc for m in cycle_reports)
    assert all(is_descendant_or_self(m.voxel, kc) for m in cycle_reports)
    # Every entry of the cyclic page is untrusted: its real KC chunk must not
    # be delivered even though the compressed bytes are individually valid.
    assert rc.point_count == 0
    # Root-layer sibling branch is still delivered in full.
    assert rs.complete is True and not rs.missing
    assert record_counter(rs.points) == Counter(bytes(r) for r in mc.chunk_records[ks])
    assert rs.point_count == 1200

    # The KC chunk is genuinely decodable on its own (proves exclusion is due
    # to the cycle verdict, not bad compression).
    import lazrs
    with open(path, "rb") as fh:
        header = laspy.header.LasHeader.read_from(fh)
        vlr_data = header.vlrs[header.vlrs.index("LasZipVlr")].record_data
    raw = path.read_bytes()
    buf = bytearray(cc[3] * 36)
    lazrs.decompress_points(raw[cc[1]:cc[1] + cc[2]], vlr_data, buf, False)
    assert len(buf) == cc[3] * 36


def test_branch_impersonating_page_rejected_wholesale(tmp_path):
    mc = MiniCopc()
    kc = (L2, 0, 0, 0)
    kforeign = (L2, 3, 3, 0)
    ks = (L2, 2, 0, 0)
    cc = mc.chunk(kc, 900, 61)
    cf_chunk = mc.chunk(kforeign, 900, 62)
    cs = mc.chunk(ks, 1100, 63)

    page_entries = [
        entry(kc, cc[1], cc[2], cc[3]),
        entry(kforeign, cf_chunk[1], cf_chunk[2], cf_chunk[3]),
    ]
    poff, psize = mc.page("impersonator", mc.b.pack_entries(page_entries))
    path = tmp_path / "impersonate.laz"
    mc.write(path, [
        entry(ks, cs[1], cs[2], cs[3]),
        entry(kc, poff, psize, -1),
    ])

    result = batch_review(str(path), [(1, *voxel_box(kc)), (2, *voxel_box(ks))])
    rc, rs = result[1], result[2]
    assert rc.complete is False and rc.point_count == 0
    assert any(m.code == "hierarchy_page_branch_mismatch" for m in rc.missing)
    m = next(m for m in rc.missing if m.code == "hierarchy_page_branch_mismatch")
    assert m.voxel == kc and m.byte_offset == poff
    assert kforeign in [tuple(k) for k in m.details.get("foreign_keys", [])]
    assert rs.complete is True and rs.point_count == 1100


def test_page_out_of_bounds_reported(tmp_path):
    mc = MiniCopc()
    kc = (L2, 0, 0, 0)
    ks = (L2, 2, 0, 0)
    cs = mc.chunk(ks, 800, 71)
    path = tmp_path / "page-oob.laz"
    fake_off = mc.pos + 50_000
    mc.write(path, [
        entry(ks, cs[1], cs[2], cs[3]),
        entry(kc, fake_off, 128, -1),
    ])
    result = batch_review(str(path), [(1, *voxel_box(kc)), (2, *voxel_box(ks))])
    rc, rs = result[1], result[2]
    assert rc.complete is False
    m = next(m for m in rc.missing if m.code == "hierarchy_page_out_of_bounds")
    assert m.byte_offset == fake_off
    assert rs.complete is True and rs.point_count == 800


def test_page_truncated_short_read_reported(tmp_path):
    mc = MiniCopc()
    kc = (L2, 0, 0, 0)
    ks = (L2, 2, 0, 0)
    cs = mc.chunk(ks, 800, 81)
    # A valid 2-entry page (64 bytes) that the pointer claims is 128 bytes.
    page_entries = [
        entry(kc, 0, 0, 0),  # placeholder harmless (page never trusted on short read)
        entry(kc, 0, 0, 0),
    ]
    poff, psize = mc.page("short-page", mc.b.pack_entries(page_entries))
    path = tmp_path / "page-trunc.laz"
    mc.write(path, [
        entry(ks, cs[1], cs[2], cs[3]),
        entry(kc, poff, 128, -1),  # declares more than the 64 present
    ])
    wrapper = ShortReadAt(str(path), poff)
    try:
        result = batch_review(wrapper, [(1, *voxel_box(kc))])
    finally:
        wrapper.close()
    r = result[1]
    assert r.complete is False
    assert any(m.code == "hierarchy_page_truncated" for m in r.missing)


# ---------------------------------------------------------------------------
# Order independence on a damaged batch + process isolation
# ---------------------------------------------------------------------------

def test_order_independence_with_mixed_faults(tmp_path):
    path, mc, ka, kb, ca, cb = _two_chunk_file(tmp_path, "mixed.laz")
    raw = bytearray(path.read_bytes())
    raw[ca[1]:ca[1] + ca[2]] = np.random.default_rng(11).bytes(ca[2])
    bad = tmp_path / "mixed-bad.laz"
    bad.write_bytes(bytes(raw))

    areas = [
        (1, *voxel_box(ka)),
        (2, *voxel_box(kb)),
        (3, (5000.0, 5000.0, 5000.0), (6000.0, 6000.0, 6000.0)),
    ]
    r1 = batch_review(str(bad), areas)
    shuffled = list(reversed(areas))
    r2 = batch_review(str(bad), shuffled)
    for aid, *_ in areas:
        a, b = r1[aid], r2[aid]
        assert record_counter(a.points) == record_counter(b.points)
        assert a.complete == b.complete
        assert [(m.code, m.voxel, m.byte_offset, m.byte_size) for m in a.missing] == \
               [(m.code, m.voxel, m.byte_offset, m.byte_size) for m in b.missing]


def test_bad_file_then_good_file_same_process(tmp_path):
    bad = tmp_path / "bad.laz"
    bad.write_bytes(b"xxxx" + b"\0" * 128)
    with pytest.raises(CopcFileRejected):
        batch_review(str(bad), [(1, (0, 0, 0), (1, 1, 1))])
    good = batch_review(str(SIMPLE_COPC), PARITY_BOXES[:1])
    assert good[1].complete and good[1].point_count == 142


def test_result_summary_jsonable(tmp_path):
    path, *_ = _two_chunk_file(tmp_path, "summary.laz")
    result = batch_review(str(path), [(1, *voxel_box((L2, 0, 0, 0)))])
    import json
    payload = result.summary()
    json.dumps(payload)  # must not raise
    assert payload["areas"][0]["complete"] is True
