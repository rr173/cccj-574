"""Batch review of several numbered 3-D boxes over one COPC file.

The batch interface reads every shared hierarchy page and point chunk only
once, then delivers per-area verifiable points together with completeness
and missing-source reports.

Usage:

    python examples/copc_batch_review.py path/to/valley.copc.laz areas.json

``areas.json`` is a list of ``{"id": 1, "min": [x, y, z], "max": [x, y, z]}``.
If the areas file is omitted, the example queries the COPC fixture shipped
with the test suite against three demonstration boxes.
"""

import json
import sys
from pathlib import Path

# Allow running straight from a checkout without installing laspy.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from laspy import batch_review


def main() -> None:
    if len(sys.argv) < 2:
        copc_path = Path(__file__).resolve().parent.parent / "tests" / "data" / "simple.copc.laz"
        areas = [
            {"id": 1, "min": [635619.85, 848899.70, 406.59],
             "max": [637000.00, 850500.00, 1200.0]},
            {"id": 2, "min": [636000.00, 849000.00, 400.0],
             "max": [639000.00, 853000.00, 3000.0]},
        ]
    else:
        copc_path = Path(sys.argv[1])
        if len(sys.argv) >= 3:
            areas = json.loads(Path(sys.argv[2]).read_text())
        else:
            raise SystemExit("Please provide an areas.json file with --areas")

    result = batch_review(str(copc_path), areas)

    print(f"source={copc_path}")
    print(f"bytes_read={result.bytes_read} "
          f"unique_denominator={result.denominator_bytes} "
          f"ratio={result.bytes_read / result.denominator_bytes:.4f}")

    for review in result.results:
        print(
            f"area {review.area_id}: points={review.point_count} "
            f"complete={review.complete} missing={len(review.missing)}"
        )
        for gap in review.missing:
            print(
                f"  - [{gap.code}] voxel={gap.voxel} "
                f"offset={gap.byte_offset} size={gap.byte_size}: {gap.reason}"
            )
        if review.point_count:
            x = review.points.x  # lowercase: scale/offset-aware physical coordinate
            print(f"    X range: {float(np.min(x)):.3f} .. {float(np.max(x)):.3f}")


if __name__ == "__main__":
    main()
