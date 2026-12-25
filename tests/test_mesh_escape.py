"""Exercise contact and clearance thresholds and identify displacement blockers."""

import numpy as np
import pytest
import trimesh

from plate_packer.mesh_escape import _disk, _inspect
from plate_packer.mesh_refine import Offset, _distances
from plate_packer.packer import Placement


def test_escape_respects_margin_and_prefers_fewer_ejections() -> None:
    ps = [Placement(i, 0, 0, c, 0.0) for i, c in enumerate([2, 3, 0, 5])]
    border = np.zeros((1, 7), np.uint8)
    border[0, 0] = 1
    masks = [np.ones((1, 1), np.uint8) for _ in ps]

    def gaps(i: int, j: int, offsets: list[Offset]) -> list[float]:
        if (i, j) == (0, 1):
            return [min(0.2, max(0.0, (-x - 1) * 0.2)) for y, x in offsets]
        if i == 1 and j == 3:
            return [0.0 if x == 2 else 0.2 for y, x in offsets]
        return [0.2] * len(offsets)

    result = _inspect(ps, 0, 1, masks, border, _disk(3), 0.1, 0.2, gaps)
    assert result["movers"][0]["candidates"] == []
    assert result["movers"][1]["candidates"][0]["blockers"] == []
    assert result["movers"][1]["candidates"][0]["dx_px"] == 3
    assert result["movers"][1]["candidates"][1]["blockers"] == [3]


def test_contact_can_end_without_room_for_clearance() -> None:
    ps = [Placement(i, 0, 0, i, 0.0) for i in range(2)]

    def gaps(i: int, j: int, offsets: list[Offset]) -> list[float]:
        return [0.1 if x == y == 1 else 0.0 for y, x in offsets]

    result = _inspect(
        ps,
        0,
        1,
        [np.ones((1, 1), np.uint8)] * 2,
        np.zeros((3, 3), np.uint8),
        _disk(2),
        0.1,
        0.5,
        gaps,
    )
    assert result["separate_mm"] == pytest.approx(2**0.5 / 10)
    assert result["clear_mm"] is None


def test_native_box_escape_reports_both_thresholds() -> None:
    pytest.importorskip("fcl")
    a = trimesh.creation.box(extents=(1, 1, 1))
    b = a.copy().apply_translation((0.75, 0, 0))

    def gaps(i: int, j: int, offsets: list[Offset]) -> list[float]:
        return _distances(a.triangles, b.triangles, offsets, 0.1, 0.5)

    ps = [Placement(i, 0, 10, 10 + i, 0.0) for i in range(2)]
    row = _inspect(
        ps,
        0,
        1,
        [np.ones((1, 1), np.uint8)] * 2,
        np.zeros((25, 25), np.uint8),
        _disk(8),
        0.1,
        0.5,
        gaps,
    )
    assert row["separate_mm"] == pytest.approx(0.3)
    assert row["clear_mm"] == pytest.approx(0.8)
    assert [m["candidates"][0]["dx_px"] for m in row["movers"]] == [-8, 8]
