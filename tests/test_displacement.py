"""Exercise joint fine-grid translations and exact acceptance."""

import numpy as np

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.displacement import displace
from plate_packer.packer import Placement


def _job(width: int, columns: list[int]) -> tuple[Geometry, list[Placement]]:
    masks = [{0.0: np.ones((1, 2), np.uint8)} for _ in columns]
    fields = [{0.0: np.full((1, 2), 3, np.uint8)} for _ in columns]
    g = Geometry(masks, masks, fields, np.zeros((1, width), np.uint8))
    return g, [Placement(i, 0, 0, col, 0.0) for i, col in enumerate(columns)]


def test_neither_piece_can_clear_alone() -> None:
    g, ps = _job(4, [1, 1])
    result, trace = displace(g, ps, 2, rounds=1, radius=1)
    assert sorted(p.col for p in result) == [0, 2]
    assert trace[0]["overlap"] == 4 and trace[0]["pairs"] == 1
    assert trace[-1]["moved"] == 2 and trace[-1]["valid"]
    validate_layout(g, result, 3)


def test_move_clear_neighbor_to_release_chain() -> None:
    g, ps = _job(6, [0, 1, 3])
    result, trace = displace(g, ps, 2, rounds=1, radius=1)
    assert [p.col for p in result] == [0, 2, 4]
    assert trace[-1]["overlap"] == 0


def test_blocked_border_cannot_be_used_to_resolve_conflict() -> None:
    g, ps = _job(4, [0, 1])
    g.border[0, 3] = 1
    result, trace = displace(g, ps, 2, rounds=2, radius=1)
    assert result == ps and not trace[-1]["valid"]
    assert trace[-1]["overlap"] == 2


def test_raft_overlap_is_already_valid() -> None:
    g, ps = _job(3, [0, 1])
    g.bodies = [{0.0: np.array([[1, 0]], np.uint8)} for _ in ps]
    result, trace = displace(g, ps, 2)
    assert result == ps and len(trace) == 1 and trace[0]["valid"]


def test_two_dimensional_corner_requires_both_axes() -> None:
    # A rotated L and a rectangle tile the plate only at opposite diagonal anchors.
    corner = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]], np.uint8)
    masks = [{0.0: np.rot90(corner, -1), 90.0: corner}, {0.0: np.ones((3, 4), np.uint8)}]
    g = Geometry(masks, masks, masks, np.zeros((4, 6), np.uint8))
    ps = [Placement(0, 0, 0, 0, 90.0), Placement(1, 0, 0, 0, 0.0)]
    result, trace = displace(g, ps, 1, rounds=2, radius=2)
    assert trace[0]["overlap"] == 8
    assert trace[-1]["valid"]
    assert result == [ps[0], Placement(1, 0, 1, 2, 0.0)]
    validate_layout(g, result, 1)
