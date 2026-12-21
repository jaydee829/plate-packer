"""Geometry checks for independent band relaxations."""

import numpy as np
import pytest

from plate_packer.diagnostics import Geometry, area_bound, cross_conflicts, legal_counts, solve_band
from plate_packer.packer import Placement


def geometry() -> Geometry:
    full = np.ones((1, 4), np.uint8)
    body = np.array([[1, 0, 0, 0]], np.uint8)
    a = np.array([[1, 1, 1, 3]], np.uint8)
    b = np.array([[3, 1, 1, 1]], np.uint8)
    return Geometry(
        [{0.0: body}, {0.0: body[:, ::-1]}],
        [{0.0: full}] * 2,
        [{0.0: a}, {0.0: b}],
        np.zeros_like(full),
    )


def test_area_excludes_fusible_rafts_and_minimizes_over_rotations() -> None:
    g = geometry()
    assert area_bound(g, 1) == (2, 1)
    assert area_bound(g, 2) == (0, 0)
    g.bodies[0] = g.full[0].copy()
    assert area_bound(g, 1) == (5, 2)
    g.full[0][90.0] = g.full[0][0.0]
    g.bodies[0][90.0] = g.full[0][0.0]
    g.fields[0][90.0] = np.array([[1, 1, 1, 2]], np.uint8)
    assert area_bound(g, 1) == (4, 1)


def test_transfer_detects_only_target_collisions_and_respects_fusion() -> None:
    g = geometry()
    p = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    assert cross_conflicts(g, p, 1) == []
    g.bodies[0] = g.full[0]
    assert cross_conflicts(g, p, 1) == [(0, 1)]
    assert cross_conflicts(g, p, 2) == []
    assert legal_counts(g, p[:1], 1, 1, 2) == ([0, 1], 0)


def test_independent_search_retains_full_canvas_and_hard_border() -> None:
    g = geometry()
    g.bodies[0] = g.full[0]
    g.border = np.array([[1, 0, 0, 0, 0]], np.uint8)
    placed = solve_band(g, 2, [[0, 1]])
    assert [(p.plate, p.col) for p in placed] == [(0, 1), (0, 1)]
    assert cross_conflicts(g, placed, 1) == [(0, 1)]
    assert len({p.plate for p in solve_band(g, 1, [[0, 1]])}) == 2


def test_disjoint_anchor_sets_do_not_imply_joint_fit() -> None:
    b = np.ones((1, 2), np.uint8)
    f = np.ones((1, 1), np.uint8)
    masks = [{0.0: b}, {0.0: f}]
    fields = [{0.0: np.array([[1, 2]], np.uint8)}, {0.0: f * 3}]
    g = Geometry(masks, masks, fields, np.zeros_like(b))
    assert legal_counts(g, [Placement(0, 0, 0, 0, 0.0)], 1, 1, 2) == ([1, 1], 0)
    g.border[:] = 1
    with pytest.raises(ValueError):
        area_bound(g, 1)


def test_replay_rejects_overhang_and_duplicate_piece() -> None:
    from plate_packer.diagnostics import validate_layout

    g = geometry()
    p = Placement(0, 0, 0, 0, 0.0)
    with pytest.raises(ValueError):
        validate_layout(g, [p, p], 3)
    with pytest.raises(ValueError):
        validate_layout(g, [p, Placement(1, 0, 0, 1, 0.0)], 3)
