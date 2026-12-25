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


def test_replay_enforces_selected_bits_and_raft_fusion() -> None:
    from plate_packer.diagnostics import validate_layout

    g = geometry()
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    validate_layout(g, ps, 3)
    g.bodies[0] = g.full[0]
    validate_layout(g, ps, 2)
    with pytest.raises(ValueError, match="collision"):
        validate_layout(g, ps, 3)


def test_probe_scales_two_coarse_placements_and_blocks_partial_cells() -> None:
    from pathlib import Path
    from runpy import run_path

    from plate_packer.config import PackConfig
    from plate_packer.diagnostics import validate_layout

    probe = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"))
    cfg = PackConfig(plate_mm=(9.0, 5.0), working_res_mm=1.0, coarse_res_mm=2.0)
    border, coarse, factor = probe["_borders"](cfg)
    assert factor == 2
    assert coarse.shape == (3, 5)
    assert coarse[-1].all() and coarse[:, -1].all()
    square = np.ones((4, 4), np.uint8)
    b, bc, f, fc, z, zc = probe["_prerotate_paired"](
        [square] * 2, [square] * 2, [[0.0]] * 2, factor, [square] * 2
    )
    ps = solve_band(Geometry(bc, fc, zc, coarse), 1, [[0, 1]])
    fine = probe["_scale_placements"](ps, factor)
    assert [(p.plate, p.row, p.col) for p in fine] == [(0, 0, 0), (0, 0, 4)]
    validate_layout(Geometry(b, f, z, border), fine, 1)
