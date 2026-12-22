"""Regression checks for diagnosing rejected fixed-plate states."""

import numpy as np
import pytest

from plate_packer.diagnostics import Geometry
from plate_packer.feedback import conflicts
from plate_packer.fixed_search import replay_minimum
from plate_packer.packer import Placement


def test_replay_checks_entire_prefix_and_returns_first_minimum() -> None:
    masks = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(2)]
    g = Geometry(masks, masks, masks, np.zeros((1, 1), np.uint8))
    snapshot = replay_minimum(g, [0, 1], 1, 1, 0, [1, 1, 1])
    assert sum(conflicts(g, snapshot, 1).values()) == 1
    with pytest.raises(ValueError, match="sweep 0"):
        replay_minimum(g, [0, 1], 1, 1, 0, [2, 1])


def test_pair_counts_distinguish_coarse_only_and_repeated_band_hits() -> None:
    from plate_packer.overlap_audit import compare_grids

    finefields = [{0.0: np.array([v], np.uint8)} for v in ([1, 0, 3, 0], [0, 1, 3, 0])]
    fines = [{0.0: (a[0.0] != 0).astype(np.uint8)} for a in finefields]
    full = [{0.0: np.ones((1, 2), np.uint8)} for _ in range(2)]
    coarse = Geometry(
        full, full, [{0.0: np.array([[1, 3]], np.uint8)}] * 2, np.zeros((1, 2), np.uint8)
    )
    fine = Geometry(fines, fines, finefields, np.zeros((2, 4), np.uint8))
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    rows = compare_grids(coarse, fine, ps, 2, 2)
    assert [(r["band"], r["coarse"], r["fine"], r["surviving_cells"]) for r in rows] == [
        (1, 2, 1, 1),
        (2, 1, 1, 1),
    ]


def test_local_clearance_checks_border_and_ignores_unrelated_collisions() -> None:
    from plate_packer.overlap_audit import local_clearance

    m = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(4)]
    g = Geometry(m, m, m, np.array([[1, 0, 0, 0]], np.uint8))
    ps = [Placement(i, 0, 0, 1 if i < 2 else 3, 0.0) for i in range(4)]
    assert local_clearance(g, ps, 1, 1) == dict.fromkeys(range(4), 1.0)
    g.border[0, 2] = 1
    assert local_clearance(g, ps, 1, 1) == dict.fromkeys(range(4))
