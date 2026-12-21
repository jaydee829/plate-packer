"""Regression tests for fixed-count overlap search."""

import numpy as np
import pytest

from plate_packer.bands import Variants
from plate_packer.overlap import minimize_overlap
from plate_packer.packer import Placement


def test_repair_moves_resident_to_close_fragmented_gap() -> None:
    # Neither two-cell gap fits the spill until the resident moves.
    original = [Placement(0, 0, 0, 2, 0), Placement(1, 1, 0, 0, 0)]
    bodies: Variants = [{0: np.ones((1, width), np.uint8)} for width in (2, 4)]
    border = np.zeros((1, 6), np.uint8)
    repaired, dropped = minimize_overlap(original, bodies, None, border, trials=4, seed=8)
    assert dropped == 1
    assert [p.plate for p in repaired] == [0, 0]
    assert [p.col for p in repaired] in ([0, 2], [4, 0])
    assert minimize_overlap(original, bodies, None, border, trials=4, seed=8) == (repaired, 1)
    assert minimize_overlap(original, bodies, None, border, trials=0) == (original, 0)


def test_failed_repair_keeps_all_original_positions_and_scores() -> None:
    original = [Placement(i, i, 0, 0, 0, 3.0) for i in range(2)]
    bodies: Variants = [{0: np.ones((1, 3), np.uint8)}] * 2
    border = np.array([[0, 0, 0, 0, 0, 1]], np.uint8)
    assert minimize_overlap(original, bodies, None, border, trials=5) == (original, 0)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("banded", [False, True])
def test_only_fused_pair_may_share_raft(strict: bool, banded: bool) -> None:
    original = [Placement(i, i, 0, 0, 0) for i in range(2)]
    full = np.ones((1, 3), np.uint8)
    bodies: Variants = [
        {0: np.array([[255, 0, 0]], np.uint8)},
        {0: full if strict else np.array([[0, 0, 1]], np.uint8)},
    ]
    boundary: Variants = [{0: full}] * 2
    bands: Variants | None = [{0: full.astype(np.uint16) << 12}] * 2 if banded else None
    _, dropped = minimize_overlap(
        original, bodies, boundary, np.zeros_like(full), trials=3, bands=bands
    )
    assert dropped == int(not strict)


def test_rotates_into_disjoint_z_band_while_respecting_border() -> None:
    original = [Placement(i, i, 0, 0, 0) for i in range(2)]
    full = np.ones((1, 2), np.uint8)
    bodies: Variants = [{0: full}, {0: full, 180: full}]
    field = np.array([[1, 2]], np.uint8)
    bands: Variants | None = [{0: field}, {0: field, 180: field[:, ::-1]}]
    border = np.array([[0, 0, 1, 0]], np.uint8)
    result, dropped = minimize_overlap(original, bodies, bodies, border, trials=2, bands=bands)
    assert dropped == 1
    assert result[1] == Placement(1, 0, 0, 0, 180)
