"""Regression tests for alternating first-fit repacks."""

import numpy as np
import pytest

from plate_packer.bands import Variants
from plate_packer.jostle import jostle, jostle_pass
from plate_packer.packer import Placement, bottom_left


def test_reorders_by_rotated_extent_then_recomputes_from_new_layout() -> None:
    plate = np.zeros((2, 5), np.uint8)
    wide = np.ones((1, 4), np.uint8)
    dot = np.ones((1, 1), np.uint8)
    pieces: Variants = [{0: wide.T, 90: wide}, {0: dot}, {0: dot}]
    seed = [Placement(0, 0, 0, 0, 90), Placement(1, 0, 1, 2, 0), Placement(2, 1, 0, 0, 0)]
    results = list(jostle(seed, plate, pieces, passes=10, choose=bottom_left))
    order, reverse_layout, reverse = results[0]
    assert reverse and order == [2, 0, 1]
    assert reverse_layout == [
        Placement(0, 0, 0, 0, 90),
        Placement(1, 0, 1, 4, 0),
        Placement(2, 0, 0, 4, 0),
    ]
    assert results[1][0] == [0, 2, 1]
    assert not results[1][2]
    assert len(results) < 10
    assert len({(tuple(o), r) for o, _, r in results}) == len(results)


def test_reverse_preserves_asymmetric_full_boundary_and_angle() -> None:
    plate = np.array([[0, 0, 1], [0, 0, 0]], np.uint8)
    full = np.array([[1, 0], [1, 1]], np.uint8)
    body = np.array([[0, 0], [1, 0]], np.uint8)
    result = jostle_pass(
        [0], plate, [{45: body}], reverse=True, boundary=[{45: full}], choose=bottom_left
    )
    assert result == [Placement(0, 0, 0, 1, 45)]


def test_reverse_preserves_band_alignment_and_first_fit() -> None:
    plate = np.zeros((1, 3), np.uint8)
    pieces: Variants = [{0: np.ones((1, width), np.uint8)} for width in (3, 3, 1)]
    bands: Variants = [{0: np.array([bits], np.uint8)} for bits in ([1, 1, 2], [1, 1, 2], [1])]
    result = jostle_pass([0, 1, 2], plate, pieces, reverse=True, bands=bands, choose=bottom_left)
    assert result == [Placement(0, 0, 0, 0, 0), Placement(1, 1, 0, 0, 0), Placement(2, 0, 0, 2, 0)]


def test_rejects_incomplete_order() -> None:
    with pytest.raises(ValueError, match="permutation"):
        jostle_pass(
            [],
            np.zeros((1, 1), np.uint8),
            [{0: np.ones((1, 1), np.uint8)}],
            reverse=True,
            choose=bottom_left,
        )
