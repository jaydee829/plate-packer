"""Partial beam expansion should keep valid prefixes and discard interrupted ones."""

import numpy as np
import pytest

from plate_packer.packer import bottom_left, pack
from plate_packer.partial import partial_beam


def test_branching_avoids_a_greedy_spill() -> None:
    # Inserting 4, 4 together leaves a gap too small for either 6.
    masks = [np.ones((3, w), np.uint8) for w in [4, 4, 6, 6]]
    variants = [{0.0: m} for m in masks]
    shape = (3, 10)
    order = [0, 1, 2, 3]
    assert max(p.plate for p in pack(masks, shape, order=order, choose=bottom_left)) == 2
    candidates = partial_beam(
        order, np.zeros(shape, np.uint8), variants, width=2, choose=bottom_left
    )
    assert any(max(p.plate for p in placed) == 1 for _, placed in candidates)
    for sequence, placed in candidates:
        assert sorted(sequence) == order
        assert placed == pack(masks, shape, order=sequence, choose=bottom_left)


def test_deadline_never_returns_partial_layout() -> None:
    calls = iter([False, False, True])
    result = partial_beam(
        [0, 1, 2],
        np.zeros((5, 5), np.uint8),
        [{0.0: np.ones((2, 2), np.uint8)}] * 3,
        width=2,
        choose=bottom_left,
        expired=lambda: next(calls, True),
    )
    assert result == []


@pytest.mark.parametrize("same_band", [True, False])
def test_banded_prefix_replays_with_border(same_band: bool) -> None:
    border = np.zeros((6, 8), np.uint8)
    border[:, :2] = 1
    full = np.ones((6, 6), np.uint8)
    variants = [{0.0: full}] * 2
    bands = [{0.0: full}, {0.0: full * (1 if same_band else 2)}]
    result = partial_beam([0, 1], border, variants, width=2, choose=bottom_left, bands=bands)
    assert result
    for order, placed in result:
        assert all(p.col == 2 for p in placed)
        assert max(p.plate for p in placed) == int(same_band)
        assert placed == pack(
            [full, full],
            border.shape,
            plate_mask=border,
            prerotated=variants,
            bands=bands,
            choose=bottom_left,
            order=order,
        )


def test_incomplete_order_cannot_drop_a_piece() -> None:
    masks = [{0.0: np.ones((2, 2), np.uint8)}] * 2
    with pytest.raises(ValueError, match="permutation"):
        partial_beam([0, 0], np.zeros((4, 4), np.uint8), masks, width=2, choose=bottom_left)
