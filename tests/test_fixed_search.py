"""Checks for global search on a fixed plate budget."""

from collections import Counter

import numpy as np

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.fixed_search import _sweep, first_orders, search
from plate_packer.packer import Placement


def test_starter_changes_only_one_relative_position() -> None:
    assert first_orders([2, 0, 1]) == [[2, 0, 1], [0, 2, 1], [1, 2, 0]]


def _geometry(n: int, width: int) -> Geometry:
    masks = [{0.0: np.ones((1, 2), np.uint8)} for _ in range(n)]
    return Geometry(masks, masks, masks, np.zeros((1, width), np.uint8))


def test_impossible_budget_never_reports_a_spill_as_feasible() -> None:
    g = _geometry(3, 2)
    ps, history = search(g, [0, 1, 2], 2, 1, 3, 0)
    assert ps is None
    assert len(history) == 4 and min(history) == 2


def test_all_conflicting_plates_can_move_together() -> None:
    g = _geometry(4, 4)
    ps = [Placement(i, i // 2, 0, 1, 0.0) for i in range(4)]
    result = _sweep(g, ps, 1, Counter())
    assert all(p.col != 1 for p in result)
    validate_layout(g, result, 1)


def test_two_bands_allow_shared_canvas_without_opening_another_plate() -> None:
    g = _geometry(2, 2)
    g.fields = [{0.0: np.array([v], np.uint8)} for v in ([1, 2], [2, 1])]
    ps, history = search(g, [1, 0], 1, 2, 3, 0)
    assert ps is not None and history == [0]
    validate_layout(g, ps, 3)
