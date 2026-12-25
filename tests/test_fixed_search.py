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
    assert len(history) == 4 and min(history) > 0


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


def test_pairs_keep_the_control_and_preserve_the_tail() -> None:
    from plate_packer.fixed_search import paired_orders

    base = [5, 3, 0, 4, 2, 1]
    orders = paired_orders(base)
    assert orders[::2] == first_orders(base)
    assert len({tuple(o[:2]) for o in orders}) == 12
    for i, order in enumerate(orders):
        assert order[0] == base[i // 2]
        assert order[2:] == [p for p in base if p not in order[:2]]


def test_halving_resumes_survivors_with_exact_search_history() -> None:
    from plate_packer.fixed_search import halving, paired_orders

    g = _geometry(3, 4)
    orders = paired_orders([0, 1, 2])
    stages = list(halving(g, orders, 1, 1, 2, 0))
    assert [(budget, len(rows)) for budget, rows in stages] == [(2, 6), (4, 3), (8, 2), (16, 1)]
    for budget, rows in stages:
        for r in rows:
            order, layout, history = r.order, r.layout, r.history
            assert layout is None
            assert history == search(g, order, 1, 1, budget, 0)[1]


def test_halving_stops_at_a_verified_fit() -> None:
    from plate_packer.fixed_search import halving, paired_orders

    g = _geometry(3, 6)
    stages = list(halving(g, paired_orders([0, 1, 2]), 1, 1, 2, 0))
    assert len(stages) == 1
    for r in stages[0][1]:
        layout, history = r.layout, r.history
        assert history == [0] and layout
        validate_layout(g, layout, 1)


def test_fine_rejection_only_disqualifies_one_order() -> None:
    from plate_packer.fixed_search import halving, paired_orders

    g = _geometry(3, 6)

    def verify(ps: list[Placement]) -> None:
        if ps[0].col == 0:
            raise ValueError("fine collision")

    stages = list(halving(g, paired_orders([0, 1, 2]), 1, 1, 2, 0, verify=verify))
    rows = stages[0][1]
    assert len(rows) == 6
    assert all(r.layout is None and r.error == "fine collision" for r in rows[:2])
    assert all(r.layout and r.error is None for r in rows[2:])


def test_handoff_never_certifies_unresolved_poses() -> None:
    from plate_packer.fixed_search import halving

    stages = list(halving(_geometry(3, 4), [[0, 1, 2]], 1, 1, 6, 0, handoff=10))
    trial = stages[0][1][0]
    assert trial.layout is None
    assert trial.proposal and len(trial.history) == 1 and trial.history[0] > 0


def test_expired_halving_does_no_work() -> None:
    from plate_packer.fixed_search import halving

    assert not list(halving(_geometry(3, 4), [[0, 1, 2]], 1, 1, 6, 0, deadline=0))
