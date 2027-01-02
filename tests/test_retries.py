"""Automatic repair search from a stalled pair and alternative openings."""

from dataclasses import replace

import numpy as np
import pytest

from plate_packer import mesh_optimize as opt
from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.mesh_groups import group_candidates
from plate_packer.packer import Placement


def test_blocker_becomes_new_escape_pair() -> None:
    # A vertical move of the endpoint hits the wide bar on top. The
    # bar itself can slide horizontally through a chain of neighbors.
    shapes = [(10, 5), (10, 5), (5, 16), (4, 16), (5, 13)]
    masks = [{0.0: np.ones(shape, np.uint8)} for shape in shapes]
    g = Geometry(masks, masks, masks, np.zeros((23, 49), np.uint8))
    poses = [
        Placement(i, 0, y, x, 0.0)
        for i, (y, x) in enumerate([(4, 44), (13, 44), (0, 29), (0, 13), (0, 0)])
    ]
    groups = list(group_candidates(g, poses, (0, 1), 1))
    assert groups[:2] == [[2, 0], [3, 2, 4]]
    assert len({tuple(group) for group in groups}) == len(groups)


@pytest.mark.parametrize("clears", [True, False])
def test_group_retry_reports_blocker_for_best_poses(
    monkeypatch: pytest.MonkeyPatch,
    clears: bool,
) -> None:
    poses = [Placement(i, 0, 0, 5 * i, 0.0) for i in range(4)]
    masks = [np.ones((4, 4), np.uint8)] * 4
    visited = []

    def solve(files: list, ps: list[Placement], *args: object) -> opt._Trial:
        visited.append(ps)
        if len(visited) == 1:
            return opt._Trial(ps, (2, 2, 1.0), (0, 1))
        if len(visited) == 2:
            return opt._Trial(ps, (1, 1, 0.5), (2, 3))
        if clears:
            return opt._Trial(ps, (0, 0, 0.0), None)
        return opt._Trial(ps, (1, 2, 0.8), (1, 2))

    def reseed(g: Geometry, ps: list[Placement], group: list[int], count: int) -> list[Placement]:
        assert ps == poses
        return [replace(p, row=group[0]) for p in ps]

    monkeypatch.setattr(opt, "_solve_iterative", solve)
    monkeypatch.setattr(opt, "reseed_group", reseed)
    monkeypatch.setattr(opt, "group_candidates", lambda *args: iter([[1, 0], [2, 1], [3, 2]]))
    result = opt.refine_with_groups(
        [],
        poses,
        PackConfig(),
        masks,
        [],
        [],
        masks,
        masks,
        np.zeros((25, 25), np.uint8),
        max_groups=3,
    )
    assert result.poses[0].row == (2 if clears else 1)
    assert result.pair == (None if clears else (2, 3))
    assert result.first_pair == (0, 1)
    assert result.clear == clears and result.has_contact != clears
    assert result.group == ([2, 1] if clears else [1, 0])
    assert result.attempts == ([[1, 0], [2, 1]] if clears else [[1, 0], [2, 1], [3, 2]])


def test_retry_resumes_eliminated_opening_and_keeps_best_crossing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Callable, Iterator

    from plate_packer import fixed_search as search

    calls = []

    def trajectory(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: Callable
    ) -> Iterator:
        calls.append((order[0], seed))
        scores = {0: [20, 12, 4], 1: [20, 15, 11, 5, 2, 8, 7], 2: [40, 30, 40, 40, 40, 40, 40]}
        for step, score in enumerate(scores[order[0]]):
            observe([Placement(order[0], 0, step, seed, 0.0)])
            yield None, score

    monkeypatch.setattr(search, "_trajectory", trajectory)
    g = Geometry([], [], [], np.zeros((10, 10), np.uint8))
    orders = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    jobs = search.halving(g, orders, 1, 1, 1, 7, handoff=5, retries=1)
    first = next(rows[-1] for _, rows in jobs if rows[-1].proposal)
    assert first.order[0] == 0
    remaining = [row for _, rows in jobs for row in rows if row.proposal]
    assert len(remaining) == 1
    second = remaining[0]
    assert second.proposal
    assert second.order[0] == 1 and second.history[-1] == 2 and second.proposal[0].row == 4
    assert calls.count((1, 7)) == 1


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_retry_limits_are_nonnegative_integers(bad: object) -> None:
    from plate_packer.config import _validate

    for name in ("hybrid_opening_retries", "hybrid_group_retries", "hybrid_plate_retries"):
        with pytest.raises(ValueError, match=name):
            _validate(replace(PackConfig(), **{name: bad}))


def test_retry_only_after_rejection_keeps_accepted_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    from plate_packer import hybrid

    masks = [np.ones((8, 8), np.uint8)] * 2
    original = [Placement(i, i, 0, 0, 0.0) for i in range(2)]
    seen = []

    # Exercise real coarse preparation, halving, scaling and group dispatch.
    # Only the expensive mesh solve and print checks use simulated results.
    def check(files: list, ps: list[Placement], *args: object, **kwargs: object) -> dict:
        seen.append(ps)
        return dict(
            ok=len(seen) == 2,
            spacing=[1] if len(seen) == 1 else [],
            parts=[],
            containment=[],
            shadow=[],
            bands=[],
            pairs_checked=1,
            hashes=[str(len(seen))],
        )

    monkeypatch.setattr(hybrid, "check_print", check)
    monkeypatch.setattr(
        opt, "_solve_iterative", lambda f, ps, *args: opt._Trial(ps, (0, 0, 0.0), None)
    )
    hashes = []
    result, status = hybrid.consolidate_hybrid(
        [],
        original,
        PackConfig(),
        masks,
        [],
        [],
        np.array([]),
        masks,
        masks,
        np.zeros((80, 120), np.uint8),
        float("inf"),
        accepted_hashes=hashes,
    )
    assert len(seen) == 2 and seen[0] != seen[1]
    assert hashes == ["2"] and result == seen[1]
    assert "target reached" in status


def test_opening_retry_skips_duplicate_pose_and_reaches_untried_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator

    from plate_packer import fixed_search as search

    def trajectory(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: object
    ) -> Iterator:
        # Both random streams produce the same first layout. The second
        # opening hasn't run at all when the first proposal is emitted.
        yield [Placement(i, 0, order[0], i, 0.0) for i in range(3)], 0

    monkeypatch.setattr(search, "_trajectory", trajectory)
    g = Geometry([], [], [], np.zeros((10, 10), np.uint8))
    trials = search.halving(g, [[0, 1, 2], [2, 0, 1]], 1, 1, 1, 7, handoff=5, retries=2)
    assert [row.order[0] for _, rows in trials for row in rows if row.proposal] == [0, 2]


def test_mesh_time_does_not_reset_coarse_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Iterator

    from plate_packer import fixed_search as search

    now = [0.0]

    def trajectory(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: object
    ) -> Iterator:
        now[0] += 1
        if order[0] == 0:
            yield [Placement(0, 0, 0, 0, 0.0)], 0
        for loss in (12, 11, 10):
            now[0] += 1
            yield None, loss

    monkeypatch.setattr(search, "monotonic", lambda: now[0])
    monkeypatch.setattr(search, "_trajectory", trajectory)
    g = Geometry([], [], [], np.zeros((10, 10), np.uint8))
    trials = search.halving(
        g, [[0, 1, 2], [2, 0, 1]], 1, 1, 1, 7, handoff=5, retries=1, deadline=3.0
    )
    next(trials)
    now[0] += 200
    assert not list(trials)
    assert now[0] == 203.0


def test_first_cut_can_recover_a_slow_start() -> None:
    from plate_packer.fixed_search import _reserve_orders

    # The best initial placement loses at the first cut. Its reversed
    # opening survives longer but describes a different placement.
    orders = [[0, 1, 2, 3], [1, 0, 2, 3], [2, 3, 0, 1], [3, 1, 0, 2]]
    histories = [[10, 10], [14, 7, 6], [12, 5, 2], [13, 11]]
    assert _reserve_orders(orders, histories, 2, [0, 3]) == [0, 1, 3]


@pytest.mark.parametrize("pair", [None, (0, 1)])
def test_incomplete_mesh_scan_needs_contact_evidence(pair: tuple[int, int] | None) -> None:
    trial = opt._Trial([], (np.inf, np.inf, np.inf), pair)
    assert trial.has_contact == (pair is not None)


def test_retry_reports_bad_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Iterator

    from plate_packer import fixed_search as search

    def trajectory(g: Geometry, order: list[int], *args: object) -> Iterator:
        if order[0]:
            raise ValueError("broken mask")
        yield [Placement(0, 0, 0, 0, 0.0)], 0

    monkeypatch.setattr(search, "_trajectory", trajectory)
    g = Geometry([], [], [], np.zeros((10, 10), np.uint8))
    jobs = search.halving(g, [[0, 1], [1, 0]], 1, 1, 1, 7, handoff=5, retries=1)
    next(jobs)
    with pytest.raises(ValueError, match="broken mask"):
        next(jobs)


@pytest.mark.parametrize("failed", [0, 1])
def test_clear_requires_full_spacing_even_without_contact(
    monkeypatch: pytest.MonkeyPatch, failed: int
) -> None:
    poses = [Placement(i, 0, 0, 5 * i, 0.0) for i in range(2)]
    trial = opt._Trial(poses, (0, failed, 0.1 * failed), (0, 1) if failed else None)
    monkeypatch.setattr(opt, "_solve_iterative", lambda *args: trial)
    result = opt.refine_with_groups(
        [], poses, PackConfig(), [], [], [], [], [], np.zeros((10, 10), np.uint8), max_groups=0
    )
    assert result.clear == (failed == 0)
    assert not result.has_contact
