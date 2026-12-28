"""Checks for retaining alternative assignments during hybrid halving."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from plate_packer import fixed_search as fs
from plate_packer.config import PackConfig, load_config
from plate_packer.diagnostics import Geometry
from plate_packer.packer import Placement


def bars(widths: tuple[int, ...]) -> Geometry:
    masks = [{0.0: np.ones((1, w), np.uint8)} for w in widths]
    return Geometry(masks, masks, masks, np.zeros((1, 4), np.uint8))


def test_preserved_walk_can_improve_without_taking_an_easier_free_plate() -> None:
    g = bars((1, 3, 3))
    start = [Placement(i, int(i != 0), 0, 0, 0.0) for i in range(3)]
    # One large bar can fit beside the small one, but two large bars must
    # overlap by at least two cells if they stay together on the second bed.
    free = list(islice(fs._relax(g, start.copy(), 2, 1, 0), 3))
    assert free[-1][1] == 0
    seen = []
    locked = fs._relax(g, start.copy(), 2, 1, 0, seen.append, fixed=True)
    assert [loss for _, loss in islice(locked, 3)] == [3, 2, 2]
    assert all([p.plate for p in ps] == [0, 1, 1] for ps in seen)


def test_preserve_previous_grouping_in_one_existing_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    g = bars((3, 3, 3))
    before = [Placement(i, int(i != 0), 0, 0, 0.0) for i in range(3)]
    after = [before[0], replace(before[1], plate=0), before[2]]

    def trajectory(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: Callable
    ) -> Iterator:
        observe(before)
        yield None, 3
        while True:
            observe(after)
            yield None, 3

    # Control only the transfer. The competing branch does real geometry work.
    monkeypatch.setattr(fs, "_trajectory", trajectory)
    orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0]]
    results = list(fs.halving(g, orders, 2, 1, 1, 0, handoff=2, preserve_assignments=True))
    assert [(budget, len(rows)) for budget, rows in results] == [(1, 4), (2, 2)]
    ordinary, kept = results[-1][1]
    assert ordinary.history == [3, 3, 3] and ordinary.preserved_at is None
    assert kept.preserved_at == 0 and kept.history == [3, 2]
    assert kept.proposal and [p.plate for p in kept.proposal] == [0, 1, 1]
    assert len(orders) == 4


def test_plate_permutations_do_not_spend_an_assignment_slot() -> None:
    poses = [Placement(i, i // 2, 0, 0, 0.0) for i in range(4)]
    renamed = [replace(p, plate=1 - p.plate, col=1) for p in reversed(poses)]
    assert fs._assignment(poses) == fs._assignment(renamed)
    assert fs._assignment(poses) != fs._assignment([replace(poses[0], plate=1), *poses[1:]])


def test_one_plate_keeps_ordinary_search_history() -> None:
    g = bars((3, 3, 3))
    orders = fs.paired_orders([0, 1, 2])
    baseline = list(fs.halving(g, orders, 1, 1, 1, 7, handoff=1))
    assert baseline == list(fs.halving(g, orders, 1, 1, 1, 7, handoff=1, preserve_assignments=True))


def test_preservation_is_an_explicit_toml_boolean(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    assert not PackConfig().hybrid_preserve_assignments
    config.write_text("[packing]\nhybrid_preserve_assignments = true\n", encoding="utf8")
    assert load_config(config).hybrid_preserve_assignments
    config.write_text("[packing]\nhybrid_preserve_assignments = 1\n", encoding="utf8")
    with pytest.raises(ValueError, match="hybrid_preserve_assignments"):
        load_config(config)


def test_handoff_before_branch_runs_keeps_it_first_in_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from plate_packer.hybrid import _proposals

    g = bars((3, 3, 3))
    before = [Placement(i, int(i != 0), 0, 0, 0.0) for i in range(3)]
    after = [before[0], replace(before[1], plate=0), before[2]]

    def trajectory(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: Callable
    ) -> Iterator:
        for step in range(7):
            observe(before if step < 6 else after)
            yield None, 3
        # An ordinary reserve can produce a distinct pose for the *same*
        # assignment. A single retry should still try the preserved alternative.
        winner = [*after]
        moving = int(order[0] != 0)
        winner[moving] = replace(winner[moving], col=1)
        while True:
            observe(winner)
            yield None, 2

    monkeypatch.setattr(fs, "_trajectory", trajectory)
    cfg = PackConfig(
        hybrid_balance=True,
        hybrid_preserve_assignments=True,
        hybrid_opening_retries=1,
        z_bands=1,
        coarse_res_mm=10.0,
    )
    orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0]]
    proposals = list(_proposals(cfg, g, orders, 2, float("inf")))
    assert [[p.plate for p in poses] for poses, _ in proposals] == [[0, 0, 1], [0, 1, 1]]
    assert "assignment fixed from sweep 5" in proposals[1][1]
