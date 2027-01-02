"""Independent relaxation paths for distinct hybrid opening layouts."""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from plate_packer import fixed_search as fs
from plate_packer.config import load_config
from plate_packer.diagnostics import Geometry
from plate_packer.packer import Placement


def geometry(n: int = 3) -> Geometry:
    masks = [{0.0: np.ones((1, 2), np.uint8)} for _ in range(n)]
    return Geometry(masks, masks, masks, np.zeros((1, 2), np.uint8))


def test_config_is_opt_in(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    assert not load_config(path).hybrid_diverse_openings
    path.write_text("[packing]\nhybrid_diverse_openings = true\n", encoding="utf8")
    assert load_config(path).hybrid_diverse_openings
    path.write_text("[packing]\nhybrid_diverse_openings = 1\n", encoding="utf8")
    with pytest.raises(ValueError, match="hybrid_diverse_openings"):
        load_config(path)


def test_fixed_path_cannot_escape_by_transferring_a_piece() -> None:
    start = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    g = geometry(2)
    free = fs._relax(g, start, 2, 1, 7)
    next(free)
    assert next(free)[1] == 0
    observed = []
    path = fs._relax(g, start, 2, 1, 12, observed.append, fixed=True)
    for _ in range(4):
        assert next(path)[1] == 2
    assert all(p.plate == 0 for ps in observed for p in ps)


def test_duplicate_replaced_by_fixed_sibling_from_best_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orders = [[0, 1, 2], [1, 0, 2], [2, 0, 1]]

    # The third order has the same plate membership but a different anchor.
    def path(
        g: Geometry, order: list[int], plates: int, count: int, seed: int, observe: Callable
    ) -> Iterator:
        alt = order[0] == 2
        for step in range(6):
            if order[0] == 1 and step:
                pytest.fail("duplicate opening was relaxed")
            observe([Placement(0, int(step > 0), 0, int(alt), 0.0), Placement(1, 1, 0, 0, 0.0)])
            yield None, ([80, 20, 10] if alt else [60, 55, 45])[min(step, 2)]

    def fixed(
        g: Geometry,
        ps: list[Placement],
        plates: int,
        count: int,
        seed: int,
        observe: Callable,
        *,
        fixed: bool,
    ) -> Iterator:
        assert fixed and seed not in (7, 8)
        assert ps == [Placement(0, 0, 0, 1, 0.0), Placement(1, 1, 0, 0, 0.0)]
        observe(ps)
        yield None, 80
        observe(ps)
        yield None, 3

    monkeypatch.setattr(fs, "_trajectory", path)
    monkeypatch.setattr(fs, "_relax", fixed)

    def solve() -> fs.Trial:
        rows = next(fs.halving(geometry(), orders, 2, 1, 2, 7, handoff=4, diverse=True))[1]
        assert [r.order for r in rows] == [orders[0], orders[2], orders[2]]
        return rows[-1]

    result = solve()
    assert result.fixed_seed is not None and result.fixed_seed == solve().fixed_seed
    assert result.history == [80, 3] and result.proposal and not result.restarted
    assert len(orders) == 3


def test_no_duplicates_still_forks_with_unchanged_survivor_count() -> None:
    g = geometry()
    orders = [[0, 1, 2], [0, 2, 1]]
    rounds = list(fs.halving(g, orders, 2, 1, 1, 11, handoff=1, diverse=True))
    assert [len(rows) for _, rows in rounds] == [3, 1]
    assert sum(t.fixed_seed is not None for t in rounds[0][1]) == 1


def test_one_plate_bypasses_opening_diversity() -> None:
    g = geometry()
    orders = fs.first_orders([0, 1, 2])
    assert list(fs.halving(g, orders, 1, 1, 1, 11, handoff=1, diverse=True)) == list(
        fs.halving(g, orders, 1, 1, 1, 11, handoff=1)
    )


def test_balanced_handoff_reports_fixed_seed_and_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    from plate_packer import hybrid
    from plate_packer.config import PackConfig

    proposal = [Placement(i, i, 0, 0, 0.0) for i in range(3)]

    def halving(*args: object, **kwargs: object) -> Iterator:
        assert kwargs["balanced"] and kwargs["diverse"]
        yield 6, [fs.Trial([0, 1, 2], None, [0], proposal=proposal, fixed_seed=123)]

    monkeypatch.setattr(hybrid, "halving", halving)
    cfg = PackConfig(hybrid_balance=True, hybrid_diverse_openings=True)
    _, detail = next(hybrid._proposals(cfg, geometry(), [[0, 1, 2]], 3, float("inf")))
    assert "fixed opening seed 123" in detail and "plate cells [0, 0, 0]" in detail
