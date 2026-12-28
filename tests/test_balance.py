"""Exercise balanced handoffs and early failure on the most crowded plate."""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from plate_packer import fixed_search as fs
from plate_packer.config import PackConfig, load_config
from plate_packer.diagnostics import Geometry
from plate_packer.hybrid import _proposals, _refine_proposal
from plate_packer.mesh_optimize import GroupResult
from plate_packer.packer import Placement


def geometry() -> Geometry:
    masks = [{0.0: np.ones((1, 10), np.uint8)} for _ in range(6)]
    return Geometry(masks, masks, masks, np.zeros((8, 30), np.uint8))


def poses(losses: list[int]) -> list[Placement]:
    return [
        Placement(i, i // 2, 0, 10 - losses[i // 2] if i % 2 else 0, 0.0)
        for i in range(2 * len(losses))
    ]


@pytest.mark.parametrize("losses", [[5], [5, 1], [3, 2, 1]])
def test_small_jobs_and_exact_half_pass_immediately(
    monkeypatch: pytest.MonkeyPatch, losses: list[int]
) -> None:
    def path(g: Geometry, o: list[int], p: int, c: int, s: int, observe: Callable) -> Iterator:
        observe(poses(losses))
        yield None, sum(losses)
        pytest.fail("unexpected deferral")

    monkeypatch.setattr(fs, "_trajectory", path)
    jobs = fs.halving(
        geometry(), [list(range(2 * len(losses)))], len(losses), 1, 1, 0, handoff=10, balanced=True
    )
    assert next(jobs)[1][-1].proposal == poses(losses)


def test_peak_changes_promotion_and_deferred_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    def path(g: Geometry, o: list[int], p: int, c: int, s: int, observe: Callable) -> Iterator:
        for losses in [[8, 0, 0]] * 3 if o[0] == 0 else [[4, 3, 3], [4, 3, 3], [3, 3, 3]]:
            observe(poses(losses))
            yield None, sum(losses)

    monkeypatch.setattr(fs, "_trajectory", path)
    orders = [list(range(6)), list(reversed(range(6)))]
    jobs = fs.halving(geometry(), orders, 3, 1, 1, 0, handoff=9, balanced=True, retries=1)
    results = [r.proposal for _, rows in jobs for r in rows if r.proposal]
    assert results == [poses([3, 3, 3]), poses([8, 0, 0])]


def test_hardest_plate_exhausts_repair_before_others() -> None:
    calls = []

    def refine(ps: list[Placement]) -> GroupResult:
        calls.append(ps[0].plate)
        return GroupResult(ps, ps, None, [], None, has_contact=True)

    cfg = PackConfig(hybrid_balance=True, hybrid_plate_retries=1, coarse_res_mm=0.1)
    result, _ = _refine_proposal(geometry(), poses([1, 2, 4]), cfg, refine)
    assert not result and calls == [2, 2]


def test_real_single_plate_search_keeps_same_result() -> None:
    g = geometry()
    for attr in (g.full, g.bodies, g.fields):
        del attr[2:]

    def solve(balance: bool) -> list[Placement] | None:
        return next(fs.halving(g, [[0, 1]], 1, 1, 1, 5, handoff=5, balanced=balance))[1][
            -1
        ].proposal

    baseline = solve(False)
    assert baseline and baseline == solve(True) and {p.plate for p in baseline} == {0}


def test_timeout_can_use_last_deferred_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]

    def path(g: Geometry, o: list[int], p: int, c: int, s: int, observe: Callable) -> Iterator:
        observe(poses([5, 0, 0]))
        now[0] = 2.0
        yield None, 5

    monkeypatch.setattr(fs, "_trajectory", path)
    monkeypatch.setattr(fs, "monotonic", lambda: now[0])
    jobs = fs.halving(
        geometry(), [list(range(6))], 3, 1, 1, 0, handoff=10, balanced=True, deadline=1.0
    )
    result = [r for _, rows in jobs for r in rows if r.proposal]
    assert len(result) == 1 and result[0].deferred and result[0].proposal == poses([5, 0, 0])


@pytest.mark.parametrize("invalid", ["1", '"true"'])
def test_balance_requires_a_toml_boolean(tmp_path: Path, invalid: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f"[packing]\nhybrid_balance = {invalid}\n", encoding="utf8")
    with pytest.raises(ValueError, match="hybrid_balance"):
        load_config(config)


def test_real_three_plate_handoff_stops_on_unresolved_spacing() -> None:
    g = geometry()
    g.border = np.zeros((1, 17), np.uint8)
    cfg = PackConfig(hybrid_balance=True, hybrid_plate_retries=0)
    proposal, detail = next(_proposals(cfg, g, [list(range(6))], 3, float("inf")))
    assert "plate cells [3, 3, 3]" in detail
    assert sorted(p.piece for p in proposal) == list(range(6))
    seen = []

    def insufficient_gap(ps: list[Placement]) -> GroupResult:
        seen.append(ps[0].plate)
        return GroupResult(ps, ps, None, [], None, clear=False, has_contact=False)

    result, status = _refine_proposal(g, proposal, cfg, insufficient_gap)
    assert not result and seen == [0] and "plate 1 unresolved" in status
