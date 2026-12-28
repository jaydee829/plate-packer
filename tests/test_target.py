"""Geometry targets and checked hybrid stopping."""

from types import SimpleNamespace

import numpy as np
import pytest

from plate_packer import hybrid
from plate_packer.config import PackConfig
from plate_packer.packer import Placement
from plate_packer.target import plate_target


def test_disc_rim_and_exact_tiling() -> None:
    y, x = np.mgrid[-19:20, -19:20]
    disc = (x * x + y * y <= 376).astype(np.uint8)
    rect = np.ones((30, 40), np.uint8)
    border = np.zeros((120, 200), np.uint8)
    assert disc.sum() <= rect.sum()
    for part, count in [(rect, 1), (disc, 2)]:
        v = [{0.0: part}] * 20
        assert plate_target(v, v, border, 1.0) == count


def test_openings_small_guests_and_empty_bands() -> None:
    ring = np.ones((10, 10), np.uint8)
    ring[2:-2, 2:-2] = 0
    guest = np.ones((6, 6), np.uint8)
    border = np.zeros_like(ring)
    v = [{0.0: ring}, {0.0: guest}]
    assert plate_target(v, v, border, 1.0) == 1
    # An upper-band only part can share the same XY area.
    assert plate_target(v, [v[0], {0.0: guest * 2}], border, 1.0) == 1
    # Two enclosed holes smaller than either core cannot be shared.
    assert plate_target([v[0]] * 2, [v[0]] * 2, np.zeros((10, 15), np.uint8), 1.0) == 2


@pytest.mark.parametrize("outcome", ["reject", "accept", "error"])
def test_stop_after_checked_steps(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    ok = outcome == "accept"
    calls = []
    monkeypatch.setattr(hybrid, "monotonic", lambda: 1.0)
    monkeypatch.setattr("plate_packer.target.monotonic", lambda: 1.0)

    def proposal(*args: object) -> list[tuple[list[Placement], str]]:
        n = args[-2]
        assert isinstance(n, int)
        calls.append((n, args[-1]))
        return [([Placement(i, i % n, 0, 0, 0.0) for i in range(3)], "test")]

    def refine(
        files: object, poses: list[Placement], *args: object, **kwargs: object
    ) -> SimpleNamespace:
        if len(calls) == 2 and outcome == "error":
            raise RuntimeError("failed refinement")
        return SimpleNamespace(poses=poses, group=[], attempts=[], has_contact=False)

    monkeypatch.setattr(hybrid, "_proposals", proposal)
    monkeypatch.setattr(
        hybrid,
        "refine_with_groups",
        refine,
    )
    monkeypatch.setattr(
        hybrid,
        "check_print",
        lambda *a, **kw: dict(
            ok=len(calls) == 1 or ok,
            pairs_checked=1,
            parts=[1],
            spacing=[],
            containment=[],
            shadow=[],
            bands=[],
        ),
    )
    masks = [np.ones((8, 8), np.uint8)] * 3
    poses = [Placement(i, i, 0, 0, 0.0) for i in range(3)]
    result, status = hybrid.consolidate_hybrid(
        [],
        poses,
        PackConfig(),
        masks,
        [],
        [],
        np.array([]),
        masks,
        masks,
        np.zeros((80, 120), np.uint8),
        23.0,
    )
    assert calls == [(2, 23.0), (1, 23.0)]
    assert max(p.plate for p in result) == (0 if ok else 1)
    assert ("target reached" in status) == ok
    if not ok:
        assert "retained checked improvement" in status
    if outcome == "error":
        assert "failed refinement" in status


def test_fit_and_minimum_over_orientations_with_margin() -> None:
    border = np.ones((12, 12), np.uint8)
    border[1:-1, 1:-1] = 0
    variants = {0.0: np.ones((6, 10), np.uint8), 90.0: np.ones((5, 10), np.uint8)}
    v = [variants] * 2
    assert plate_target(v, v, border, 1.0) == 1
    variants[90.0] = np.ones((1, 11), np.uint8)
    assert plate_target(v, v, border, 1.0) == 2


def test_target_aborts_before_second_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr("plate_packer.target.monotonic", lambda: next(ticks))
    v = [{0.0: np.ones((6, 6), np.uint8)}]
    with pytest.raises(TimeoutError, match="budget expired"):
        plate_target(v, v, np.zeros((8, 8), np.uint8), 1.0, deadline=1.0)


def test_no_fitting_angle_disables_early_stop() -> None:
    v = [{0.0: np.ones((12, 12), np.uint8)}] * 2
    assert plate_target(v, v, np.zeros((11, 12), np.uint8), 1.0) == 1
