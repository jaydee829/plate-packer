"""Check that band feedback repairs never promote a relaxed placement."""

import numpy as np
import pytest

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.feedback import conflicts, repair
from plate_packer.packer import Placement


def _job(width: int) -> tuple[Geometry, list[Placement]]:
    # The first slot clears only the lowest band.
    a = np.array([[2, 3]], np.uint8)
    b = np.array([[3]], np.uint8)
    masks = [{0.0: np.ones_like(m)} for m in (a, b)]
    g = Geometry(masks, masks, [{0.0: a}, {0.0: b}], np.zeros((1, width), np.uint8))
    return g, [Placement(i, i, 0, 0, 0.0) for i in range(2)]


def test_unavoidable_upper_conflict_keeps_incumbent() -> None:
    g, ps = _job(2)
    assert conflicts(g, [ps[0], Placement(1, 0, 0, 0, 0.0)], 2) == {(0, 1, 2): 1}
    result, history = repair(g, ps, 2, steps=4, seed=0)
    assert result == ps
    assert history[0]["overlap"] == [0, 1]
    assert all(sum(h["overlap"]) > 0 for h in history)


def test_feedback_moves_resident_to_clear_upper_band() -> None:
    g, ps = _job(3)
    # At column zero the lower band is clear but the upper one collides.
    # Shifting the resident right separates them without moving the newcomer.
    g.full[1] = {0.0: np.array([[1, 1]], np.uint8)}
    g.bodies = g.full
    g.fields[0] = {0.0: np.array([[4, 3]], np.uint8)}
    g.fields[1] = {0.0: np.array([[1, 2]], np.uint8)}
    result, _ = repair(g, ps, 3, steps=8, seed=0)
    assert [p.plate for p in result] == [0, 0]
    validate_layout(g, result, 7)


def test_large_band_costs_do_not_create_a_false_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import Counter
    from random import Random

    from plate_packer.feedback import _move

    g, ps = _job(2)
    # Both correlations are individually representable. Their sum needs
    # an extra bit to keep the right anchor strictly more expensive.
    maps = iter([np.full((1, 2), 2**24, np.float32), np.array([[0, 1]], np.float32)])
    monkeypatch.setattr("cv2.matchTemplate", lambda *args: next(maps))
    move = _move(g, ps, ps[1], 1, 2, Counter(), Random(0), True)
    assert move is not None and move.col == 0


def test_feedback_fits_over_a_raft_inside_a_border() -> None:
    from collections import Counter
    from random import Random

    from plate_packer.feedback import _move

    full = [{0.0: np.ones((3, 4), np.uint8)} for _ in range(2)]
    bodies = [{0.0: np.pad(np.ones((3, 2), np.uint8), ((0, 0), (0, 2)))} for _ in full]
    border = np.pad(np.zeros((3, 6), np.uint8), 1, constant_values=1)
    g = Geometry(bodies, full, full, border)
    ps = [Placement(i, i, 1, 1, 0.0) for i in range(2)]
    move = _move(g, ps, ps[1], 1, 1, Counter(), Random(0), True)
    assert move == Placement(1, 0, 1, 3, 0.0)
    validate_layout(g, [ps[0], move], 1)


def test_raft_pixels_do_not_trigger_feedback() -> None:
    g, _ = _job(2)
    g.bodies = [{0.0: np.array([[0, 1]], np.uint8)}, {0.0: np.zeros((1, 1), np.uint8)}]
    assert not conflicts(g, [Placement(i, 0, 0, 0, 0.0) for i in range(2)], 2)


def test_repeated_conflict_changes_preferred_anchor_only_with_feedback() -> None:
    g, ps = _job(2)
    g.fields[0][0.0][0, 1] = 1
    # The left slot costs one upper pixel and the right costs two weighted
    # lower pixels. Repeated upper collisions should reverse that preference.
    for adaptive in (True, False):
        result, history = repair(g, ps, 2, steps=60, seed=0, feedback=adaptive)
        assert all(h["overlap"] == [0, 1] for h in history[:9])
        assert any(h["overlap"] == [1, 0] for h in history) == adaptive
        assert result == ps


def test_failed_second_insertion_keeps_first_improvement() -> None:
    m = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(3)]
    g = Geometry(m, m, m, np.zeros((1, 2), np.uint8))
    ps = [Placement(0, 0, 0, 0, 0.0), Placement(1, 1, 0, 0, 0.0), Placement(2, 1, 0, 1, 0.0)]
    result, history = repair(g, ps, 2, steps=3, seed=0, reverse=True)
    assert history[0]["incoming"] == 2
    assert [p.plate for p in result] == [0, 1, 0]
    validate_layout(g, result, 3)


def test_missing_anchor_preserves_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    g, ps = _job(2)
    monkeypatch.setattr("plate_packer.feedback._move", lambda *args: None)
    assert repair(g, ps, 2, steps=3, seed=0) == (ps, [])


def test_stalled_price_cannot_grow_indefinitely() -> None:
    from collections import Counter

    from plate_packer.feedback import Key, _penalize

    prices: Counter[Key] = Counter()
    for _ in range(100):
        _penalize(prices, {(0, 1, 2): 100})
    assert prices[(0, 1, 2)] == 8


def test_fine_rejection_retains_validated_layout() -> None:
    from pathlib import Path
    from runpy import run_path

    probe = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"))
    g, ps = _job(2)
    rejected = [ps[0], Placement(1, 0, 0, 0, 0.0)]
    layout, error = probe["_replay"](g, ps, rejected, 1, 2)
    assert layout == ps
    assert "collision" in error
    assert probe["_replay"](g, ps, ps, 1, 2) == (ps, None)


def test_joint_translation_unjams_two_overlapping_dominoes() -> None:
    from collections import Counter

    from plate_packer.feedback import _joint_move

    m = [{0.0: np.ones((1, 2), np.uint8)} for _ in range(2)]
    g = Geometry(m, m, m, np.zeros((1, 4), np.uint8))
    ps = [Placement(i, 0, 0, 1, 0.0) for i in range(2)]
    # Either domino moving alone still collides at both possible endpoints.
    result = _joint_move(g, ps, ps[0], ps[1], 1, Counter(), radius=1)
    assert result is not None
    assert sorted(p.col for p in result) == [0, 2]
    validate_layout(g, list(result), 1)
    g.border[0, 0] = 1
    assert _joint_move(g, ps, ps[0], ps[1], 1, Counter(), radius=1) is None
    g.border[0, 1] = 1
    assert _joint_move(g, ps, ps[0], ps[1], 1, Counter(), radius=1) is None


def test_joint_move_respects_asymmetric_bands_and_fixed_neighbor() -> None:
    from collections import Counter

    from plate_packer.feedback import _joint_move

    fields = [
        {0.0: np.array([v], np.uint8)}
        for v in (
            [1, 2, 1],
            [2, 1],
            [3],
        )
    ]
    full = [{0.0: np.ones_like(f[0.0])} for f in fields]
    g = Geometry(full, full, fields, np.zeros((1, 6), np.uint8))
    ps = [Placement(i, 0, 0, c, 0.0) for i, c in enumerate([1, 2, 0])]
    # At offset +1 both bands collide. At offset 0 or +2 neither does.
    result = _joint_move(g, ps, ps[0], ps[1], 2, Counter(), radius=2)
    assert result is not None
    validate_layout(g, [*result, ps[2]], 3)


def test_joint_repair_charges_two_moves_and_preserves_infeasible_baseline() -> None:
    g, ps = _job(2)
    # Eight stalled moves trigger the pair attempt. Charging two leaves
    # exactly one ordinary move before the eleven-move limit.
    result, history = repair(g, ps, 2, steps=11, seed=0, joint=True)
    assert result == ps
    assert history[-1]["step"] == 11
    assert sum("joint" in h for h in history) == 1


def test_joint_repair_escapes_a_single_move_minimum() -> None:
    fields = [{0.0: np.array([v], np.uint8)} for v in ([1, 2, 1], [2, 3, 2])]
    masks = [{0.0: np.ones((1, 3), np.uint8)} for _ in fields]
    g = Geometry(masks, masks, fields, np.zeros((1, 5), np.uint8))
    ps = [Placement(i, i, 0, 1, 0.0) for i in range(2)]
    # At matching columns only the upper center overlaps. Shifting one
    # piece by one adds a lower collision. Opposite shifts clear both.
    assert repair(g, ps, 2, steps=20, seed=0)[0] == ps
    result, history = repair(g, ps, 2, steps=20, seed=0, joint=True)
    assert any(h.get("joint", {}).get("accepted") for h in history)
    assert sorted((p.plate, p.col) for p in result) == [(0, 0), (0, 2)]
    validate_layout(g, result, 3)


def test_local_cost_matches_direct_pair_counts_for_fused_and_strict_neighbors() -> None:
    from collections import Counter

    from plate_packer.feedback import _translations

    fields = [
        {0.0: np.array(v, np.uint8)} for v in ([[1, 2], [3, 1]], [[2, 3], [1, 2]], [[3, 1, 3]])
    ]
    full = [{0.0: np.ones_like(f[0.0])} for f in fields]
    bodies = [{0.0: f[0.0].copy()} for f in full]
    for i in (0, 1):
        bodies[i][0.0][0, 0] = 0
    g = Geometry(bodies, full, fields, np.zeros((4, 4), np.uint8))
    p = Placement(0, 0, 1, 1, 0.0)
    neighbors = [Placement(1, 0, 0, 1, 0.0), Placement(2, 0, 2, 0, 0.0)]
    penalties = Counter({(0, 1, 2): 5, (0, 2, 1): 2})
    costs = _translations(g, p, neighbors, 2, penalties, 1)
    for row, col in np.ndindex(costs.shape):
        errors = conflicts(g, [Placement(0, 0, row, col, 0.0), *neighbors], 2)
        expected = sum(
            n * ((8 if key[2] == 1 else 4) + penalties[key])
            for key, n in errors.items()
            if key[0] == 0
        )
        assert costs[row, col] == expected


def test_rotating_both_dominoes_can_keep_one_anchor_fixed() -> None:
    from collections import Counter

    from plate_packer.feedback import _joint_move

    m = [{0.0: np.ones((1, 2), np.uint8), 90.0: np.ones((2, 1), np.uint8)} for _ in range(2)]
    g = Geometry(m, m, m, np.zeros((2, 2), np.uint8))
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    assert _joint_move(g, ps, *ps, 1, Counter(), radius=1) is None
    pair = _joint_move(g, ps, *ps, 1, Counter(), radius=1, rotate=True)
    assert pair is not None
    assert sorted((p.angle, p.col) for p in pair) == [(90.0, 0), (90.0, 1)]
    validate_layout(g, list(pair), 1)
    g.border[1, :] = 1
    assert _joint_move(g, ps, *ps, 1, Counter(), radius=1, rotate=True) is None


def test_nearby_angles_wrap_and_recenter_on_full_canvas() -> None:
    from plate_packer.feedback import _orientations

    horizontal = np.ones((1, 5), np.uint8)
    m = [{0.0: horizontal, 45.0: horizontal, 90.0: horizontal.T, 345.0: horizontal.T}]
    g = Geometry(m, m, m, np.zeros((7, 7), np.uint8))
    poses = _orientations(g, Placement(0, 0, 3, 1, 0.0))
    assert {(p.angle, p.row, p.col) for p in poses} == {(0.0, 3, 1), (345.0, 1, 3), (45.0, 3, 1)}
