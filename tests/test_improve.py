"""Tests for the improvement loop: fitness, moves, ILS (spec 2026-08-05)."""

from itertools import pairwise
from typing import TypedDict

import numpy as np
import pytest

import plate_packer.improve as improve_mod
from plate_packer.angles import angle_candidates
from plate_packer.improve import (
    ImproveResult,
    _move_random_reinsert,
    _move_random_swap,
    _move_straggler_promote,
    _move_targeted_reinsert,
    _move_targeted_swap,
    _move_window_shuffle,
    _prerotate_multi_res,
    _reinsert,
    _restart_order,
    _scale_placements,
    _update_beam,
    falkenauer,
    improve,
    perturb,
    plate_fills,
    shake,
)
from plate_packer.packer import Placement, pack, rotate_mask, seed_order


def solid(h, w):
    return np.ones((h, w), np.uint8)


@pytest.mark.parametrize(
    "fills, expected",
    [
        ([1.0], 1.0),
        ([0.5, 0.5], 0.25),
        ([0.6, 0.6], 0.36),
        ([1.0, 0.1, 0.1], 0.34),
    ],
    ids=["one-full", "two-half", "two-0.6", "concentrated-three"],
)
def test_falkenauer_known_values(fills, expected):
    assert falkenauer(fills) == pytest.approx(expected)


def test_falkenauer_prefers_concentration():
    assert falkenauer([0.75, 0.74, 0.73, 0.11]) > falkenauer([0.62, 0.61, 0.54, 0.56])


def test_falkenauer_prefers_fewer_plates_same_area():
    # total fill 1.2 spread over 2 vs 3 plates
    assert falkenauer([0.6, 0.6]) > falkenauer([1.0, 0.19, 0.01])


def test_plate_fills_sums_piece_pixels_per_plate():
    placements = [
        Placement(0, 0, 0, 0, 0.0),
        Placement(1, 0, 0, 5, 0.0),
        Placement(2, 1, 0, 0, 0.0),
    ]
    piece_px = [10, 20, 5]
    fills = plate_fills(placements, piece_px, usable_px=100)
    assert fills == [pytest.approx(0.30), pytest.approx(0.05)]


def test_improve_result_is_frozen():
    r = ImproveResult([], 1, 0, 0.5, 0.5)
    with pytest.raises(AttributeError):
        r.evaluations = 2


def _fixture_placements():
    # plate 0 (fill 0.9): pieces 0,1 (contacts 8, 2); plate 1 (fill 0.1): piece 2
    return [
        Placement(0, 0, 0, 0, 0.0, contact=8.0),
        Placement(1, 0, 0, 5, 0.0, contact=2.0),
        Placement(2, 1, 0, 0, 0.0, contact=1.0),
    ]


def _two_straggler_placements():
    # plate 0 (fill 0.9): piece 0; plate 1 (fill 0.1): pieces 1, 2
    return [
        Placement(0, 0, 0, 0, 0.0, contact=8.0),
        Placement(1, 1, 0, 0, 0.0, contact=2.0),
        Placement(2, 1, 0, 5, 0.0, contact=1.0),
    ]


FILLS = [0.9, 0.1]
ORDER = [0, 1, 2]


def test_straggler_promote_single_mover_exact():
    # movers = [2] (plate 1 is min-fill); a one-element shuffle is itself, so
    # the result is fully determined: [2] + rest [0, 1] in relative order.
    rng = np.random.default_rng(0)
    result = _move_straggler_promote(ORDER, _fixture_placements(), FILLS, rng)
    assert result == [2, 0, 1]


def test_straggler_promote_front_block_is_donor_plate():
    rng = np.random.default_rng(0)
    result = _move_straggler_promote(ORDER, _two_straggler_placements(), FILLS, rng)
    assert set(result[:2]) == {1, 2}
    assert result[2] == 0


def test_straggler_promote_single_plate_falls_back():
    placements = [Placement(0, 0, 0, 0, 0.0), Placement(1, 0, 0, 5, 0.0)]
    rng = np.random.default_rng(1)
    result = _move_straggler_promote([0, 1], placements, [0.5], rng)
    assert sorted(result) == [0, 1]


@pytest.mark.parametrize(
    "table",
    [improve_mod._MOVES, improve_mod._MOVES_STRAGGLER],
    ids=["default", "straggler"],
)
def test_move_table_weights_sum_to_one(table):
    assert sum(w for w, _ in table) == pytest.approx(1.0)


def test_default_table_excludes_straggler_promote():
    # Guards knob-off byte-identity: the legacy table must not gain the move.
    assert all(m is not _move_straggler_promote for _, m in improve_mod._MOVES)
    assert any(m is _move_straggler_promote for _, m in improve_mod._MOVES_STRAGGLER)


def test_perturb_default_equals_explicit_default_table():
    a = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7))
    b = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7), improve_mod._MOVES)
    assert a == b


def test_perturb_straggler_table_reaches_promote():
    # Table entries are direct function references, so monkeypatching the
    # module attribute cannot intercept -- rebuild the table with a spy in the
    # promote slot and sweep seeds until its 10% probability slot is hit.
    calls = []

    def spy(order, placements, fills, rng):
        calls.append(True)
        return _move_straggler_promote(order, placements, fills, rng)

    table = [
        (w, spy if m is _move_straggler_promote else m) for w, m in improve_mod._MOVES_STRAGGLER
    ]
    for s in range(200):
        perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(s), table)
    assert calls


@pytest.mark.parametrize(
    "move",
    [
        _move_targeted_reinsert,
        _move_targeted_swap,
        _move_random_swap,
        _move_random_reinsert,
        _move_straggler_promote,
        _move_window_shuffle,
    ],
    ids=["t-reinsert", "t-swap", "r-swap", "r-reinsert", "s-promote", "window"],
)
def test_moves_return_valid_permutations(move):
    rng = np.random.default_rng(42)
    result = move(ORDER, _fixture_placements(), FILLS, rng)
    assert sorted(result) == ORDER
    assert ORDER == [0, 1, 2]  # input never mutated


def test_reinsert_moves_element():
    assert _reinsert([0, 1, 2, 3], 3, 0) == [3, 0, 1, 2]


def test_targeted_reinsert_moves_min_fill_plate_piece_earlier():
    rng = np.random.default_rng(0)
    result = _move_targeted_reinsert(ORDER, _fixture_placements(), FILLS, rng)
    # piece 2 (only piece on the min-fill plate) must move earlier than pos 2
    assert result.index(2) < 2


def test_targeted_swap_picks_lowest_contact_of_sample():
    # SAMPLE (5) >= population (3): the sample is the whole population, so the
    # lowest-contact piece (2) is always one side of the swap.
    rng = np.random.default_rng(0)
    result = _move_targeted_swap(ORDER, _fixture_placements(), FILLS, rng)
    assert result.index(2) != ORDER.index(2)


def test_targeted_reinsert_single_plate_falls_back():
    placements = [Placement(0, 0, 0, 0, 0.0), Placement(1, 0, 0, 5, 0.0)]
    rng = np.random.default_rng(1)
    result = _move_targeted_reinsert([0, 1], placements, [0.5], rng)
    assert sorted(result) == [0, 1]


def test_window_shuffle_short_order_falls_back():
    rng = np.random.default_rng(2)
    result = _move_window_shuffle([0, 1], _fixture_placements()[:2], [0.5], rng)
    assert sorted(result) == [0, 1]


def test_perturb_is_deterministic_per_seed():
    a = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7))
    b = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7))
    assert a == b


def test_shake_returns_valid_permutation():
    rng = np.random.default_rng(3)
    result = shake(ORDER, _fixture_placements(), FILLS, rng)
    assert sorted(result) == ORDER


def test_restart_order_k0_promotes_stragglers():
    rng = np.random.default_rng(0)
    result = _restart_order(0, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert result == [2, 0, 1]


def test_restart_order_k0_single_plate_falls_through_to_permutation():
    placements = [Placement(0, 0, 0, 0, 0.0), Placement(1, 0, 0, 5, 0.0)]
    rng = np.random.default_rng(0)
    result = _restart_order(0, [0, 1], placements, [0.5], [0, 1], rng)
    assert sorted(result) == [0, 1]


def test_restart_order_k1_is_permutation():
    rng = np.random.default_rng(0)
    result = _restart_order(1, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert sorted(result) == ORDER


def test_restart_order_k2_jitters_seed_order():
    # Probe verified: shake changes the order at seed 0
    rng = np.random.default_rng(0)
    result = _restart_order(2, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert sorted(result) == ORDER
    assert result != ORDER


def test_restart_order_k3_wraps_to_case_0():
    a = _restart_order(3, ORDER, _fixture_placements(), FILLS, ORDER, np.random.default_rng(5))
    b = _restart_order(0, ORDER, _fixture_placements(), FILLS, ORDER, np.random.default_rng(5))
    assert a == b


PIECES = [solid(2, 2), solid(2, 2), solid(2, 2)]


def test_improve_budget_zero_equals_greedy_seed_pack():
    pieces = PIECES
    res = improve(pieces, (6, 6), budget_s=0.0)
    angles = [angle_candidates(p) for p in pieces]
    prerot = [{a: rotate_mask(p, a)[0] for a in ang} for p, ang in zip(pieces, angles, strict=True)]
    order = seed_order(pieces, "difficulty")
    expected = pack(pieces, (6, 6), prerotated=prerot, order=order, validate=False)
    assert res.placements == expected
    assert res.evaluations == 1
    assert res.improvements == 0
    assert res.fitness_initial == res.fitness_final


def test_improve_rejects_coarse_res_below_working(monkeypatch):
    # factor < 1 must raise a clean ValueError, not a raw ZeroDivisionError
    # from conservative_downsample (regression: PR #6 Important #2).
    with pytest.raises(ValueError, match="working_res_mm"):
        improve([solid(2, 2)], (6, 6), budget_s=0.0, working_res_mm=0.1, coarse_res_mm=0.04)


class _SearchOptions(TypedDict, total=False):
    budget_s: float
    patience: int
    min_improvement: float
    seed: int
    restarts: int
    straggler_moves: bool
    working_res_mm: float
    coarse_res_mm: float


def test_improve_same_seed_same_result():
    kwargs = _SearchOptions(budget_s=0.5, patience=10, min_improvement=0.0, seed=7)
    a = improve(PIECES, (6, 6), **kwargs)
    b = improve(PIECES, (6, 6), **kwargs)
    assert a.placements == b.placements
    assert (a.evaluations, a.improvements) == (b.evaluations, b.improvements)


def test_improve_stall_stop_counts_evaluations():
    # min_improvement can never be met -> marker never resets -> exactly
    # patience loop evaluations after the initial one.
    res = improve(PIECES, (6, 6), budget_s=60.0, patience=3, min_improvement=10.0)
    assert res.evaluations == 4  # 1 initial + 3 stalled


def test_improve_restarts_negative_rejected():
    with pytest.raises(ValueError, match="restarts"):
        improve(PIECES, (6, 6), budget_s=0.0, restarts=-1)


def test_improve_restarts_zero_reports_zero_used():
    res = improve(PIECES, (6, 6), budget_s=60.0, patience=3, min_improvement=10.0)
    assert res.restarts_used == 0


def test_improve_restarts_extend_the_stalled_search():
    # patience=3 with unmeetable min_improvement: an epoch is its opening
    # evaluation plus 3 stalled ones. Base run: 1 initial + 3 = 4. Each
    # restart adds 1 restart evaluation + 3 stalled: 4 + 2 * 4 = 12.
    kwargs = _SearchOptions(budget_s=60.0, patience=3, min_improvement=10.0)
    base = improve(PIECES, (6, 6), **kwargs)
    kwargs["restarts"] = 2
    res = improve(PIECES, (6, 6), **kwargs)
    assert base.evaluations == 4
    assert res.evaluations == 12
    assert res.restarts_used == 2


def test_improve_restarts_budget_expiry_skips_restarts(monkeypatch):
    monkeypatch.setattr("plate_packer.improve.time.monotonic", _FakeClock(0))
    res = improve(PIECES, (6, 6), budget_s=0.2, patience=10**9, min_improvement=0.0, restarts=5)
    assert res.evaluations == 1
    assert res.restarts_used == 0


# Mixed-size pieces on a plate tight enough to spill to 2 plates under some
# orderings but not others, at factor=1 (coarse_res_mm == working_res_mm, so
# coarse == fine and coarse fitness is not saturated at the degenerate 1.0
# every ordering hits when everything trivially fits one plate, as PIECES on
# (6, 6) does). Used for the epoch/restart regression pins below (ADR-018
# review, IMPORTANT 1 and 2): PIECES is too small to make epoch and global
# state ever diverge, so it can't distinguish the epoch-restructure mutations.
_MIXED_PIECES = [
    solid(3, 3),
    solid(2, 4),
    solid(4, 2),
    solid(2, 2),
    solid(3, 2),
    solid(2, 3),
    solid(3, 4),
]
_MIXED_RES = _SearchOptions(working_res_mm=0.1, coarse_res_mm=0.1)  # factor=1


def test_improve_restarts_coarse_best_never_worse():
    # Epochs only ADD evaluations after the knob-off stopping point and the
    # global best is monotone, so the best beam coarse fitness cannot regress.
    # Non-vacuity: PIECES on (6, 6) packs to one saturated plate (fitness 1.0
    # for every ordering), making the old version of this test true for any
    # implementation. _MIXED_PIECES on (6, 8) at factor=1 spills to 2 plates
    # with ordering-sensitive fill, so both sides are genuinely < 1.0 and
    # restarts=3 strictly beats restarts=0 at this seed (below), not just
    # ties it.
    kwargs = _SearchOptions(budget_s=60.0, patience=5, min_improvement=10.0, seed=2, **_MIXED_RES)
    off = improve(_MIXED_PIECES, (6, 8), **kwargs)
    kwargs["restarts"] = 3
    on = improve(_MIXED_PIECES, (6, 8), **kwargs)
    off_max = max(c for c, _, _ in off.beam)
    on_max = max(c for c, _, _ in on.beam)
    assert off_max < 1.0 and on_max < 1.0  # non-vacuity: not the saturated case
    assert on_max > off_max  # this seed: restarts strictly improve, not just tie
    assert on_max == pytest.approx(0.4871961805555555)
    assert off_max == pytest.approx(0.4533420138888889)


def test_improve_restarts_epoch_acceptance_and_restart_seeding_pinned():
    # Mutation-kill regression (ADR-018 review, IMPORTANT 1). Pins a run where
    # epoch and global state genuinely diverge (mixed pieces, factor=1, some
    # epochs stall below the historical global best) against three of the
    # reviewer's four mutations to the epoch loop:
    #   (a) `if fit > epoch_fit:` -> `if fit > best_fit:` (deletes epoch-basin
    #       acceptance: gates in-epoch accepts on the ALL-TIME best instead of
    #       the epoch's own marker)
    #   (b) the restart call seeded from `epoch_order`/`epoch_best`/epoch fills
    #       instead of `best_order`/`best`/`best_fills` (restart must resume
    #       from the GLOBAL best, not the stale epoch it is replacing)
    #   (c) deleting the `beam_list = _update_beam(...)` call inside the
    #       restart branch (the restart's own opening evaluation must reach
    #       the beam like any other evaluation)
    # Verified live (see task-3-report.md fix-round section): each mutation
    # applied to improve.py individually changes evaluations/restarts_used/
    # improvements/fitness_final/beam vs. this pinned baseline, and reverting
    # restores it.
    kwargs = _SearchOptions(
        budget_s=60.0, patience=3, min_improvement=0.0, restarts=4, seed=1, **_MIXED_RES
    )
    res = improve(_MIXED_PIECES, (6, 8), **kwargs)
    assert res.evaluations == 28
    assert res.restarts_used == 4
    assert res.improvements == 2
    assert res.fitness_final == pytest.approx(0.4871961805555555)
    assert sorted(round(c, 10) for c, _, _ in res.beam) == [
        0.4377170139,
        0.4533420139,
        0.4533420139,
        0.4533420139,
        0.4871961806,
    ]


def test_improve_restarts_global_best_promotion_pinned():
    # Mutation-kill regression (ADR-018 review, IMPORTANT 1), companion to the
    # test above. This seed/patience/restarts combination triggers mutation
    # (d) -- deleting the "if fit > best_fit: best = ...; improvements += 1;
    # on_improve(...)" promotion block inside the restart branch -- which the
    # test above does not catch (a restart's opening evaluation does not beat
    # the historical best at that seed, so the promotion block is a no-op
    # there). Here a restart's opening evaluation IS a new global best, so
    # skipping the promotion undercounts res.improvements. Also re-verified
    # live against mutations (a) and (c), which this fixture also kills.
    kwargs = _SearchOptions(
        budget_s=60.0, patience=8, min_improvement=0.0, restarts=3, seed=20, **_MIXED_RES
    )
    res = improve(_MIXED_PIECES, (6, 8), **kwargs)
    assert res.evaluations == 44
    assert res.restarts_used == 3
    assert res.improvements == 2
    assert res.fitness_final == pytest.approx(0.4871961805555555)
    assert sorted(round(c, 10) for c, _, _ in res.beam) == [
        0.4377170139,
        0.4377170139,
        0.4533420139,
        0.4533420139,
        0.4871961806,
    ]


def test_improve_restarts_same_seed_same_result():
    kwargs = _SearchOptions(
        budget_s=60.0, patience=3, min_improvement=10.0, seed=7, restarts=2, straggler_moves=True
    )
    a = improve(PIECES, (6, 6), **kwargs)
    b = improve(PIECES, (6, 6), **kwargs)
    assert a.placements == b.placements
    assert (a.evaluations, a.restarts_used) == (b.evaluations, b.restarts_used)


@pytest.mark.parametrize(
    "flag, expected_table", [(False, "_MOVES"), (True, "_MOVES_STRAGGLER")], ids=["off", "on"]
)
def test_improve_straggler_moves_selects_table(monkeypatch, flag, expected_table):
    # improve() resolves `perturb` from module globals at call time, so a
    # module-attribute spy intercepts (same pattern as the consolidate spies).
    seen = []
    real = improve_mod.perturb

    def spy(order, placements, fills, rng, moves):
        seen.append(moves)
        return real(order, placements, fills, rng, moves)

    monkeypatch.setattr(improve_mod, "perturb", spy)
    improve(PIECES, (6, 6), budget_s=60.0, patience=2, min_improvement=10.0, straggler_moves=flag)
    assert seen
    assert all(m is getattr(improve_mod, expected_table) for m in seen)


def test_improve_budget_stop_terminates_before_any_iteration(monkeypatch):
    # Budget already exhausted when the first while-guard is checked: the loop
    # must not run, leaving only the initial evaluation. _FakeClock(0) fails the
    # guard immediately. patience is unreachable so ONLY the budget can stop it.
    monkeypatch.setattr("plate_packer.improve.time.monotonic", _FakeClock(0))
    res = improve(PIECES, (6, 6), budget_s=0.2, patience=10**9, min_improvement=0.0)
    assert res.evaluations == 1


def test_improve_fitness_never_worsens():
    res = improve(PIECES, (6, 6), budget_s=0.5, patience=20, min_improvement=0.0)
    assert res.fitness_final >= res.fitness_initial


def test_improve_on_improve_reports_increasing_fitness():
    seen = []
    improve(
        [solid(3, 3), solid(3, 3), solid(2, 2), solid(2, 2)],
        (7, 7),
        budget_s=1.0,
        patience=50,
        min_improvement=0.0,
        seed=3,
        on_improve=lambda evals, plates, fit: seen.append((evals, plates, fit)),
    )
    fits = [f for _, _, f in seen]
    assert fits == sorted(fits)
    assert all(f2 > f1 for f1, f2 in pairwise(fits))


class _FakeClock:
    """monotonic() returns 0.0 for the first (allowed_iters + 1) calls -- the
    `start` capture plus that many passing while-guard checks -- then a large
    value that fails the guard. Emulates a machine that fits exactly
    `allowed_iters` loop evaluations into the budget, with no real-time jitter.
    """

    def __init__(self, allowed_iters):
        self._remaining = allowed_iters + 1

    def __call__(self):
        if self._remaining > 0:
            self._remaining -= 1
            return 0.0
        return 9999.0


# Diverse pieces so different insertion orders yield different packings.
_WALL_PIECES = [solid(3, 3), solid(2, 4), solid(4, 2), solid(2, 2), solid(3, 2)]


@pytest.mark.parametrize(
    "allowed_iters, expected_evaluations",
    [(3, 4), (7, 8)],
    ids=["fast-machine-3", "slow-machine-7"],
)
def test_improve_wall_clock_eval_count_follows_time_schedule(
    monkeypatch, allowed_iters, expected_evaluations
):
    # Same seed, different clock speeds -> different evaluation counts. This is
    # the budget-bounded path that is machine-dependent (see improve() docstring):
    # patience is set unreachably high so ONLY the wall clock stops the loop.
    monkeypatch.setattr("plate_packer.improve.time.monotonic", _FakeClock(allowed_iters))
    res = improve(_WALL_PIECES, (8, 8), budget_s=1.0, patience=10**9, min_improvement=0.0, seed=5)
    assert res.evaluations == expected_evaluations


def test_improve_deterministic_for_fixed_eval_count(monkeypatch):
    # With the evaluation count pinned (fixed clock schedule) the run is fully
    # reproducible per seed -- the property the docstring actually guarantees.
    def run():
        monkeypatch.setattr("plate_packer.improve.time.monotonic", _FakeClock(6))
        return improve(
            _WALL_PIECES, (8, 8), budget_s=1.0, patience=10**9, min_improvement=0.0, seed=5
        )

    a, b = run(), run()
    assert a.placements == b.placements
    assert (a.evaluations, a.improvements) == (b.evaluations, b.improvements)


def test_update_beam_keeps_top_k_by_fitness():
    beam = []
    for order, fit in ([0, 1, 2], 0.3), ([2, 1, 0], 0.5), ([1, 0, 2], 0.4):
        beam = _update_beam(beam, order, fit, k=2)
    assert [f for f, _ in beam] == [0.5, 0.4]
    assert [o for _, o in beam] == [[2, 1, 0], [1, 0, 2]]


def test_update_beam_dedupes_identical_orderings():
    beam = _update_beam([], [0, 1, 2], 0.3, k=5)
    beam = _update_beam(beam, [0, 1, 2], 0.3, k=5)
    assert len(beam) == 1


def test_update_beam_keeps_best_fitness_for_repeated_ordering():
    beam = _update_beam([], [0, 1, 2], 0.3, k=5)
    beam = _update_beam(beam, [0, 1, 2], 0.7, k=5)
    assert beam == [(0.7, [0, 1, 2])]


def test_update_beam_breaks_fitness_ties_by_ordering():
    beam = _update_beam([], [2, 1, 0], 0.5, k=5)
    beam = _update_beam(beam, [0, 1, 2], 0.5, k=5)
    assert [o for _, o in beam] == [[0, 1, 2], [2, 1, 0]]  # ascending tuple order


def test_update_beam_does_not_mutate_input():
    original = [(0.5, [2, 1, 0])]
    _update_beam(original, [0, 1, 2], 0.9, k=5)
    assert original == [(0.5, [2, 1, 0])]


def test_prerotate_multi_res_keys_match_angles_at_both_resolutions():
    pieces = [solid(3, 5)]
    fine, coarse = _prerotate_multi_res(pieces, [[0.0, 90.0]], factor=2)
    assert set(fine[0]) == {0.0, 90.0}
    assert set(coarse[0]) == {0.0, 90.0}


@pytest.mark.parametrize("angle", [0.0, 90.0, 30.0], ids=["0deg", "90deg", "30deg"])
def test_prerotate_coarse_is_superset_of_fine(angle):
    # Every ON pixel of the fine rotated mask must fall in an ON coarse cell
    # (block-max grows-never-shrinks) -> coarse-legal implies fine-legal.
    piece = np.zeros((6, 10), np.uint8)
    piece[1:5, 2:8] = 1
    factor = 3
    fine, coarse = _prerotate_multi_res([piece], [[angle]], factor)
    fm, cm = fine[0][angle], coarse[0][angle]
    fr, fc = np.nonzero(fm)
    assert cm[fr // factor, fc // factor].all()


def test_prerotate_factor_one_coarse_equals_fine():
    pieces = [solid(4, 4)]
    fine, coarse = _prerotate_multi_res(pieces, [[0.0]], factor=1)
    np.testing.assert_array_equal(fine[0][0.0], coarse[0][0.0])


def test_improve_result_has_beam_field():
    res = improve(PIECES, (6, 6), budget_s=0.0)
    assert isinstance(res.beam, list)
    for _coarse_fit, _fine_fit, n_plates in res.beam:
        assert isinstance(n_plates, int)


def test_improve_returns_best_fine_not_best_coarse():
    # fitness_final is a FINE fitness and never below the seed's fine fitness.
    res = improve(_WALL_PIECES, (10, 10), budget_s=0.4, patience=40, min_improvement=0.0, seed=5)
    assert res.fitness_final >= res.fitness_initial


def test_improve_coarse_legal_orderings_pack_legally_at_fine():
    # Every returned placement must be collision-free at fine resolution
    # (coarse-legal => fine-legal).
    pieces = [solid(3, 3), solid(2, 4), solid(4, 2), solid(2, 2)]
    res = improve(pieces, (8, 8), budget_s=0.3, patience=30, min_improvement=0.0, seed=1)
    occ = {}
    for p in res.placements:
        m, _ = rotate_mask(pieces[p.piece], p.angle)
        plate = occ.setdefault(p.plate, np.zeros((8, 8), np.uint8))
        plate[p.row : p.row + m.shape[0], p.col : p.col + m.shape[1]] += m
    assert all(plate.max() <= 1 for plate in occ.values())


def test_improve_beam_size_bounded_by_beam_param():
    res = improve(
        _WALL_PIECES, (10, 10), budget_s=0.3, patience=40, min_improvement=0.0, seed=5, beam=3
    )
    assert len(res.beam) <= 3


def test_improve_survives_coarse_growth_of_margin_frame():
    # A near-plate-spanning piece fits the FINE empty plate but its block-max
    # coarse variant cannot seat the coarse (margin-grown) plate. improve()
    # must fall back to fine resolution instead of raising a misleading
    # "does not fit" (ADR-004).
    plate_shape = (40, 40)
    margin = np.zeros(plate_shape, np.uint8)
    margin[:3, :] = 1
    margin[-3:, :] = 1
    margin[:, :3] = 1
    margin[:, -3:] = 1
    piece = np.ones((34, 4), np.uint8)  # fits the 34x34 fine usable band
    res = improve([piece], plate_shape, plate_mask=margin, budget_s=0.0)
    assert len(res.placements) == 1
    assert res.placements[0].plate == 0


@pytest.mark.parametrize("scale", [1, 4], ids=["scale-1", "scale-4"])
def test_scale_placements_scales_anchors_only(scale):
    pls = [Placement(0, 0, 2, 3, 90.0, 5.0), Placement(1, 1, 0, 5, 0.0, 2.0)]
    out = _scale_placements(pls, scale)
    assert [(p.piece, p.plate, p.row, p.col, p.angle, p.contact) for p in out] == [
        (0, 0, 2 * scale, 3 * scale, 90.0, 5.0),
        (1, 1, 0, 5 * scale, 0.0, 2.0),
    ]


def test_improve_boundary_keeps_full_on_plate():
    # body: narrow central column; full: full-width raft (shared 12x12 canvas
    # after prep). With boundary on, the returned layout's full shadows must all
    # fit the plate (a smoke check that boundary is honored end to end).
    full = np.ones((12, 12), np.uint8)
    body = np.zeros((12, 12), np.uint8)
    body[:, 4:8] = 1
    res = improve(
        [body, body],
        (12, 48),
        boundary_pieces=[full, full],
        budget_s=0.0,
        angle_cap=1,
        min_edge_frac=0.5,
        safety_grid=0,
        validate=True,
    )
    for pl in res.placements:
        fr, _ = rotate_mask(full, pl.angle)
        assert pl.row + fr.shape[0] <= 12
        assert pl.col + fr.shape[1] <= 48


def test_improve_output_in_bounds_and_collision_free_nondivisible_plate():
    # plate_shape (10, 10) is NOT a multiple of the coarse factor (4), exercising
    # the coarse-plate padding guard: every returned placement (fine re-pack or
    # the scaled-coarse layout) must be collision-free AND fully inside the plate.
    pieces = [solid(3, 3), solid(2, 4), solid(4, 2), solid(3, 2), solid(2, 2)]
    res = improve(pieces, (10, 10), budget_s=0.3, patience=30, min_improvement=0.0, seed=2)
    occ = {}
    for p in res.placements:
        m, _ = rotate_mask(pieces[p.piece], p.angle)
        assert p.row + m.shape[0] <= 10 and p.col + m.shape[1] <= 10  # in bounds
        plate = occ.setdefault(p.plate, np.zeros((10, 10), np.uint8))
        plate[p.row : p.row + m.shape[0], p.col : p.col + m.shape[1]] += m
    assert all(plate.max() <= 1 for plate in occ.values())


def test_improve_nest_alpha_kwarg_reaches_all_pack_calls(monkeypatch):
    """Monkeypatch pack() to verify nest_alpha kwarg reaches ALL internal calls.
    Guards against the parameter being accepted in the signature but dropped
    before one of the two internal pack() calls (coarse or fine)."""
    from plate_packer import improve as improve_module

    captured_kwargs = []
    original_pack = improve_module.pack

    def spy_pack(*args, **kwargs):
        captured_kwargs.append(kwargs.copy())
        return original_pack(*args, **kwargs)

    monkeypatch.setattr(improve_module, "pack", spy_pack)

    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    b_body = np.zeros((20, 20), np.uint8)
    b_body[:, :4] = 1

    nest_alpha_test_value = 0.7
    improve(
        [a_body, b_body],
        (20, 60),
        budget_s=0.0,  # forces seed's fine_candidates path
        boundary_pieces=[full, full],
        nest_alpha=nest_alpha_test_value,
    )

    # At budget_s=0.0, seed's fine_candidates() calls both fine_pack() and
    # eval_coarse() (see improve.py:354, 399-410), so >= 2 pack calls expected.
    assert len(captured_kwargs) >= 2, f"Expected >= 2 pack calls, got {len(captured_kwargs)}"

    # Verify nest_alpha reaches every pack() call with correct value
    for i, kw in enumerate(captured_kwargs):
        assert "nest_alpha" in kw, f"Call {i}: nest_alpha missing from kwargs"
        assert kw["nest_alpha"] == nest_alpha_test_value, (
            f"Call {i}: nest_alpha={kw['nest_alpha']}, expected {nest_alpha_test_value}"
        )


def test_improve_nest_alpha_pure_nesting_affects_placement():
    """Pure nesting score (nest_alpha=1.0, edge_contact_weight=0.0) produces
    measurably different placement scores than contact-only, demonstrating the
    blended score actually reaches the returned placements (not just the pack()
    signature). Uses the same fixture as test_nest_alpha_steers_fused_placement
    in test_packer.py: piece 1 (body cols 0-3) lands at col 0 under pure
    nesting (full overlap with piece 0's raft)."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1  # A's body: cols 16-19
    b_body = np.zeros((20, 20), np.uint8)
    b_body[:, :4] = 1  # B's body: cols 0-3

    # Pure nesting: 100% nesting blend, 0% contact
    res_nest = improve(
        [a_body, b_body],
        (20, 60),
        budget_s=0.0,
        boundary_pieces=[full, full],
        nest_alpha=1.0,
        edge_contact_weight=0.0,
    )

    # Contact-only: 100% contact blend, 0% nesting (baseline)
    res_contact = improve(
        [a_body, b_body],
        (20, 60),
        budget_s=0.0,
        boundary_pieces=[full, full],
        nest_alpha=0.0,
        edge_contact_weight=1.0,
    )

    # Under pure nesting, both pieces should fit on plate 0
    assert max(p.plate for p in res_nest.placements) == 0

    # Find piece 1's placement under pure nesting
    piece_1_nest = next(p for p in res_nest.placements if p.piece == 1)

    # Under pure nesting (nest_alpha=1.0), piece 1 should stack fully over
    # piece 0's raft at col 0 (verified vs contact-only behavior in test_packer.py)
    assert piece_1_nest.col == 0, (
        f"Pure nesting: piece 1 should be at col 0, got col {piece_1_nest.col}"
    )

    # The placement scores (contact field) should differ between pure nesting
    # and contact-only, proving the blend coefficient affects selection
    nest_scores = [p.contact for p in res_nest.placements]
    contact_scores = [p.contact for p in res_contact.placements]

    # At minimum, the score vectors should be different: nesting prioritizes
    # overlap, contact prioritizes pixel proximity. Verify at least one
    # placement has a different score between the two runs.
    assert nest_scores != contact_scores, (
        f"Placement scores should differ: nest {nest_scores} vs contact {contact_scores}"
    )

    # Verify anytime guarantee: fitness never worsens
    assert res_nest.fitness_final >= res_nest.fitness_initial
    assert res_contact.fitness_final >= res_contact.fitness_initial


def test_ejection_closes_a_synthetic_greedy_spill() -> None:
    from plate_packer.packer import bottom_left

    pieces = [solid(5, 6), solid(6, 3), solid(2, 8), solid(3, 3)]

    def run(trials: int) -> ImproveResult:
        return improve(
            pieces,
            (10, 10),
            choose=bottom_left,
            budget_s=0,
            coarse_res_mm=0.1,
            angle_cap=1,
            ordering="area",
            consolidate=True,
            ejection_trials=trials,
        )

    assert max(p.plate for p in run(0).placements) == 1
    result = run(1)
    assert result.plates_dropped == 1
    assert [p.plate for p in result.placements] == [0] * 4


def test_improve_consolidate_on_calls_pass_once_per_candidate(monkeypatch):
    """Plumbing: with the knob on, the consolidation pass runs on every fine
    candidate (budget 0 -> seed's fine re-pack + realized-coarse = 2 calls).
    The fake is identity, so results are unchanged."""
    calls = []

    def fake(placements, *args, **kwargs):
        calls.append(kwargs.get("ejection_trials"))
        return placements, 0

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    pieces = [solid(10, 8), solid(10, 6)]
    improve_mod.improve(pieces, (10, 30), budget_s=0.0, consolidate=True, ejection_trials=2)
    assert calls == [2, 2]


def test_improve_consolidate_off_never_calls_consolidate(monkeypatch):
    """Plumbing: with the knob off, the consolidation pass never runs."""
    calls = []

    def fake(placements, *args, **kwargs):
        calls.append(1)
        return placements, 0

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    pieces = [solid(10, 8), solid(10, 6)]
    improve_mod.improve(pieces, (10, 30), budget_s=0.0, consolidate=False)
    assert calls == []


# Shared fixture for the plate-count-first gate tests below: 4 pieces (two
# 450px "big" rects, two 20px "small" rects) on a (10, 100) plate (usable =
# 1000px, no margin), so per-plate fills land on tidy fractions. Falkenauer
# = mean of squared fills: rival (0.9, 0.02, 0.02) ->
# (0.81+0.0004+0.0004)/3 = 0.2702666...; consolidated (0.47, 0.47) ->
# (0.2209+0.2209)/2 = 0.2209; greedy 3-plate (0.9, 0.9, 0.08) ->
# (0.81+0.81+0.0064)/3 = 0.5421333...
def _gate_pieces():
    return [solid(9, 50), solid(9, 50), solid(2, 10), solid(2, 10)]


def test_improve_consolidate_on_prefers_fewer_plates_over_higher_fitness(monkeypatch):
    """Gate direction 1 (the heart of this task): with consolidate=True,
    selection is plate-count-first, so a fake-forced 2-plate candidate (fills
    0.47/0.47 -> falkenauer ~0.2209) must beat a 3-plate rival (fills
    0.9/0.02/0.02 -> falkenauer ~0.2703) EVEN THOUGH the rival's raw fitness
    is strictly higher. fitness_initial (the seed's first fine candidate) is
    pinned to the rival's value, confirming fitness_final < fitness_initial
    here -- the trade-off the plate-count-first gate exists to make."""
    n = {"i": 0}

    def fake(placements, *args, **kwargs):
        n["i"] += 1
        if n["i"] == 1:
            # "rival": 3 plates, high concentration (0.9/0.02/0.02).
            # drops=1 (not 0) so _post recomputes fitness from these
            # placements rather than keeping the pre-consolidation fit.
            rival = [
                Placement(0, 0, 0, 0, 0.0),
                Placement(1, 0, 0, 0, 0.0),
                Placement(2, 1, 0, 0, 0.0),
                Placement(3, 2, 0, 0, 0.0),
            ]
            return rival, 1
        # "consolidated": 2 plates, evenly split (0.47/0.47).
        consolidated = [
            Placement(0, 0, 0, 0, 0.0),
            Placement(2, 0, 0, 0, 0.0),
            Placement(1, 1, 0, 0, 0.0),
            Placement(3, 1, 0, 0, 0.0),
        ]
        return consolidated, 1

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    res = improve_mod.improve(_gate_pieces(), (10, 100), budget_s=0.0, consolidate=True)
    assert max(p.plate for p in res.placements) == 1  # 2 plates: the consolidated winner
    assert res.plates_dropped == 1
    assert res.fitness_initial == pytest.approx(0.2702666666666667)  # the rival, unselected
    assert res.fitness_final == pytest.approx(0.2209)  # the winner: strictly lower fitness
    assert res.fitness_final < res.fitness_initial


def test_improve_consolidate_off_prefers_higher_fitness_ignoring_fake(monkeypatch):
    """Gate direction 2 (companion to the test above): same piece shapes as
    the ON test, but on a plate where they genuinely spill to 3 real plates
    without any consolidation. With consolidate=False, _consolidate is never
    called (pinned separately by test_improve_consolidate_off_never_calls_
    consolidate, and enforced here too via a fake that raises if invoked), so
    the real, unconsolidated, higher-fitness 3-plate candidate wins and
    plates_dropped stays 0 -- the plate-count-first gate does not activate."""
    calls = []

    def fake(placements, *args, **kwargs):
        calls.append(1)
        raise AssertionError("consolidate=False must never call _consolidate")

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    # Same piece shapes as the ON test, on a narrower plate (10, 50) where
    # neither 450px piece fits alongside the other -- real greedy packing
    # genuinely spills to 3 plates (fills 0.9/0.9/0.08 -> falkenauer
    # ~0.54213), unlike the fake-forced 2-plate scenario above.
    res = improve_mod.improve(_gate_pieces(), (10, 50), budget_s=0.0, consolidate=False)
    assert calls == []
    assert max(p.plate for p in res.placements) == 2  # 3 plates: no consolidation applied
    assert res.plates_dropped == 0
    assert res.fitness_final == pytest.approx(0.5421333333333334)
    assert res.fitness_final == res.fitness_initial
