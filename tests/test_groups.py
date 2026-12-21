"""Group ejection needs a complete, legal relocation before it commits."""

from pathlib import Path

import numpy as np
import pytest

from plate_packer.config import load_config
from plate_packer.packer import Placement, bottom_left, consolidate


def blocks(*widths: int) -> list[dict[float, np.ndarray]]:
    return [{0.0: np.ones((10, w), np.uint8)} for w in widths]


def layout(*positions: tuple[int, int]) -> list[Placement]:
    return [Placement(i, p, 0, x, 0.0) for i, (p, x) in enumerate(positions)]


def test_cross_plate_group() -> None:
    pieces = blocks(6, 2, 6, 2, 8, 8, 4, 4)
    before = layout((0, 0), (0, 6), (1, 0), (1, 6), (2, 0), (3, 0), (4, 0), (4, 4))
    border = np.zeros((10, 10), np.uint8)
    assert consolidate(before, pieces, None, border, ejection_trials=6) == (before, 0)
    after, drops = consolidate(
        before, pieces, None, border, choose=bottom_left, group_trials=1, bands=pieces
    )
    assert drops == 1
    assert {after[i].plate for i in (1, 3)} == {2, 3}
    assert {after[i].plate for i in (6, 7)} == {0, 1}
    assert all(after[i].col == 6 for i in (6, 7))


def test_failed_pair_rolls_back_but_later_pair_can_improve() -> None:
    pieces = blocks(6, 2, 6, 2, 4, 4)
    before = layout((0, 0), (0, 6), (1, 0), (1, 6), (2, 0), (2, 4))
    border = np.zeros((10, 10), np.uint8)
    # The two smallest blockers open exactly enough space for both arrivals.
    assert consolidate(before, pieces, None, border, group_trials=1) == (before, 0)
    after, drops = consolidate(before, pieces, None, border, group_trials=5)
    assert drops == 0
    assert sum(p.plate == 2 for p in after) == 1
    assert sorted(p.piece for p in after) == list(range(6))


@pytest.mark.parametrize("value", ["-1", "true", "1.5"])
def test_invalid_group_trials(tmp_path: Path, value: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[packing]\ngroup_trials={value}\n")
    with pytest.raises(ValueError, match="group_trials"):
        load_config(path)


def test_reverse_order_fits_the_only_three_column_gap() -> None:
    pieces = blocks(6, 2, 5, 3, 7, 8, 4, 5)
    before = layout((0, 0), (0, 6), (1, 0), (1, 5), (2, 0), (3, 0), (4, 0), (4, 4))
    after, drops = consolidate(before, pieces, None, np.zeros((10, 10), np.uint8), group_trials=1)
    assert drops == 1
    assert (after[1].plate, after[3].plate) == (3, 2)


def test_pooled_false_blocker_does_not_consume_group_slot() -> None:
    from plate_packer.groups import _Masks, _options

    pieces = blocks(1, 255)
    masks = _Masks(pieces, pieces, [False] * 2, None)
    options = _options(1, layout((0, 255)), 1, np.zeros((10, 256), np.uint8), masks)
    assert () in options


def test_raft_and_high_band_blockers() -> None:
    from plate_packer.groups import _Masks, _options

    full = blocks(4, 4, 4, 4)
    body = blocks(4, 4, 4, 4)
    body[0][0.0][:, 2:] = 0
    body[3][0.0][:, :2] = 0
    bands = [{0.0: np.full((10, 4), bit, np.uint16)} for bit in [32768, 1, 32768, 32768]]
    masks = _Masks(full, body, [True, False, False, True], bands)
    keep = layout((0, 0), (1, 0), (2, 0))
    border = np.zeros((10, 4), np.uint8)
    options = _options(3, keep, 3, border, masks)
    assert {p.plate for p in options[()]} == {0, 1}
    assert set(options) == {(), (2,)}
    border[:, 0] = 1
    assert not _options(3, keep, 3, border, masks)


@pytest.mark.parametrize("banded", [False, True])
def test_rebuild_rejects_invalid_incoming_plan(
    monkeypatch: pytest.MonkeyPatch, banded: bool
) -> None:
    from collections.abc import Iterator

    from plate_packer import groups

    pieces = blocks(6, 2, 8, 4)
    before = layout((0, 0), (0, 6), (1, 0), (2, 0))

    def invalid(*args: object) -> Iterator[tuple[list[Placement], list[Placement]]]:
        yield [before[0], before[2], Placement(3, 0, 0, 5, 0.0)], [before[1]]

    monkeypatch.setattr(groups, "group_plans", invalid)
    assert consolidate(
        before,
        pieces,
        None,
        np.zeros((10, 10), np.uint8),
        group_trials=1,
        bands=pieces if banded else None,
    ) == (before, 0)


def test_distinct_group_cap() -> None:
    from plate_packer.groups import group_plans

    pieces = blocks(6, 2, 6, 2, 4)
    before = layout((0, 0), (0, 6), (1, 0), (1, 6), (2, 0))
    args = (
        before[:-1],
        before[-1:],
        2,
        np.zeros((10, 10), np.uint8),
        pieces,
        pieces,
        [False] * 5,
        None,
        [60, 20, 60, 20, 40],
    )
    assert len(list(group_plans(*args, limit=1))) == 1
    assert len(list(group_plans(*args, limit=2))) == 2


def test_pair_reinsertion_with_fused_and_strict_high_bands() -> None:
    pieces = blocks(6, 2, 6, 2, 8, 8, 4, 4)
    body = blocks(6, 2, 6, 2, 8, 8, 4, 4)
    for i in [0, 6]:
        body[i][0.0][0, :] = 0
    bands = [{0.0: p[0.0].astype(np.uint16) * 32769} for p in pieces]
    before = layout((0, 0), (0, 6), (1, 0), (1, 6), (2, 0), (3, 0), (4, 0), (4, 4))
    after, drops = consolidate(
        before, body, pieces, np.zeros((10, 10), np.uint8), group_trials=1, bands=bands
    )
    assert drops == 1 and {after[i].plate for i in (1, 3)} == {2, 3}


@pytest.mark.parametrize("banded", [False, True])
def test_one_resident_returns_and_smaller_one_moves_to_last_plate(banded: bool) -> None:
    # The only remaining gap is three columns. Trying the two-column resident
    # first leaves a larger remainder, so both orders matter even on a partial.
    pieces = blocks(6, 2, 5, 3, 7, 4, 5)
    before = layout((0, 0), (0, 6), (1, 0), (1, 5), (2, 0), (3, 0), (3, 4))
    border = np.zeros((10, 10), np.uint8)
    kw = pieces if banded else None
    assert consolidate(before, pieces, None, border, bands=kw) == (before, 0)
    after, drops = consolidate(before, pieces, None, border, bands=kw, group_trials=1)
    assert drops == 0
    assert [p.piece for p in after if p.plate == 3] == [1]
    assert after[3].plate == 2
    assert sorted(p.piece for p in after) == list(range(7))
    for plate in range(4):
        cells = np.zeros_like(border)
        for p in after:
            if p.plate == plate:
                mask = pieces[p.piece][p.angle]
                cells[:, p.col : p.col + mask.shape[1]] += mask
        assert np.max(cells) == 1
    assert consolidate(after, pieces, None, border, bands=kw, group_trials=1) == (after, 0)


def test_partial_winner_beats_higher_fitness_and_reports_new_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import plate_packer.improve as search

    # Two equally valid fine candidates, one leaves fewer pieces but more area.
    pieces = [p[0.0] for p in blocks(4, 2, 2, 1, 1)]
    first = layout((0, 0), (0, 4), (0, 6), (1, 0), (1, 1))
    second = layout((1, 0), (0, 0), (0, 2), (0, 4), (0, 5))
    results = iter([first, second])

    def fake(*args: object, **kwargs: object) -> tuple[list[Placement], int]:
        return next(results), 0

    monkeypatch.setattr(search, "_consolidate", fake)
    res = search.improve(
        pieces,
        (10, 10),
        budget_s=0,
        coarse_res_mm=0.1,
        angle_cap=1,
        consolidate=True,
        group_trials=1,
    )
    assert res.placements == second
    assert res.fitness_final == pytest.approx((0.6**2 + 0.4**2) / 2)


def test_group_rank_uses_fitness_when_final_load_ties() -> None:
    from plate_packer.improve import falkenauer, plate_fills
    from plate_packer.packer import group_rank

    areas = [40, 40, 20, 20, 10]
    even = layout((0, 0), (1, 0), (0, 4), (1, 4), (2, 0))
    uneven = layout((0, 0), (0, 4), (1, 0), (1, 2), (2, 0))
    for placements in (even, uneven):
        numerator = group_rank(placements, areas)[-1]
        assert numerator / (3 * 100**2) == pytest.approx(
            falkenauer(plate_fills(placements, areas, 100))
        )
    assert group_rank(uneven, areas) > group_rank(even, areas)


def test_bad_remainder_pose_cannot_be_committed(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Iterator

    from plate_packer import groups

    pieces = blocks(6, 2, 5, 3, 7, 4, 5)
    before = layout((0, 0), (0, 6), (1, 0), (1, 5), (2, 0), (3, 0), (3, 4))

    def invalid(*args: object) -> Iterator[tuple[list[Placement], list[Placement]]]:
        fixed = [
            before[0],
            before[2],
            before[4],
            Placement(5, 0, 0, 6, 0.0),
            Placement(6, 1, 0, 5, 0.0),
        ]
        yield fixed, [Placement(1, 0, 0, 9, 0.0), Placement(3, 1, 0, 9, 0.0)]

    monkeypatch.setattr(groups, "group_plans", invalid)
    assert consolidate(before, pieces, None, np.zeros((10, 10), np.uint8), group_trials=1) == (
        before,
        0,
    )


def test_second_arrangement_opens_a_contiguous_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    from plate_packer import groups

    pieces = blocks(4, 6)
    before = layout((0, 3), (1, 0))
    border = np.zeros((10, 10), np.uint8)
    # Both anchors hit the same resident. Centering the arrival strands
    # two two-column slivers. Flush left leaves one four-column gap.
    anchors = [Placement(1, 0, 0, 2, 0.0)]

    def options(*args: object) -> dict[tuple[int, ...], list[Placement]]:
        return {(0,): anchors}

    monkeypatch.setattr(groups, "_options", options)
    assert consolidate(before, pieces, None, border, group_trials=1) == (before, 0)
    anchors.append(Placement(1, 0, 0, 0, 0.0))
    after, drops = consolidate(before, pieces, None, border, group_trials=1)
    assert drops == 1
    assert [(p.plate, p.col) for p in after] == [(0, 6), (0, 0)]


def test_arrangements_vary_both_movers_without_spending_group_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from plate_packer import groups

    pieces = blocks(4, 4, 6, 6)
    before = layout((0, 3), (1, 3), (2, 0), (2, 6))

    def options(piece: int, *args: object) -> dict[tuple[int, ...], list[Placement]]:
        plate = piece - 2
        return {(plate,): [Placement(piece, plate, 0, c, 0.0) for c in (0, 0, 1, 2, 3, 4)]}

    monkeypatch.setattr(groups, "_options", options)
    plans = list(
        groups.group_plans(
            before[:2],
            before[2:],
            2,
            np.zeros((10, 12), np.uint8),
            pieces,
            pieces,
            [False] * 4,
            None,
            [40, 40, 60, 60],
            limit=1,
        )
    )
    positions = [tuple(p.col for p in fixed) for fixed, _ in plans]
    assert len(set(positions)) == len(positions) == 4
    assert positions[0] == (0, 0)
    assert all(c > 0 for c in positions[1])


def test_rotated_arrival_frees_a_gap_on_an_offset_coarse_grid() -> None:
    """An off-grid vertical resident can return only beside the rotated arrival."""
    border = np.ones((18, 256), np.uint8)
    border[4:14, 12:22] = 0
    upright = np.ones((10, 4), np.uint8)
    horizontal = np.ones((4, 10), np.uint8)
    pieces = [{0.0: upright}, {0.0: horizontal, 90.0: upright}]
    before = [Placement(0, 0, 4, 15, 0.0), Placement(1, 1, 4, 12, 0.0)]
    # A two-pixel pooling stride rounds the resident out to six columns.
    # The horizontal pose has lower coarse overlap but splits the space.
    assert consolidate(before, pieces, None, border) == (before, 0)
    after, drops = consolidate(before, pieces, None, border, group_trials=1, bands=pieces)
    assert drops == 1 and after[1].angle == 90.0
    occupied = border.copy()
    for p in after:
        assert p.plate == 0 and p.row == 4
        mask = pieces[p.piece][p.angle]
        occupied[p.row : p.row + mask.shape[0], p.col : p.col + mask.shape[1]] += mask
    assert np.max(occupied) == 1
