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


def test_no_space_for_displaced_pair_rolls_back() -> None:
    pieces = blocks(6, 2, 6, 2, 4, 4)
    before = layout((0, 0), (0, 6), (1, 0), (1, 6), (2, 0), (2, 4))
    assert consolidate(before, pieces, None, np.zeros((10, 10), np.uint8), group_trials=5) == (
        before,
        0,
    )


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
    with pytest.raises(ValueError, match="collision"):
        consolidate(
            before,
            pieces,
            None,
            np.zeros((10, 10), np.uint8),
            group_trials=1,
            bands=pieces if banded else None,
        )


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
