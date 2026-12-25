"""Check mesh witness screening and the reinsertion search."""

from pathlib import Path

import numpy as np
import pytest

from plate_packer.mesh_reinsert import _points, _scores


def test_shifted_vertex_only_rules_out_proven_violations() -> None:
    # The moving vertex rounds up and the resident rounds down.
    fixed = np.array([[0.449, 0.449, 0.249], [0.7, 0.2, 0.55]])
    local = np.array([[0.051, 0.051, 0.0]])
    board = _points(fixed, (7, 9), 0.1, 0.0, 0.25)
    piece = _points(local, (3, 3), 0.1, 0.0, 0.25)
    score = _scores(board, piece, 0.1, 0.5)
    assert score.shape == (5, 7)
    assert score[1, 1] > 0
    assert score[0, 0] == 0
    assert score[1, 6] == 0
    for y, x in zip(*np.nonzero(score), strict=True):
        moved = local[0] + [x * 0.1, y * 0.1, 0]
        assert np.linalg.norm(moved - fixed[0]) < 0.5


def test_coarse_grid_must_not_invent_a_violation() -> None:
    board = np.ones((2, 3), np.uint8)
    piece = np.ones((1, 1), np.uint8)
    assert not _scores(board, piece, 0.4, 0.5).any()


def test_reinsertion_keeps_shifted_piece_and_checks_other_residents() -> None:
    from plate_packer.mesh_refine import Offset
    from plate_packer.mesh_reinsert import _classify

    def query(i: int, j: int, offsets: list[Offset]) -> list[float]:
        assert i == 0
        return [
            [0.0, 0.5, 0.5, 0.5][x] if j == 1 else (0.25 if x == j or x == 3 else 0.5)
            for y, x in offsets
        ]

    assert _classify([(0, x) for x in range(4)], [7, 8, 9], query, 0.5, locked=7) == [
        None,
        [],
        [8],
        None,
    ]


def test_weak_screen_batches_without_losing_anchors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from plate_packer.config import PackConfig
    from plate_packer.mesh_refine import Offset
    from plate_packer.mesh_reinsert import check_anchors
    from plate_packer.packer import Placement

    def query(i: int, j: int, offsets: list[Offset]) -> list[float]:
        assert len(offsets) <= 4096
        return [0.5] * len(offsets)

    monkeypatch.setattr("plate_packer.mesh_reinsert._pair_distances", lambda *args: query)
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    (row,) = check_anchors(
        [], ps, PackConfig(spacing_mm=0.5), tmp_path, 0, 1, {(0, 0.0): np.zeros((65, 65))}
    )
    assert row["checked"] == len(set(row["seats"])) == 65 * 65
