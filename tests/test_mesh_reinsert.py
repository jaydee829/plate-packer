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


def test_spacing_witnesses_imply_subgap_distances() -> None:
    rng = np.random.default_rng(34)
    for res, gap in [(0.1, 0.5), (0.05, 0.25), (0.1, 1.0), (0.2, 0.5)]:
        hits = 0
        for _ in range(50):
            fixed = rng.uniform([0, 0, 0], [12 * res, 11 * res, gap / 2], (3, 3))
            moving = rng.uniform([0, 0, 0], [4 * res, 3 * res, gap / 2], (2, 3))
            a = _points(fixed, (12, 13), res, 0, gap / 2)
            b = _points(moving, (4, 5), res, 0, gap / 2)
            y, x = np.nonzero(_scores(a, b, res, gap))
            shifts = np.column_stack([x, y, np.zeros_like(x)]) * res
            delta = moving[None, :, None, :] + shifts[:, None, None, :] - fixed
            assert np.all(np.linalg.norm(delta, axis=-1).min(axis=(1, 2)) < gap)
            hits += len(shifts)
        assert hits > 0


def test_chain_requires_exact_configured_rotation(tmp_path: Path) -> None:
    from plate_packer.config import PackConfig
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import verify_chain
    from plate_packer.packer import Placement

    masks = [{49.023352: np.ones((1, 1), np.uint8)}]
    g = Geometry(masks, masks, masks, np.zeros((2, 2), np.uint8))
    ps = [Placement(0, 0, 0, 0, 49.023352)]
    moves = [dict(piece=0, row=1, col=1, angle=49.023352)]
    verify_chain([tmp_path], ps, PackConfig(), tmp_path, g, moves)
    moves[0]["angle"] = 49.02335
    with pytest.raises(ValueError, match="configured angle"):
        verify_chain([tmp_path], ps, PackConfig(), tmp_path, g, moves)


def test_cross_plate_replay_audits_both_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plate_packer.config import PackConfig
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import verify_chain
    from plate_packer.packer import Placement

    masks = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(5)]
    g = Geometry(masks, masks, masks, np.zeros((1, 5), np.uint8))
    ps = [Placement(i, plate, 0, i, 0.0) for i, plate in enumerate((0, 0, 0, 1, 2))]
    seen = []

    def audit(files: list, affected: list, cfg: PackConfig, cache: Path, pairs: list) -> list:
        seen.extend(pairs)
        assert {p.piece for p in affected if p.plate == 1} == {2, 3}
        return []

    monkeypatch.setattr("plate_packer.mesh_reinsert.audit_pairs", audit)
    move = dict(piece=2, plate=2, row=0, col=3, angle=0.0)
    report = verify_chain([tmp_path] * 5, ps, PackConfig(), tmp_path, g, [move])
    assert report["plates"] == [1, 2] and seen == [(0, 1), (2, 3)]
    assert report["fine_hits"] == 1
    for field, value in [
        ("plate", 4),
        ("plate", 0),
        ("piece", True),
        ("angle", False),
        ("col", True),
    ]:
        with pytest.raises(ValueError):
            verify_chain([tmp_path] * 5, ps, PackConfig(), tmp_path, g, [{**move, field: value}])


def test_pair_search_rechecks_relative_motion_and_can_split_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plate_packer import mesh_reinsert as m
    from plate_packer.config import PackConfig
    from plate_packer.mesh_refine import Offset, PairDistances
    from plate_packer.packer import Placement

    def distances(
        files: list[Path], ps: list[Placement], cfg: PackConfig, cache: Path
    ) -> PairDistances:
        def query(i: int, j: int, offsets: list[Offset]) -> list[float]:
            return [abs(ps[i].col + x - ps[j].col) * 0.1 for _, x in offsets]

        return query

    monkeypatch.setattr(m, "_pair_distances", distances)
    left = Placement(1, 0, 3, 10, 90.0)
    right = Placement(2, 0, 3, 11, 0.0)
    cfg = PackConfig(spacing_mm=0.5)
    assert m._match([], cfg, tmp_path, [left], [right]) is None
    far = Placement(2, 0, 3, 15, 0.0)
    assert m._match([], cfg, tmp_path, [left], [right, far]) == (left, far)
    other = Placement(1, 1, 3, 10, 90.0)
    assert m._match([], cfg, tmp_path, [left, other], [right]) == (other, right)


def test_impossible_first_blocker_ends_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plate_packer import mesh_reinsert as m
    from plate_packer.config import PackConfig
    from plate_packer.diagnostics import Geometry
    from plate_packer.packer import Placement

    masks = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(3)]
    g = Geometry(masks, masks, masks, np.zeros((2, 3), np.uint8))
    ps = [Placement(i, 0, 0, i, 0.0) for i in range(3)]

    def screen(
        files: list[Path],
        layout: list[Placement],
        cfg: PackConfig,
        cache: Path,
        g: Geometry,
        piece: int,
        layers: list[float],
    ) -> dict:
        assert piece == 2 and [p.piece for p in layout] == [0, 2]
        assert layout[0].row == 1
        return {(0, 0.0): np.ones((2, 3))}

    monkeypatch.setattr(m, "screen", screen)
    result = m.reinsert_pair([tmp_path] * 3, ps, PackConfig(), tmp_path, g, 2, 1, 0, 1, 0)
    assert result["moves"] == [] and result["trials"] == [
        dict(piece=2, anchors=6, checked=0, seats=0)
    ]
    assert ps[0].row == 0
