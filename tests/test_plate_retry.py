"""Check isolated retries on a single unresolved plate."""

import numpy as np

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.fixed_search import plate_retries
from plate_packer.hybrid import _refine_proposal
from plate_packer.mesh_optimize import GroupResult
from plate_packer.packer import Placement


def test_retry_preserves_sparse_resident_ids_and_plate_number() -> None:
    masks = [{0.0: np.ones((3, 3), np.uint8)} for _ in range(6)]
    g = Geometry(masks, masks, masks, np.zeros((3, 6), np.uint8))
    poses = [Placement(i, 2, 0, 0, 0.0) for i in (5, 1)]
    retries = list(plate_retries(g, poses, 1, 4, 2))
    assert retries
    ps, loss = retries[0]
    assert loss == 0
    assert sorted((p.piece, p.plate) for p in ps) == [(1, 2), (5, 2)]
    assert sorted(p.col for p in ps) == [0, 3]
    assert all(p.col == 0 for p in poses)


def test_no_identical_retry_on_full_border() -> None:
    masks = [{0.0: np.ones((3, 3), np.uint8)} for _ in range(2)]
    g = Geometry(masks, masks, masks, np.zeros((3, 3), np.uint8))
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    assert not list(plate_retries(g, ps, 1, 4, 2))


def test_only_stalled_plate_retried_with_original_ids() -> None:
    masks = [{0.0: np.ones((3, 3), np.uint8)} for _ in range(4)]
    g = Geometry(masks, masks, masks, np.zeros((3, 6), np.uint8))
    poses = [Placement(i, i % 2, 0, 0, 0.0) for i in range(4)]
    visited = []

    def refine(ps: list[Placement]) -> GroupResult:
        plate = ps[0].plate
        visited.append(plate)
        if plate == 1:
            ps = [Placement(1, 1, 1, 7, 0.0), Placement(3, 1, 1, 19, 0.0)]
        blocked = plate == 0 and len(visited) == 1
        return GroupResult(ps, ps, None, [], None, has_contact=blocked, clear=not blocked)

    candidate, detail = _refine_proposal(g, poses, PackConfig(hybrid_plate_retries=2), refine)
    assert visited == [0, 1, 0]
    assert [p.col for p in candidate if p.plate == 1] == [7, 19]
    assert sorted(p.col for p in candidate if p.plate == 0) == [0, 12]
    assert "plate 1 retry 1" in detail


def test_off_grid_input_is_not_silently_rounded() -> None:
    masks = [{0.0: np.ones((3, 3), np.uint8)}] * 2
    g = Geometry(masks, masks, masks, np.zeros((3, 6), np.uint8))
    ps = [Placement(i, 0, 0, 1, 0.0) for i in range(2)]

    def stalled(poses: list[Placement]) -> GroupResult:
        return GroupResult(poses, poses, None, [], None, has_contact=True)

    candidate, detail = _refine_proposal(g, ps, PackConfig(hybrid_plate_retries=1), stalled)
    assert not candidate and "off coarse grid" in detail


def test_second_spacing_failure_stops_after_prior_contact() -> None:
    g = Geometry([], [], [], np.zeros((3, 6), np.uint8))
    ps = [Placement(i, i, 0, 0, 0.0) for i in range(3)]
    seen = []

    def stalled(poses: list[Placement]) -> GroupResult:
        seen.append(poses[0].plate)
        return GroupResult(poses, poses, None, [], None, has_contact=len(seen) == 1)

    candidate, detail = _refine_proposal(g, ps, PackConfig(hybrid_plate_retries=1), stalled)
    assert seen == [0, 1] and not candidate and "plate 1 still in contact" in detail
