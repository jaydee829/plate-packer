"""Regression tests for mesh-space measurements of raster conflicts."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from plate_packer.config import PackConfig
from plate_packer.footprint import DETECTOR_VERSION
from plate_packer.footprint_io import file_sha256, save_doc
from plate_packer.mesh_audit import audit_pairs
from plate_packer.packer import Placement


def _piece(tmp_path: Path, name: str, fused: bool) -> Path:
    path = tmp_path / name
    raft = trimesh.creation.box(extents=[4, 2, 0.5]).apply_translation([12, 21, 5.25])
    body = trimesh.creation.box(extents=[1, 1, 2]).apply_translation([10.5, 20.5, 6.5])
    (raft + body).export(path)
    full = np.ones((21, 41), np.uint8)
    mask = np.zeros_like(full)
    mask[:11, :11] = 1
    save_doc(
        tmp_path,
        file_sha256(path),
        full,
        (10, 20),
        dict(z_height_mm=2.5, triangles=24, dropped_nonfinite=0),
        res_mm_per_px=0.1,
        body_mask=mask if fused else full,
        cut_z_mm=0.5 if fused else 0,
        detector_version=DETECTOR_VERSION,
    )
    return path


def test_rotated_fused_bodies_clear_despite_raft_overlap(tmp_path: Path) -> None:
    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(spacing_mm=0.5, support_aware=True)
    # Rotation puts the second body at y=3..4, measured from the full mask origin.
    layout = [Placement(1, 2, 0, 0, 90), Placement(0, 2, 0, 0, 0)]
    (row,) = audit_pairs([path, path], layout, cfg, tmp_path, [(0, 1)])
    assert (row["i"], row["j"], row["plate"]) == (0, 1, 3)
    assert row["fused"] and not row["intersects"]
    assert row["distance_mm"] is None


def test_different_plates_are_not_pairs(tmp_path: Path) -> None:
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 1, 0, 0, 0)]
    with pytest.raises(ValueError, match="plate"):
        audit_pairs([], layout, PackConfig(), tmp_path, [(0, 1)])


def test_mixed_pair_retains_rafts_in_export_coordinates(tmp_path: Path) -> None:
    paths = [_piece(tmp_path, "a.stl", True), _piece(tmp_path, "b.stl", False)]
    cfg = PackConfig(plate_mm=(20, 20), spacing_mm=0.5, support_aware=True)
    layout = [Placement(1, 0, 10, 52, 0), Placement(0, 0, 10, 10, 0)]

    def measure(a: np.ndarray, b: np.ndarray) -> float:
        # Facing raft walls are 0.2 mm apart. A body-only check misses this.
        assert a[:, :, 2].min() == b[:, :, 2].min() == 5
        np.testing.assert_allclose(a.max(axis=(0, 1)), [-4.7, -6.7, 5.5], atol=1e-5)
        return float(b[:, :, 0].min() - a[:, :, 0].max())

    (row,) = audit_pairs(paths, layout, cfg, tmp_path, [(0, 1)], distance=measure)
    assert not row["fused"] and not row["intersects"]
    assert row["distance_mm"] == pytest.approx(0.2, abs=1e-5)


def test_overlapping_fused_bodies_use_only_above_cut_faces(tmp_path: Path) -> None:
    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(spacing_mm=0.5, support_aware=True)
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 0, 1, 1, 0)]

    def measure(a: np.ndarray, b: np.ndarray) -> float:
        assert a[:, :, 2].min() == b[:, :, 2].min() == 5.5
        return 0.0

    (row,) = audit_pairs([path, path], layout, cfg, tmp_path, [(0, 1)], distance=measure)
    assert row["fused"] and row["intersects"] and row["distance_mm"] == 0


@pytest.mark.parametrize("collision", [True, False])
def test_trimesh_distinguishes_contact_from_gap(tmp_path: Path, collision: bool) -> None:
    from unittest.mock import patch

    path = _piece(tmp_path, "a.stl", True)
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 0, 0, 9 if collision else 12, 0)]
    cfg = PackConfig(spacing_mm=0.5, support_aware=True)
    with patch("trimesh.collision.CollisionManager", autospec=True) as factory:
        manager = factory.return_value
        manager.in_collision_other.return_value = collision
        manager.min_distance_other.return_value = 0.2
        (row,) = audit_pairs([path, path], layout, cfg, tmp_path, [(0, 1)])
        assert manager.add_object.call_count == 2
        assert manager.min_distance_other.called != collision
        assert row["intersects"] is collision
        assert row["distance_mm"] == (0 if collision else 0.2)


def test_unavailable_backend_cannot_report_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trimesh.collision, "fcl", None)
    path = _piece(tmp_path, "a.stl", True)
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 0, 0, 1, 0)]
    with pytest.raises(RuntimeError, match="python-fcl"):
        audit_pairs([path, path], layout, PackConfig(), tmp_path, [(0, 1)])


def test_real_backend_when_available(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(spacing_mm=0.5, support_aware=True)
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 0, 0, 12, 0), Placement(2, 0, 1, 9, 0)]
    close, contact = audit_pairs([path] * 3, layout, cfg, tmp_path, [(0, 1), (0, 2)])
    assert close["distance_mm"] == pytest.approx(0.2, abs=1e-5)
    assert contact["intersects"]


def test_bad_face_does_not_poison_raft_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from plate_packer import mesh_audit

    path = _piece(tmp_path, "a.stl", True)
    tris = mesh_audit.read_stl_triangles(path)
    dirty = np.concatenate([tris, np.full((1, 3, 3), np.nan)])
    monkeypatch.setattr(mesh_audit, "read_stl_triangles", lambda _: dirty)
    with pytest.warns(UserWarning, match="1 nonfinite"):
        clean = mesh_audit._surface(path, np.eye(4), 0.5)
    assert len(clean) == 10 and np.isfinite(clean).all()


def test_bounds_only_distinguishes_unknown_from_clear(tmp_path: Path) -> None:
    path = _piece(tmp_path, "a.stl", True)
    poses = [Placement(i, 0, 0, x, 0) for i, x in enumerate((0, 9, 80))]
    unknown, clear = audit_pairs(
        [path] * 3, poses, PackConfig(spacing_mm=0.5), tmp_path, [(0, 1), (0, 2)], bounds_only=True
    )
    assert unknown["intersects"] is None and unknown["distance_mm"] is None
    assert clear["intersects"] is False and clear["distance_mm"] is None


@pytest.mark.parametrize("vertical", [False, True])
def test_refinement_matches_fresh_export_transforms(tmp_path: Path, vertical: bool) -> None:
    pytest.importorskip("fcl")
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_refine import refine

    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(spacing_mm=0.5, support_aware=True)
    layout = [
        Placement(0, 0, 0, 0, 0),
        Placement(1, 0, 9 if vertical else 0, 0 if vertical else 9, 0),
    ]
    masks = [{0.0: np.ones((27, 47), np.uint8)} for _ in layout]
    g = Geometry(masks, masks, masks, np.zeros((45, 47) if vertical else (27, 65), np.uint8))
    shifted, stats = refine([path] * 2, layout, cfg, tmp_path, g, 7)
    assert (shifted[1].row if vertical else shifted[1].col) == 16
    assert stats["pairs_checked"] == 1 and not stats["certified"]
    (row,) = stats["violations"]
    assert row["before_mm"] == 0 and row["after_mm"] == 0.5
    (measured,) = audit_pairs([path] * 2, shifted, cfg, tmp_path, [(0, 1)])
    assert not measured["intersects"] and measured["distance_mm"] is None


def test_reinsert_across_plates_excludes_old_pose(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import reinsert

    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(plate_mm=(6.3, 2.7), spacing_mm=0.5, support_aware=True)
    masks = [{0.0: np.ones((27, 47), np.uint8)} for _ in range(3)]
    g = Geometry(masks, masks, masks, np.zeros((27, 63), np.uint8))
    poses = [Placement(0, 0, 0, 0, 0), Placement(1, 0, 0, 9, 0), Placement(2, 1, 0, 0, 0)]
    # A shift toward the old anchor precludes any seat on plate one.
    trials = reinsert([path] * 3, poses, cfg, tmp_path, g, 0, 1, 0, -2)
    by_plate = {r["plate"]: r["seats"] for r in trials["trials"]}
    assert by_plate[1] == []
    assert (0, 16) in by_plate[2]
    assert poses[1].col == 9 and not trials["certified"]
    with pytest.raises(ValueError, match="border"):
        reinsert([path] * 3, poses, cfg, tmp_path, g, 0, 1, 0, -10)


@pytest.mark.parametrize("native", [False, True])
def test_mesh_witness_agrees_with_millimeter_gap(tmp_path: Path, native: bool) -> None:
    from plate_packer.diagnostics import Geometry
    from plate_packer.footprint_io import load_doc
    from plate_packer.loading import prepare_mask
    from plate_packer.mesh_reinsert import screen

    path = _piece(tmp_path, "offset.stl", True)
    cfg = PackConfig(plate_mm=(10.0, 6.0), spacing_mm=0.5, support_aware=True)
    doc = load_doc(tmp_path, file_sha256(path))
    mask, _ = prepare_mask(doc, 0.5, 0.1)
    masks = [{0.0: mask} for _ in range(2)]
    g = Geometry(masks, masks, masks, np.zeros((60, 100), np.uint8))
    resident = Placement(0, 0, 7, 13, 0)
    close = Placement(1, 0, 7, 25, 0)
    far = Placement(1, 0, 7, 29, 0)
    from plate_packer.mesh_reinsert import _vertices

    points = _vertices(path, Placement(1, 0, 0, 0, 0), cfg, tmp_path, True)
    xy = np.rint(points[:, :2] / cfg.working_res_mm)
    assert (xy >= 0).all() and (xy < mask.shape[::-1]).all()
    costs = screen([path, path], [resident, close], cfg, tmp_path, g, 1, [5.5])
    assert costs[0, 0.0][7, 25] > 0
    assert costs[0, 0.0][7, 29] == 0
    if native:
        pytest.importorskip("fcl")
        for pose, expected in [(close, 0.2), (far, None)]:
            (row,) = audit_pairs([path, path], [resident, pose], cfg, tmp_path, [(0, 1)])
            assert row["distance_mm"] == pytest.approx(expected, abs=1e-5)


def test_chain_audits_stationary_neighbors_and_preserves_input(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import verify_chain

    path = _piece(tmp_path, "a.stl", True)
    cfg = PackConfig(plate_mm=(10.0, 2.7), spacing_mm=0.5, support_aware=True)
    masks = [{0.0: np.ones((27, 47), np.uint8)} for _ in range(3)]
    g = Geometry(masks, masks, masks, np.zeros((27, 100), np.uint8))
    ps = [Placement(i, 0, 0, i * 9, 0.0) for i in range(3)]
    moves = [dict(piece=2, row=0, col=40, angle=0.0)]
    result = verify_chain([path] * 3, ps, cfg, tmp_path, g, moves)
    assert result["pairs_checked"] == 3 and not result["certified"]
    (row,) = result["violations"]
    assert (row["i"], row["j"]) == (0, 1)
    assert ps[2].col == 18
    with pytest.raises(ValueError):
        verify_chain([path] * 3, ps, cfg, tmp_path, g, moves * 2)
    with pytest.raises(ValueError):
        verify_chain([path] * 3, ps, cfg, tmp_path, g, [dict(piece=2, row=0, col=62, angle=0.0)])


def test_paired_seats_clear_each_other_on_replay(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import reinsert_pair, verify_chain

    path = _piece(tmp_path, "pair.stl", True)
    cfg = PackConfig(plate_mm=(7.9, 2.7), spacing_mm=0.5, support_aware=True)
    masks = [{0.0: np.ones((27, 47), np.uint8)} for _ in range(3)]
    g = Geometry(masks, masks, masks, np.zeros((27, 79), np.uint8))
    poses = [Placement(i, 0, 0, x, 0.0) for i, x in enumerate((7, 0, 15))]
    files = [path] * 3
    result = reinsert_pair(files, poses, cfg, tmp_path, g, 1, 2, 0, 0, 9)
    moves = result["moves"]
    assert moves[0]["col"] == 16
    assert {m["piece"] for m in moves} == {0, 1, 2}
    check = verify_chain(files, poses, cfg, tmp_path, g, moves)
    assert check["pairs_checked"] == 3 and not check["violations"]


def test_replay_off_grid_rebuilds_source_frame_without_changing_configured_masks(
    tmp_path: Path,
) -> None:
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_reinsert import apply_moves, with_replay_angles

    path = _piece(tmp_path, "fine.stl", True)
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, support_aware=True)
    border = np.zeros((80, 120), np.uint8)
    full = np.ones((27, 47), np.uint8)
    body = np.zeros_like(full)
    body[:17, :17] = 1
    g = Geometry([{0.0: body}], [{0.0: full}], [{0.0: full}], border)
    poses = [Placement(0, 0, 0, 0, 0.0)]
    moves = [dict(piece=0, row=0, col=0, angle=15.25)]
    with pytest.raises(ValueError, match="configured angle"):
        apply_moves(poses, g, moves)
    fine = with_replay_angles([path], cfg, tmp_path, g, np.array([5.75]), moves)
    assert apply_moves(poses, fine, moves)[0][0].angle == 15.25
    assert set(g.full[0]) == {0.0}
    rotated = fine.full[0][15.25]
    assert rotated.shape[0] > 27 and fine.fused(0)
    assert np.array_equal(rotated != 0, fine.fields[0][15.25] != 0)
    assert fine.fields[0][15.25].max() > 1
    with pytest.raises(ValueError, match="border"):
        apply_moves(poses, fine, [dict(moves[0], row=53)])
    for invalid in (True, float("nan"), float("inf"), "20"):
        with pytest.raises(ValueError):
            with_replay_angles(
                [path], cfg, tmp_path, g, np.array([5.75]), [dict(moves[0], angle=invalid)]
            )
