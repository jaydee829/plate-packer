"""Exercise coordinated motion, grid snapping and the candidate export gate."""

from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from plate_packer.cli import app
from plate_packer.config import PackConfig
from plate_packer.packer import Placement


def test_off_center_contact_rotation_matches_rigid_motion() -> None:
    from plate_packer.mesh_optimize import tangent, transform

    center = np.array([2.0, -3.0])
    offset = np.array([0.1, 0.2, 2.0])
    pt = np.array([4.0, -2.0, 3.0, 1.0])
    normal = np.array([0.6, 0.8, 0.0])
    world = transform(center, offset) @ pt
    grad = tangent(center, offset, world, normal)
    for axis in np.eye(3):
        delta = transform(center, offset + axis * 1e-5) @ pt - world
        assert grad @ axis == pytest.approx(normal @ delta[:3] / 1e-5, abs=1e-6)


def test_joint_repair_separates_overlapping_boxes(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.mesh_optimize import refine_plate
    from plate_packer.preflight import check_print

    path = tmp_path / "piece.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    poses = [Placement(0, 0, 12, 10, 0.0), Placement(1, 0, 12, 28, 0.0)]
    cfg = PackConfig(plate_mm=(12.0, 8.0), z_bands=2, spacing_mm=0.5)
    params = ([np.ones((27, 27), np.uint8)] * 2, [(-1.3, -1.3)] * 2, [0.0, 0.0])
    files = [path, path]
    moved = refine_plate(files, poses, cfg, *params)
    assert poses[1].col == 28
    assert moved != poses
    assert check_print(files, moved, cfg, *params, np.array([1.0]))["ok"]


def test_refinement_cannot_skip_verification(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["pack", "--mesh-refine", "--no-verify", str(tmp_path)])
    assert result.exit_code and "requires verification" in result.output


def test_infeasible_last_plate_preserves_original(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    src = tmp_path / "models"
    src.mkdir()
    for i in range(2):
        trimesh.creation.box(extents=[6, 6, 3]).apply_translation([0, 0, 1.5]).export(
            src / f"{i}.stl"
        )
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[printer]\nplate_mm=[9.0,9.0]\n[packing]\nz_bands=2\nspacing_mm=0.5\n")
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(src),
            "--config",
            str(cfg),
            "--mesh-refine",
            "--budget",
            "0",
            "--out",
            str(out),
            "--footprints-dir",
            str(tmp_path / "fp"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(list(out.glob("plate_*.stl"))) == 2
    assert "retained" in result.output


def test_last_plate_is_removed_when_export_passes(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.mesh_optimize import consolidate_mesh

    path = tmp_path / "a.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(12.0, 8.0), z_bands=2, spacing_mm=0.5)
    masks = [np.ones((27, 27), np.uint8)] * 2
    poses = [Placement(i, i, 12, 10, 0.0) for i in range(2)]
    moved, report = consolidate_mesh(
        [path, path],
        poses,
        cfg,
        masks,
        [(-1.3, -1.3)] * 2,
        [0.0, 0.0],
        np.array([1.0]),
        masks,
        [m * 3 for m in masks],
        np.zeros((80, 120), np.uint8),
    )
    assert [p.plate for p in moved] == [0, 0], report
    assert report["ok"] and report["pairs_checked"] == 1


def test_open_mesh_stops_publication(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    path = tmp_path / "open.stl"
    mesh = trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1])
    mesh.update_faces(np.arange(11))
    mesh.export(path)
    original = path.read_bytes()
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[packing]\nz_bands=2\nspacing_mm=0.5\n")
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(path),
            "--mesh-refine",
            "--config",
            str(cfg),
            "--budget",
            "0",
            "--out",
            str(out),
            "--footprints-dir",
            str(tmp_path / "fp"),
        ],
    )
    assert result.exit_code and "watertight" in result.output, result.output
    assert path.read_bytes() == original and not list(out.glob("*.stl"))


def test_iterative_escapes_five_degree_limit(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.mesh_optimize import refine_plate
    from plate_packer.preflight import check_print

    path = tmp_path / "bar.stl"
    trimesh.creation.box(extents=[14, 2, 1]).apply_translation([0, 0, 0.5]).export(path)
    # Opposite slopes make the long bars intersect at one end in a narrow tray.
    cfg = PackConfig(plate_mm=(16.0, 9.0), z_bands=2, spacing_mm=0.5)
    poses = [Placement(0, 0, 0, 4, 16.0), Placement(1, 0, 22, 4, 344.0)]
    params = ([np.ones((27, 147), np.uint8)] * 2, [(-7.3, -1.3)] * 2, [0.0, 0.0])
    files = [path, path]
    result = refine_plate(files, poses, cfg, *params, iterative=True)
    assert check_print(files, result, cfg, *params, np.array([0.5]))["ok"]
    assert any(
        abs((a.angle - b.angle + 180) % 360 - 180) > 5 for a, b in zip(result, poses, strict=True)
    )


def test_iterative_keeps_clear_input(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.mesh_optimize import refine_plate

    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=[2, 2, 1]).apply_translation([0, 0, 0.5]).export(path)
    cfg = PackConfig(plate_mm=(12.0, 8.0), z_bands=2, spacing_mm=0.5)
    poses = [Placement(0, 0, 8, 10, 0.0), Placement(1, 0, 8, 35, 0.0)]
    result = refine_plate(
        [path, path],
        poses,
        cfg,
        [np.ones((27, 27), np.uint8)] * 2,
        [(-1.3, -1.3)] * 2,
        [0.0, 0.0],
        iterative=True,
    )
    assert result == poses


def test_iterative_cli_cannot_skip_preflight(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["pack", "--mesh-iterative", "--no-verify", str(tmp_path)])
    assert result.exit_code and "requires verification" in result.output


def test_snapped_transform_tracks_crop_and_angle_wrap(tmp_path: Path) -> None:
    from plate_packer.mesh_optimize import _body, _snap, transform

    file = tmp_path / "part.stl"
    trimesh.creation.box(extents=[4, 2, 1]).apply_translation([0, 0, 0.5]).export(file)
    f = np.ones((27, 47), np.uint8)
    origin = (-2.3, -1.3)
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, z_bands=2)
    p = Placement(0, 0, 2, 5, 359.0)
    b = _body(file, p, cfg, f, origin, 0.0)
    moved, x = _snap([b], [p], cfg, [f], [origin], np.array([[0.173, -0.85, 7.287]]))
    assert moved[0].row == 0 and moved[0].angle == pytest.approx(6.29)
    rebuilt = _body(file, moved[0], cfg, f, origin, 0.0)
    np.testing.assert_allclose(transform(b.center, x[0]) @ b.initial, rebuilt.initial, atol=1e-7)


def test_group_restart_finds_rotated_seat_without_moving_resident() -> None:
    from plate_packer.diagnostics import Geometry
    from plate_packer.mesh_optimize import reseed_group

    # Only the left column can fit the bar. The remaining single pixel must move.
    bar = np.ones((1, 3), np.uint8)
    one = np.ones((1, 1), np.uint8)
    block = np.ones((3, 2), np.uint8)
    block[2, 1] = 0
    variants = [{0.0: bar, 90.0: bar.T}, {0.0: one}, {0.0: block}]
    g = Geometry(variants, variants, variants, np.zeros((3, 3), np.uint8))
    poses = [Placement(2, 1, 0, 1, 0.0), Placement(0, 1, 1, 0, 0.0), Placement(1, 1, 2, 0, 0.0)]
    result = reseed_group(g, poses, [0, 1], 1)
    assert result == [poses[0], Placement(0, 1, 0, 0, 90.0), Placement(1, 1, 2, 2, 0.0)]
    assert poses[1].angle == 0 and len(g.full[0]) == 2
    with pytest.raises(ValueError):
        reseed_group(g, poses, [0, 0], 1)


@pytest.mark.parametrize("fail_export", [False, True])
def test_hybrid_accepts_only_after_mesh_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_export: bool
) -> None:
    from plate_packer.hybrid import consolidate_hybrid

    path = tmp_path / "a.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(12.0, 8.0), z_bands=2, spacing_mm=0.5)
    masks = [np.ones((27, 27), np.uint8)] * 2
    poses = [Placement(i, i, 12, 10, 0.0) for i in range(2)]
    if fail_export:

        def full_disk(*args: object, **kwargs: object) -> None:
            raise OSError("temporary disk full")

        monkeypatch.setattr("plate_packer.preflight.export_plates", full_disk)
    hashes: list[str] = []
    moved, report = consolidate_hybrid(
        [path, path],
        poses,
        cfg,
        masks,
        [(-1.3, -1.3)] * 2,
        [0.0, 0.0],
        np.array([1.0]),
        masks,
        [m * 3 for m in masks],
        np.zeros((80, 120), np.uint8),
        deadline=float("inf"),
        accepted_hashes=hashes,
    )
    if fail_export:
        assert not hashes
        assert moved is poses and "temporary disk full" in report
        return
    assert [p.plate for p in moved] == [0, 0], report
    assert "checked 1 pairs, accepted" in report
    assert len(hashes) == 1 and len(hashes[0]) == 64
