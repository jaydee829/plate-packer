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
