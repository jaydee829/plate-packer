"""Post-search checks on the exported meshes."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from plate_packer.config import PackConfig
from plate_packer.packer import Placement
from plate_packer.preflight import check_print


def test_mesh_acceptance_distinguishes_enclosure_from_overhang(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    cfg = PackConfig(plate_mm=(16.0, 16.0), spacing_mm=0.5, z_bands=2)
    outer = tmp_path / "outer.stl"
    inner = tmp_path / "inner.stl"
    shell = trimesh.creation.box(extents=[6, 6, 6]).apply_translation([0, 0, 3])
    floating = trimesh.creation.box(extents=[1, 1, 1]).apply_translation([0, 0, 3])
    foot = trimesh.creation.box(extents=[1, 1, 1]).apply_translation([5, 0, 0.5])
    (foot + floating).export(inner)
    poses = [Placement(i, 0, 10, 10, 0.0) for i in range(2)]
    args = (
        [outer, inner],
        poses,
        cfg,
        [np.ones((140, 140), np.uint8)] * 2,
        [(-7.0, -7.0)] * 2,
        [0.0, 0.0],
        np.array([5.0]),
    )
    shell.export(outer)
    enclosed = check_print(*args, hybrid=True)
    assert not enclosed["spacing"] and enclosed["containment"] and not enclosed["ok"]
    # Open underside with a roof and two legs leaves a clear path to the exterior.
    roof = trimesh.creation.box(extents=[6, 6, 1]).apply_translation([0, 0, 5.5])
    leg = trimesh.creation.box(extents=[1, 1, 5]).apply_translation([0, 0, 2.5])
    (
        roof + leg.copy().apply_translation([2, 0, 0]) + leg.copy().apply_translation([-2, 0, 0])
    ).export(outer)
    assert not check_print(*args)["ok"]
    result = check_print(*args, hybrid=True)
    assert result["ok"] and result["bands"] and len(result["hashes"]) == 1
    poses[1] = Placement(1, 0, 10, 20, 0.0)
    result = check_print(*args, hybrid=True)
    assert not result["ok"] and result["spacing"]


def test_source_defects_are_reported_but_bounds_still_block(tmp_path: Path) -> None:
    path = tmp_path / "open.stl"
    mesh = trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1])
    mesh.vertices[0, 0] = np.nan
    path.write_bytes(mesh.export(file_type="stl"))
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, z_bands=2)

    def run(origin: float) -> dict:
        return check_print(
            [path],
            [Placement(0, 0, 8, 10, 0.0)],
            cfg,
            [np.ones((27, 27), np.uint8)],
            [(origin, -1.3)],
            [0.0],
            np.array([1.0]),
            hybrid=True,
        )

    result = run(-1.3)
    assert result["ok"] and result["warnings"][0]["nonfinite"] > 0
    assert not run(2.0)["ok"]
