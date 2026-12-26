"""Post-search checks on the exported meshes."""

from pathlib import Path

import numpy as np
import trimesh

from plate_packer.config import PackConfig
from plate_packer.packer import Placement
from plate_packer.preflight import check_print


def test_mesh_acceptance_distinguishes_enclosure_from_overhang(tmp_path: Path) -> None:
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
    assert result["warnings"][0]["open_mesh"]
    assert not run(2.0)["ok"]


def test_only_mutual_raft_fusion_can_ignore_low_contact(tmp_path: Path) -> None:
    raft = trimesh.creation.box(extents=[4, 4, 0.5]).apply_translation([0, 0, 0.25])
    stem = trimesh.creation.box(extents=[0.5, 0.5, 2]).apply_translation([0, 0, 1.5])
    path = tmp_path / "supported.stl"
    (raft + stem).export(path)
    poses = [Placement(i, 0, 10, 10 + 20 * i, 0.0) for i in range(2)]
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, z_bands=2)
    args = ([path, path], poses, cfg, [np.ones((48, 48), np.uint8)] * 2, [(-2.3, -2.3)] * 2)
    assert check_print(*args, [0.5, 0.5], np.array([1.0]), hybrid=True)["ok"]
    strict = check_print(*args, [0.5, 0.0], np.array([1.0]), hybrid=True)
    assert not strict["ok"] and strict["spacing"]


def test_containment_uses_both_raft_cuts_only_for_fused_pairs() -> None:
    from plate_packer.containment import screen_pairs

    shell = trimesh.creation.box(extents=[3, 3, 1.25]).apply_translation([0, 0, 0.625])
    inner = trimesh.creation.box(extents=[0.2, 0.2, 0.2]).apply_translation([0, 0, 0.9])
    foot = trimesh.creation.box(extents=[0.5, 0.5, 0.5]).apply_translation([4, 0, 0.25])
    parts = {0: shell.triangles, 1: (foot + inner).triangles}
    assert not screen_pairs(parts, {0: 1.25, 1: 0.5}, [(0, 1)])
    assert screen_pairs(parts, {0: 1.25, 1: 0.0}, [(0, 1)]) == [[0, 1]]
    parts[0] = trimesh.creation.box(extents=[3, 3, 3]).apply_translation([0, 0, 1.5]).triangles
    parts[1] = (foot + inner.apply_translation([0, 0, 1])).triangles
    assert screen_pairs(parts, {0: 1.25, 1: 0.5}, [(0, 1)]) == [[0, 1]]


def test_unpredicted_shadow_cannot_inherit_mesh_acceptance(tmp_path: Path) -> None:
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, z_bands=2)
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    mask = np.ones((27, 27), np.uint8)
    mask[10:18, 10:18] = 0
    result = check_print(
        [path],
        [Placement(0, 0, 10, 10, 0.0)],
        cfg,
        [mask],
        [(-1.3, -1.3)],
        [0.0],
        np.array([1.0]),
        hybrid=True,
    )
    assert result["shadow"] and not result["ok"]
    assert not result["hashes"]


def test_open_top_can_leak_to_the_exterior() -> None:
    from plate_packer.containment import exterior, probe

    box = trimesh.creation.box(extents=[4, 4, 4])
    center = np.zeros((1, 3))
    assert probe(exterior(box.triangles, 0.2), center).item() == 2
    # Slicer repair could close this opening. Screening cannot predict that repair.
    opened = box.triangles[box.face_normals[:, 2] < 1]
    assert probe(exterior(opened, 0.2), center).item() == 0
