"""Regression tests for retaining and revisiting competing mesh poses."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from plate_packer import mesh_optimize as opt
from plate_packer.config import PackConfig, load_config
from plate_packer.packer import Placement


def test_mesh_checkpoints_require_explicit_boolean(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    assert not load_config(path).mesh_checkpoints
    path.write_text("[packing]\nmesh_checkpoints = true\n", encoding="utf8")
    assert load_config(path).mesh_checkpoints
    path.write_text("[packing]\nmesh_checkpoints = 1\n", encoding="utf8")
    with pytest.raises(ValueError, match="mesh_checkpoints"):
        load_config(path)


@pytest.mark.parametrize(
    "enabled,escape,incomplete",
    [(False, True, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_revisit_lower_deficit_without_losing_fewer_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, escape: bool, incomplete: bool
) -> None:
    # At 0.1 mm per cell the two surface gaps start at 0.1 and 0.7 mm.
    # A 0.3 mm move of the middle cube gives two 0.4 mm gaps. Only a
    # fresh pass from there can reach the last move in this trajectory.
    path = tmp_path / "cube.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(14.0, 8.0), spacing_mm=0.5, z_bands=2, mesh_checkpoints=enabled)
    masks = [np.ones((27, 27), np.uint8)] * 3
    start = [Placement(i, 0, 10, col, 0.0) for i, col in enumerate([10, 31, 58])]
    restarts = []

    def step(
        bodies: list, cfg: PackConfig, x: np.ndarray, history: list, step: int, **kwargs: object
    ) -> np.ndarray | None:
        if step:
            return None
        move = x.copy()
        if x[1, 0] == pytest.approx(0.3):
            restarts.append(x.copy())
            if not escape:
                return None
            move[0, 0] = -0.2
            move[2, 0] = 0.2
        elif incomplete and kwargs["fine"]:
            move[1, 0] = 0.6
        else:
            move[1, 0] = 0.31
        return move

    if incomplete:
        original = opt._Pair.plane

        def probe(pair: opt._Pair, bodies: list, x: np.ndarray) -> tuple[np.ndarray, float] | None:
            if x[1, 0] > 0.5:
                return None
            return original(pair, bodies, x)

        monkeypatch.setattr(opt._Pair, "plane", probe)
    monkeypatch.setattr(opt, "_step", step)
    result = opt.refine_with_groups(
        [path] * 3,
        start,
        cfg,
        masks,
        [(-1.3, -1.3)] * 3,
        [0.0] * 3,
        masks,
        [m * 3 for m in masks],
        np.zeros((80, 140), np.uint8),
        max_groups=0,
    )
    assert len(restarts) == int(enabled)
    assert result.clear == (enabled and escape)
    if result.clear:
        assert [p.col for p in result.poses] == [8, 34, 60]
        assert result.pair is None and result.deficit_checkpoint is None
    else:
        assert result.poses == start and result.pair == (0, 1)
        if enabled:
            alt = result.deficit_checkpoint
            assert alt is not None
            assert alt.score == pytest.approx((0, 2, 0.2), abs=1e-5)
            assert [p.col for p in alt.poses] == [10, 34, 58]
        else:
            assert result.deficit_checkpoint is None


def test_smaller_total_shortfall_cannot_displace_contact_free_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cube.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(14.0, 8.0), spacing_mm=0.5, z_bands=2, mesh_checkpoints=True)
    masks = [np.ones((27, 27), np.uint8)] * 3
    poses = [Placement(i, 0, 10, col, 0.0) for i, col in enumerate([10, 31, 52])]

    def move(*args: object, **kwargs: object) -> np.ndarray:
        # A 0.1 mm penetration costs less than the two original 0.4 mm
        # shortfalls but must never win either checkpoint.
        return np.array([[0.0, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])

    monkeypatch.setattr(opt, "_step", move)
    result = opt._solve_iterative([path] * 3, poses, cfg, masks, [(-1.3, -1.3)] * 3, [0.0] * 3)
    assert result.poses == poses
    assert result.score == pytest.approx((0, 2, 0.8), abs=1e-5)
    assert result.deficit_checkpoint is None
