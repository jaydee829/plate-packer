"""Automatic group selection from a stalled mesh pair."""

from pathlib import Path

import numpy as np
import pytest

from plate_packer.diagnostics import Geometry
from plate_packer.mesh_groups import select_group
from plate_packer.packer import Placement


@pytest.mark.parametrize("reverse", [False, True])
def test_follow_blockers_away_from_contact(reverse: bool) -> None:
    # A wall prevents the right endpoint moving. The leftward escape
    # displaces a column of neighbors, not the clear resident across the gap.
    bar = np.ones((30, 5), np.uint8)
    variants = [{0.0: bar} for _ in range(6)]
    g = Geometry(variants, variants, variants, np.zeros((30, 40), np.uint8))
    poses = [Placement(i, 2, 0, col, 0.0) for i, col in enumerate([0, 26, 31, 35, 16, 21])]
    if reverse:
        poses.reverse()
    assert select_group(g, poses, (3, 2) if reverse else (2, 3), 1) == [1, 2, 5, 4]


def test_group_excludes_raft_only_neighbor() -> None:
    bar = np.ones((30, 6), np.uint8)
    full = [{0.0: bar} for _ in range(3)]
    bodies = [{0.0: bar.copy()} for _ in range(3)]
    bodies[0][0.0][:, 2:] = 0
    bodies[1][0.0][:, :2] = 0
    g = Geometry(bodies, full, full, np.zeros((30, 30), np.uint8))
    poses = [Placement(i, 0, 0, col, 0.0) for i, col in enumerate([14, 20, 24])]
    assert set(select_group(g, poses, (1, 2), 1)) == {1, 2}


def test_reject_cross_plate_pair() -> None:
    masks = [{0.0: np.ones((2, 2), np.uint8)}] * 2
    g = Geometry(masks, masks, masks, np.zeros((20, 20), np.uint8))
    with pytest.raises(ValueError):
        select_group(g, [Placement(i, i, 0, 0, 0.0) for i in (0, 1)], (0, 1), 1)


@pytest.mark.parametrize("retry_clear", [False, True])
def test_stalled_pass_retries_once_and_keeps_better_result(
    monkeypatch: pytest.MonkeyPatch, retry_clear: bool
) -> None:
    from plate_packer import mesh_optimize as opt
    from plate_packer.config import PackConfig

    poses = [Placement(i, 1, 0, col, 0.0) for i, col in enumerate([0, 26, 31, 35, 16, 21])]
    bar = np.ones((30, 5), np.uint8)
    cfg = PackConfig(plate_mm=(4.0, 3.0), spacing_mm=0.5, z_bands=2)
    calls = []

    def solve(*args: object) -> opt._Trial:
        calls.append(args)
        if len(calls) == 1:
            return opt._Trial(poses, (1, 1, 0.5), (2, 3))
        return opt._Trial(poses[::-1], (0, 0, 0.0) if retry_clear else (1, 2, 1.0), None)

    monkeypatch.setattr(opt, "_solve_iterative", solve)
    result = opt.refine_with_groups(
        [], poses, cfg, [bar] * 6, [], [], [bar] * 6, [bar] * 6, np.zeros((30, 40), np.uint8)
    )
    assert len(calls) == 2 and result.group == [1, 2, 5, 4]
    assert result.poses == (poses[::-1] if retry_clear else poses)


def test_deep_contact_without_distance_witness_can_still_restart(tmp_path: Path) -> None:
    import trimesh

    from plate_packer.config import PackConfig
    from plate_packer.mesh_optimize import refine_with_groups
    from plate_packer.preflight import check_print

    pytest.importorskip("fcl")

    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=[12, 12, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(32.0, 16.0), spacing_mm=0.5, z_bands=2)
    # Even the longest separation probe cannot clear this coincident pair.
    poses = [Placement(i, 0, 10, 50, 0.0) for i in range(2)]
    masks = [np.ones((127, 127), np.uint8)] * 2
    files = [path, path]
    params = (cfg, masks, [(-6.3, -6.3)] * 2, [0.0, 0.0])
    result = refine_with_groups(
        files, poses, *params, masks, [m * 3 for m in masks], np.zeros((160, 320), np.uint8)
    )
    assert result.clear and result.pair is None
    assert result.first_pair == (0, 1) and set(result.group) == {0, 1}
    assert check_print(files, result.poses, *params, np.array([1.0]))["ok"]


def test_first_crossing_handoff(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from tools.audit_overlap import _handoff_prefix

    history = [1733, 1475, 1610, 1199]
    assert _handoff_prefix(history, 1500) == [1733, 1475]
    assert _handoff_prefix(history, 1800) == [1733]
    with pytest.raises(ValueError, match="never reached"):
        _handoff_prefix(history, 1000)


def test_replay_round_trip_audits_all_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import trimesh

    from plate_packer.config import PackConfig
    from plate_packer.footprint_io import file_sha256, save_doc

    pytest.importorskip("fcl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from tools.audit_overlap import _group_audit

    path = tmp_path / "bar.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([1, 1, 1]).export(path)
    save_doc(
        tmp_path,
        file_sha256(path),
        np.ones((21, 21), np.uint8),
        (0, 0),
        dict(z_height_mm=2.0, triangles=12, dropped_nonfinite=0),
        res_mm_per_px=0.1,
    )
    cfg = PackConfig(plate_mm=(15.0, 8.0), z_bands=2, spacing_mm=0.5, support_aware=False)
    poses = [Placement(i, 0, 5, x, 0.0) for i, x in enumerate([10, 29, 98])]
    report = _group_audit(
        [path] * 3, poses, cfg, tmp_path, np.array([1.0]), np.zeros((80, 150), np.uint8)
    )
    assert report["pairs_checked"] == 3 and not report["violations"]
    assert report["plates"][0]["group"] == []
    json.dumps(report)
