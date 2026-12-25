"""Check geometry as written, including components hidden from surface distance."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from plate_packer.config import PackConfig


def box(size: float, x: float = 0.0) -> np.ndarray:
    return (
        trimesh.creation.box(extents=[size] * 3)
        .apply_translation([x, 0, size / 2])
        .triangles.copy()
    )


def test_detached_shell_inside_neighbor_is_not_clear() -> None:
    from plate_packer.preflight import inspect_part, possible_containment

    cfg = PackConfig()
    outer = inspect_part(box(10), cfg, 0.0)
    small = box(1) + np.array([0, 0, 3])
    inner = inspect_part(np.concatenate([box(2, 20), small]), cfg, 0.0)
    assert possible_containment(inner, outer, False)
    assert not possible_containment(outer, inner, False)
    assert not possible_containment(inspect_part(box(2, 20), cfg, 0.0), outer, False)


def test_invalid_export_is_blocked_even_if_remaining_bounds_fit() -> None:
    from plate_packer.preflight import inspect_part

    tris = box(2)
    tris[0, 0, 2] = np.nan
    part = inspect_part(tris, PackConfig(), 0.0)
    assert part.nonfinite == 1 and not part.watertight and not part.ok
    assert not inspect_part(box(2, 98), PackConfig(), 0.0).ok
    assert not inspect_part(box(2) + np.array([0, 0, 1]), PackConfig(), 0.0).ok
    assert inspect_part(box(2), PackConfig(), 0.0).ok


def test_preflight_round_trips_and_checks_spacing(tmp_path: Path) -> None:
    pytest.importorskip("fcl")
    from plate_packer.packer import Placement
    from plate_packer.preflight import check_print

    path = tmp_path / "a.stl"
    trimesh.creation.box(extents=[2, 2, 2]).apply_translation([0, 0, 1]).export(path)
    cfg = PackConfig(plate_mm=(12.0, 8.0), spacing_mm=0.5, z_bands=2)
    masks = [np.ones((27, 27), np.uint8)] * 2
    poses = [Placement(i, 0, 8, 10 + 40 * i, 0.0) for i in range(2)]
    args = (cfg, masks, [(-1.3, -1.3)] * 2, [0.0, 0.0], np.array([1.0]))
    result = check_print([path, path], poses, *args)
    assert result["ok"] and result["pairs_checked"] == 1
    border = np.zeros((80, 120), np.uint8)
    border[12, 15] = 1
    with pytest.raises(ValueError, match="plate margin"):
        check_print([path, path], poses, *args, border=border)
    assert check_print([path, path], poses[::-1], *args)["ok"]
    poses[1] = Placement(1, 0, 8, 33, 0.0)
    result = check_print([path, path], poses, *args)
    assert not result["ok"] and result["spacing"][0]["gap_mm"] == pytest.approx(0.3, abs=1e-5)
    assert result["bands"]
    asymmetric = [
        Placement(0, 0, 8, 10, 0.0),
        Placement(1, 0, 8, 68, 0.0),
        Placement(2, 1, 8, 10, 0.0),
    ]
    assert check_print(
        [path] * 3,
        [asymmetric[i] for i in (0, 2, 1)],
        cfg,
        [*masks, masks[0]],
        [(-1.3, -1.3)] * 3,
        [0.0] * 3,
        np.array([1.0]),
    )["ok"]
    assert list(tmp_path.iterdir()) == [path]


def test_print_check_requires_chain(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from tools import audit_overlap

    argv = ["audit_overlap.py", "--print-check"]
    for key in ("layout", "trace", "config", "footprints-dir", "out"):
        argv.extend(["--" + key, "unused"])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        audit_overlap.main()
    assert "--print-check requires --verify-chain" in capsys.readouterr().err
