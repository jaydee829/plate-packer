"""Exercise the offline rotation comparison without a licensed Tome mesh."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.feedback import repair
from plate_packer.packer import Placement


def test_rotation_requires_joint_and_reaches_both_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"
    main = run_path(str(tool))["main"]
    config = tmp_path / "config.toml"
    config.write_text("[packing]\nz_bands=2\ncoarse_res_mm=0.1\n", encoding="utf-8")
    ps = [Placement(i, i, 0, 0, 0.0) for i in range(2)]
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps([dict(file="toy.stl", placement=asdict(p)) for p in ps]))
    out = tmp_path / "result.json"
    args = [
        str(tool),
        "--layout",
        str(layout),
        "--config",
        str(config),
        "--footprints-dir",
        str(tmp_path),
        "--out",
        str(out),
        "--plates",
        "1",
        "--feedback-steps",
        "10",
        "--joint-rotate",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert "--joint-rotate requires --joint" in capsys.readouterr().err
    assert not out.exists()

    # One upper-band conflict at zero degrees. Turning either piece alone
    # adds a lower collision, but opposing quarter turns clear both bands.
    a = np.array([[0, 0, 2], [2, 2, 1], [2, 2, 0]], np.uint8)
    b = np.array([[0, 1, 0], [2, 0, 0], [0, 1, 2]], np.uint8)
    fields = [{0.0: a, 90.0: np.rot90(a)}, {0.0: b, 270.0: np.rot90(b, -1)}]
    masks = [{angle: (m != 0).astype(np.uint8) for angle, m in v.items()} for v in fields]
    g = Geometry(masks, masks, fields, np.zeros((3, 3), np.uint8))
    with pytest.raises(ValueError, match="requires joint"):
        repair(g, ps, 2, steps=10, seed=0, rotate=True)
    assert repair(g, ps, 2, steps=10, seed=0, joint=True)[0] == ps
    monkeypatch.setitem(main.__globals__, "_job_cuts", lambda *_: np.array([1.0]))
    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (g, g, 1))
    args.append("--joint")
    main()
    result = json.loads(out.read_text())
    for label in ("adaptive", "fixed", "adaptive_reverse", "fixed_reverse"):
        assert result[label]["rotate"] and result[label]["fine_valid"]
        assert result[label]["sizes"] == [2]
        assert [p["angle"] for p in result[label]["layout"]] == [90.0, 270.0]
        assert any(
            sorted(h.get("joint", {}).get("rotated", [])) == [0, 1]
            for h in result[label]["history"]
        )

    args.extend(["--spacing-mm", "0.5"])

    def prepare(*params: object) -> tuple[Geometry, Geometry, int]:
        assert isinstance(params[1], PackConfig) and params[1].spacing_mm == 0.5
        assert params[4] == 1.0
        return g, g, 1

    monkeypatch.setitem(main.__globals__, "_prepare", prepare)
    main()
    report = json.loads(out.read_text())
    assert report["spacing_mm"] == 0.5
    assert report["spacing_reduced"] and report["adaptive"]["replay_spacing_mm"] == 0.5
    assert report["radius_px"] == 3
    assert report["bands"][0]["mandatory_px"] == 3
    assert report["probes"][0]["joint"] == 0
    # A fresh packing must disregard the saved anchors, which may have
    # become invalid when the candidate angles are recomputed.
    args.remove("--joint-rotate")
    args.remove("--joint")
    args.remove("--feedback-steps")
    args.remove("10")
    args.append("--fresh")
    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (g, g, 1))
    main()
    fresh = json.loads(out.read_text())
    assert fresh["angle_spacing_mm"] == 0.5
    assert len(fresh["fresh"]) == 8
    assert all(sum(row["sizes"]) == 2 for row in fresh["fresh"])
    args.remove("--fresh")
    args.extend(["--fixed-sweeps", "2"])
    main()
    runs = json.loads(out.read_text())["fixed_search"]
    assert sorted(row["order"][0] for row in runs) == [0, 1]
    assert all(row["layout"] is None and not row["fine_valid"] for row in runs)

    def squares(size: int) -> Geometry:
        variants = [{0.0: np.ones((size, size), np.uint8)} for _ in ps]
        return Geometry(variants, variants, variants, np.zeros((size, 2 * size), np.uint8))

    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (squares(2), squares(1), 2))
    args.extend(["--first", "1"])
    main()
    runs = json.loads(out.read_text())["fixed_search"]
    assert len(runs) == 1 and runs[0]["fine_valid"]
    assert [(p["piece"], p["col"]) for p in runs[0]["layout"]] == [(0, 2), (1, 0)]

    del args[-2:]
    from plate_packer import fixed_search

    def reject(*args: object) -> None:
        raise ValueError("invalid coarse pose")

    monkeypatch.setattr(fixed_search, "validate_layout", reject)

    main()
    runs = json.loads(out.read_text())["fixed_search"]
    assert len(runs) == 2 and all("invalid coarse pose" in r["replay_error"] for r in runs)


def test_spacing_rebuilds_rasters_but_preserves_original_angle_candidates(tmp_path: Path) -> None:
    import trimesh

    from plate_packer.footprint import extract_footprint
    from plate_packer.footprint_io import file_sha256, save_doc

    path = tmp_path / "box.stl"
    mesh = trimesh.creation.box(extents=[3.0, 1.5, 2.0])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(12), [0, 0, 1]))
    mesh.apply_translation([0, 0, 1])
    mesh.export(path)
    mask, origin, stats = extract_footprint(mesh, 0.05)
    save_doc(tmp_path, file_sha256(path), mask, origin, stats)
    prepare = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"))[
        "_prepare"
    ]

    def geometry(spacing: float, angles: float) -> Geometry:
        cfg = PackConfig(plate_mm=(10.0, 10.0), angle_cap=4, z_bands=2, spacing_mm=spacing)
        return prepare([path], cfg, tmp_path, np.array([1.0]), angles)[0]

    original = geometry(1.0, 1.0)
    matched = geometry(0.5, 1.0)
    fresh = geometry(0.5, 0.5)
    assert list(matched.full[0]) == list(original.full[0])
    assert list(matched.full[0]) != list(fresh.full[0])
    assert matched.full[0][0.0].sum() < original.full[0][0.0].sum()
    np.testing.assert_array_equal(matched.fields[0][0.0], fresh.fields[0][0.0])


def test_halving_requires_three_pieces_and_replays_survivors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"
    main = run_path(str(tool))["main"]
    config = tmp_path / "config.toml"
    config.write_text("[packing]\nz_bands=2\n")
    layout = tmp_path / "layout.json"
    out = tmp_path / "out.json"
    args = [
        str(tool),
        "--config",
        str(config),
        "--layout",
        str(layout),
        "--out",
        str(out),
        "--footprints-dir",
        str(tmp_path),
        "--plates",
        "1",
        "--halving",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", args)
    rows = [dict(file="toy.stl", placement=asdict(Placement(i, i, 0, 0, 0.0))) for i in range(3)]
    layout.write_text(json.dumps(rows[:2]))
    with pytest.raises(SystemExit):
        main()
    assert "halving needs at least three pieces" in capsys.readouterr().err

    def three(size: int) -> Geometry:
        variants = [{0.0: np.ones((size, size), np.uint8)} for _ in range(3)]
        return Geometry(variants, variants, variants, np.zeros((size, 3 * size), np.uint8))

    monkeypatch.setitem(main.__globals__, "_job_cuts", lambda *_: np.array([1.0]))
    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (three(2), three(1), 2))
    layout.write_text(json.dumps(rows))
    main()
    trials = json.loads(out.read_text())["halving"]
    assert len(trials) == 6 and all(t["fine_valid"] for t in trials)
    assert sorted(p["col"] for p in trials[0]["layout"]) == [0, 2, 4]
