"""Regression checks for diagnosing rejected fixed-plate states."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from plate_packer import mesh_audit
from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.feedback import conflicts
from plate_packer.fixed_search import replay_minimum
from plate_packer.packer import Placement


def test_replay_checks_entire_prefix_and_returns_first_minimum() -> None:
    masks = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(2)]
    g = Geometry(masks, masks, masks, np.zeros((1, 1), np.uint8))
    snapshot = replay_minimum(g, [0, 1], 1, 1, 0, [1, 1, 1])
    assert sum(conflicts(g, snapshot, 1).values()) == 1
    with pytest.raises(ValueError, match="sweep 0"):
        replay_minimum(g, [0, 1], 1, 1, 0, [2, 1])


def test_pair_counts_distinguish_coarse_only_and_repeated_band_hits() -> None:
    from plate_packer.overlap_audit import compare_grids

    finefields = [{0.0: np.array([v], np.uint8)} for v in ([1, 0, 3, 0], [0, 1, 3, 0])]
    fines = [{0.0: (a[0.0] != 0).astype(np.uint8)} for a in finefields]
    full = [{0.0: np.ones((1, 2), np.uint8)} for _ in range(2)]
    coarse = Geometry(
        full, full, [{0.0: np.array([[1, 3]], np.uint8)}] * 2, np.zeros((1, 2), np.uint8)
    )
    fine = Geometry(fines, fines, finefields, np.zeros((2, 4), np.uint8))
    ps = [Placement(i, 0, 0, 0, 0.0) for i in range(2)]
    rows = compare_grids(coarse, fine, ps, 2, 2)
    assert [(r["band"], r["coarse"], r["fine"], r["surviving_cells"]) for r in rows] == [
        (1, 2, 1, 1),
        (2, 1, 1, 1),
    ]


def test_local_clearance_checks_border_and_ignores_unrelated_collisions() -> None:
    from plate_packer.overlap_audit import local_clearance

    m = [{0.0: np.ones((1, 1), np.uint8)} for _ in range(4)]
    g = Geometry(m, m, m, np.array([[1, 0, 0, 0]], np.uint8))
    ps = [Placement(i, 0, 0, 1 if i < 2 else 3, 0.0) for i in range(4)]
    assert local_clearance(g, ps, 1, 1) == dict.fromkeys(range(4), 1.0)
    g.border[0, 2] = 1
    assert local_clearance(g, ps, 1, 1) == dict.fromkeys(range(4))


@pytest.fixture
def audit_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict, list[str], Path, Path]:
    from runpy import run_path

    import trimesh

    from plate_packer.footprint import extract_footprint
    from plate_packer.footprint_io import file_sha256, save_doc

    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    audit = run_path(str(tools / "audit_overlap.py"))
    path = tmp_path / "box.stl"
    mesh = trimesh.creation.box(extents=(2.0, 1.0, 8.0))
    mesh.apply_translation([0, 0, 4])
    mesh.export(path)
    save_doc(tmp_path, file_sha256(path), *extract_footprint(mesh, 0.05))
    # A real trace must reject a grid change even for a short score history.
    from plate_packer.fixed_search import search

    files = [path, path]
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[packing]\nz_bands=4\nspacing_mm=0.5\n[printer]\nplate_mm=[3.2,2.0]\n")
    cfg = audit["load_config"](cfg_path)
    cuts = audit["_job_cuts"](files, 4)
    _, coarse, _ = audit["_prepare"](files, cfg, tmp_path, cuts, 0.5)
    _, history = search(coarse, [0, 1], 1, 4, 0, 0)
    assert history[0] > 0
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps([dict(file=str(path), placement=dict(piece=i)) for i in range(2)]))
    trace = tmp_path / "trace.json"
    report = tmp_path / "report.json"
    data = dict(
        files=[path.name] * 2,
        spacing_mm=0.5,
        angle_spacing_mm=0.5,
        seed=0,
        target=1,
        cuts_mm=cuts.tolist(),
        radius_px=3,
        working_res_mm=0.1,
        coarse_res_mm=0.4,
        halving=[dict(order=[0, 1], overlap=history)],
    )
    trace.write_text(json.dumps(data))
    argv = [
        "audit",
        "--config",
        str(cfg_path),
        "--layout",
        str(layout),
        "--trace",
        str(trace),
        "--footprints-dir",
        str(tmp_path),
        "--out",
        str(report),
    ]
    return audit, argv, report, trace


def test_finer_bands_and_unpadded_diagnostic_use_same_canvas(
    audit_job: tuple[dict, list[str], Path, Path], tmp_path: Path
) -> None:
    audit, _, _, _ = audit_job
    path = tmp_path / "box.stl"
    cfg = PackConfig(z_bands=4, plate_mm=(10.0, 10.0), spacing_mm=0.5)
    fine, _, _ = audit["_prepare"]([path], cfg, tmp_path, np.array([2.0, 4.0, 6.0]), 0.5)
    ps = [Placement(0, 0, 0, 0, 90.0)]
    refined, raw = audit["_refine"]([path], cfg, fine, ps, tmp_path)
    padded = refined.fields[0][90.0]
    unpadded = raw.fields[0][90.0]
    assert padded.shape == unpadded.shape
    assert int(unpadded.max()) == 65535
    assert not (unpadded & ~padded).any()
    assert np.count_nonzero(unpadded) < np.count_nonzero(padded)
    np.testing.assert_allclose(np.argwhere(padded).mean(axis=0), np.argwhere(unpadded).mean(axis=0))


def test_replay_rejects_grid_change(
    audit_job: tuple[dict, list[str], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    audit, argv, report, trace = audit_job
    data = json.loads(trace.read_text())
    history = data["halving"][0]["overlap"]
    monkeypatch.setattr(sys, "argv", argv)
    audit["main"]()
    result = json.loads(report.read_text())
    assert sum(r["coarse"] for r in result["pairs"]) == history[0]
    assert result["refined"]
    assert all(r["original_band"] == (r["band"] - 1) // 4 + 1 for r in result["refined"])
    data["working_res_mm"] = 0.2
    trace.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        audit["main"]()


def test_joint_audit_measures_unique_pairs_before_and_after(
    audit_job: tuple[dict, list[str], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    audit, argv, report, _ = audit_job
    monkeypatch.setattr(sys, "argv", [*argv, "--displace-rounds", "1", "--mesh-audit"])
    monkeypatch.setattr(mesh_audit, "_mesh_distance", lambda a, b: 0.0)
    audit["main"]()
    trial = json.loads(report.read_text())
    assert trial["displacement"][0]["overlap"] == sum(r["fine"] for r in trial["pairs"])
    assert trial["displacement"][-1]["overlap"] == sum(r["fine"] for r in trial["remaining"])
    assert not trial["displacement"][-1]["valid"]
    assert trial["mesh_before"] == trial["mesh_after"]
    (row,) = trial["mesh_before"]
    assert (row["i"], row["j"], row["intersects"]) == (0, 1, True)


def test_mesh_refinement_remains_diagnostic(
    audit_job: tuple[dict, list[str], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fcl")
    audit, argv, report, _ = audit_job
    monkeypatch.setattr(sys, "argv", [*argv, "--mesh-step-px", "2", "1", "--escape-radius-px", "3"])
    audit["main"]()
    result = json.loads(report.read_text())
    scan = result["contact_scan"]
    assert scan["radius_px"] == 3 and not scan["certified"]
    assert len(scan["pairs"]) == 1
    assert scan["pairs"][0]["clear_mm"] is None
    trials = result["mesh_refinement"]
    assert [row["step_px"] for row in trials] == [2, 1]
    trial = trials[-1]
    assert not trial["certified"]
    assert trial["pairs_checked"] == 1
    assert trial["fine_hits"] > 0
    assert trial["violations"][0]["after_mm"] == 0


def test_mesh_reinsert_keeps_a_failed_chain_diagnostic(
    audit_job: tuple[dict, list[str], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fcl")
    audit, argv, report, _ = audit_job
    monkeypatch.setattr(
        sys, "argv", [*argv, "--mesh-step-px", "1", "--reinsert", "0", "1", "0", "0"]
    )
    audit["main"]()
    result = json.loads(report.read_text())["reinsertion"]
    assert not result["certified"] and result["trials"]
    assert not any(r["seats"] for r in result["trials"])
