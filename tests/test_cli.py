"""CLI smoke tests over a tmp tree with synthetic STLs."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import trimesh
from typer.testing import CliRunner

from plate_packer.cli import _read_selection, app
from plate_packer.footprint_io import SCHEMA_VERSION, doc_path, file_sha256

runner = CliRunner()

TEST_CONFIG = """
[printer]
plate_mm = [40.0, 30.0]
build_height_mm = 50.0

[packing]
working_res_mm = 0.1
spacing_mm = 1.0
rotations = 1
"""


def _write_box(path, w=10.0, d=10.0, h=5.0):
    b = trimesh.creation.box(extents=(w, d, h))
    b.apply_translation((w / 2, d / 2, h / 2))
    b.export(path)


def _setup(tmp_path, monkeypatch, boxes=((10, 10, 5), (10, 10, 5))):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "models"
    src.mkdir()
    for i, (w, d, h) in enumerate(boxes):
        _write_box(src / f"box{i}.stl", w, d, h)
    (tmp_path / "config.toml").write_text(TEST_CONFIG, encoding="utf-8")
    return src


@pytest.fixture
def stl_tree(tmp_path):
    root = tmp_path / "models" / "nested"
    root.mkdir(parents=True)
    trimesh.creation.box(extents=(4, 2, 1)).export(root / "brick.stl")
    trimesh.creation.box(extents=(2, 2, 2)).export(tmp_path / "models" / "cube.stl")
    return tmp_path / "models"


@pytest.mark.parametrize("via_config", [True, False])
def test_pack_skips_nested_output_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, via_config: bool
) -> None:
    src = _setup(tmp_path, monkeypatch, boxes=((8, 8, 5),))
    (src / "nested").mkdir()
    nested = src / "nested" / "source.stl"
    _write_box(nested)
    out = src / "plates"
    out.mkdir()
    _write_box(out / "plate_01.stl")
    args = ["pack", str(src), "--budget", "0"]
    if via_config:
        (tmp_path / "config.toml").write_text(
            TEST_CONFIG + '\n[paths]\noutput_dir = "models/plates"\n', encoding="utf-8"
        )
    else:
        args.extend(["--out", "models/plates"])

    seen: list[Path] = []

    def record_input(path: Path) -> str:
        seen.append(path)
        return file_sha256(path)

    monkeypatch.setattr("plate_packer.cli.file_sha256", record_input)
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert seen == [src / "box0.stl", nested]


def test_pack_rejects_output_equal_to_scan_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--out", "models", "--budget", "0"])
    assert result.exit_code == 2
    assert "output directory" in result.output
    assert not (src / "plate_01.stl").exists()


def test_footprints_writes_contract_docs(stl_tree, tmp_path):
    out = tmp_path / "fp"
    result = runner.invoke(app, ["footprints", str(stl_tree), "--footprints-dir", str(out)])
    assert result.exit_code == 0
    sha = file_sha256(stl_tree / "cube.stl")
    doc = json.loads(doc_path(out, sha).read_text(encoding="utf-8"))
    assert doc["schema_version"] == SCHEMA_VERSION
    assert "2 written" in result.output


def test_footprints_skips_cached_unless_forced(stl_tree, tmp_path):
    out = tmp_path / "fp"
    runner.invoke(app, ["footprints", str(stl_tree), "--footprints-dir", str(out)])
    second = runner.invoke(app, ["footprints", str(stl_tree), "--footprints-dir", str(out)])
    assert "2 skipped" in second.output
    forced = runner.invoke(
        app, ["footprints", str(stl_tree), "--footprints-dir", str(out), "--force"]
    )
    assert "2 written" in forced.output


def test_footprints_reports_failures_and_continues(stl_tree, tmp_path):
    bad = stl_tree / "corrupt.stl"
    bad.write_bytes(b"this is not an stl")
    result = runner.invoke(
        app, ["footprints", str(stl_tree), "--footprints-dir", str(tmp_path / "fp")]
    )
    assert result.exit_code == 1
    assert "2 written" in result.output
    assert "1 failed" in result.output
    assert "corrupt.stl" in result.output


def test_footprints_dedupes_overlapping_inputs(stl_tree, tmp_path):
    """When both a directory and a file inside it are passed, dedupe while preserving order."""
    out = tmp_path / "fp"
    # Pass both the directory and one specific file inside it
    cube_file = stl_tree / "cube.stl"
    # Use --force to prevent caching from masking the duplicate
    result = runner.invoke(
        app, ["footprints", str(stl_tree), str(cube_file), "--footprints-dir", str(out), "--force"]
    )
    assert result.exit_code == 0
    # Should only write 2 files (cube and brick), not 3 (cube processed twice + brick)
    assert "2 written" in result.output
    # Verify the exact count to ensure no double-processing
    assert "3 written" not in result.output


def test_footprints_no_files_found_message(tmp_path):
    """When no STL/OBJ files are found, output should say so."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out = tmp_path / "fp"
    result = runner.invoke(app, ["footprints", str(empty_dir), "--footprints-dir", str(out)])
    assert result.exit_code == 0
    assert "no STL/OBJ files found" in result.output


def test_footprints_subcommand_works_without_local_footprints_dir(stl_tree, tmp_path, monkeypatch):
    """Regression: with a single-command typer app, 'footprints' was parsed as a
    path argument and only worked when ./footprints happened to exist locally."""
    workdir = tmp_path / "clean-cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    out = tmp_path / "fp"
    result = runner.invoke(app, ["footprints", str(stl_tree), "--footprints-dir", str(out)])
    assert result.exit_code == 0
    assert "2 written" in result.output


def test_pack_writes_plates_and_report(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "plates" / "plate_01.stl").exists()
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "plate_01.stl" in report
    assert "box0.stl" in report and "box1.stl" in report


def test_pack_verifies_by_default(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src)])
    assert "verify" in result.output.lower()


def test_pack_no_verify_skips(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--no-verify"])
    assert result.exit_code == 0, result.output
    assert "verify" not in result.output.lower()


def test_pack_cli_rejects_invalid_coarse_res(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--coarse-res", "0.04"])
    assert result.exit_code != 0
    assert not isinstance(result.exception, ZeroDivisionError)


def test_pack_too_tall_piece_listed_and_aborts(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch, boxes=((10, 10, 5), (10, 10, 60)))
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 1
    assert "box1.stl" in result.output and "height" in result.output.lower()
    assert not (tmp_path / "plates").exists()


def test_pack_oversized_piece_listed_and_aborts(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch, boxes=((10, 10, 5), (60, 40, 5)))
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 1
    assert "box1.stl" in result.output and "fit" in result.output.lower()


def test_pack_collects_all_errors(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch, boxes=((10, 10, 60), (60, 40, 5)))
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 1
    assert "box0.stl" in result.output and "box1.stl" in result.output


def test_pack_empty_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "models"
    empty.mkdir()
    result = runner.invoke(app, ["pack", str(empty)])
    assert result.exit_code == 0
    assert "no STL/OBJ files found" in result.output


def test_pack_spillover_to_second_plate(tmp_path, monkeypatch):
    # Four 18x18 pieces + 1mm gaps cannot all fit a 40x30 plate.
    src = _setup(tmp_path, monkeypatch, boxes=((18, 18, 5),) * 4)
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "plates" / "plate_02.stl").exists()


@pytest.mark.parametrize(("budget", "enabled"), [("0", "true"), ("0.01", "false")])
def test_inactive_trials_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: str, enabled: str
) -> None:
    src = _setup(tmp_path, monkeypatch)
    with (tmp_path / "config.toml").open("a") as cfg:
        cfg.write(f"ejection_trials = 2\nconsolidate = {enabled}\n")
    result = runner.invoke(app, ["pack", str(src), "--budget", budget])
    assert result.exit_code == 0, result.output
    assert "ejection_trials inactive" in result.stderr
    assert "ejection_trials" not in result.stdout


def test_pack_budget_zero_is_plain_greedy(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "0"])
    assert result.exit_code == 0
    assert "improve:" not in result.output
    assert "improvement:" not in result.output
    assert "restarts" not in result.output


def test_pack_improvement_summary_in_report(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "5", "--seed", "1"])
    assert result.exit_code == 0
    assert "improvement:" in result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "improvement:" in report
    assert "evaluations" in report


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("prefix", ["", "# selection\n"], ids=["path", "comment"])
def test_read_selection_preserves_paths(tmp_path, monkeypatch, encoding, prefix):
    monkeypatch.chdir(tmp_path)
    paths = [Path("first.stl"), Path("second\ufeff.stl")]
    for path in paths:
        path.touch()
    sel = tmp_path / "sel.txt"
    sel.write_text(prefix + "first.stl\nsecond\ufeff.stl\n", encoding=encoding)
    assert _read_selection(sel) == paths


def test_pack_from_file_packs_listed_files(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    sel = tmp_path / "sel.txt"
    sel.write_text("models/box0.stl\nmodels/box1.stl\n", encoding="utf-8")
    result = runner.invoke(app, ["pack", "--from-file", str(sel)])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "box0.stl" in report and "box1.stl" in report


def test_pack_from_file_ignores_blanks_and_comments(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    sel = tmp_path / "sel.txt"
    sel.write_text(
        "# selection\n\nmodels/box0.stl\n   \n# trailing comment\nmodels/box1.stl\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["pack", "--from-file", str(sel)])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "box0.stl" in report and "box1.stl" in report


def test_pack_from_file_unions_with_positional_paths(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    sel = tmp_path / "sel.txt"
    sel.write_text("models/box1.stl\n", encoding="utf-8")
    result = runner.invoke(app, ["pack", "models/box0.stl", "--from-file", str(sel)])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "box0.stl" in report and "box1.stl" in report


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_pack_from_file_missing_entry_errors(tmp_path, monkeypatch, encoding):
    _setup(tmp_path, monkeypatch)
    sel = tmp_path / "sel.txt"
    sel.write_text("models/box0.stl\nmodels/ghost.stl\n", encoding=encoding)
    result = runner.invoke(app, ["pack", "--from-file", str(sel)])
    assert result.exit_code == 2
    assert "ghost.stl" in result.output
    assert "box0.stl" not in result.output


def test_pack_from_file_missing_list_file_errors(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", "--from-file", str(tmp_path / "nope.txt")])
    assert result.exit_code != 0
    assert "nope.txt" in result.output


def test_pack_cli_greedy_uses_shape_aware_angles(tmp_path, monkeypatch):
    # A budget-0 pack still succeeds end-to-end (report written, verify ok) with
    # the shape-aware greedy path.
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "0"])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert "plate(s)" in report


def test_pack_cli_accepts_coarse_res_and_beam_options(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(
        app, ["pack", str(src), "--budget", "1", "--coarse-res", "0.4", "--beam", "2"]
    )
    assert result.exit_code == 0, result.output


def _fused_piece():
    """Solid raft (full outline) + 8 support pillars + a narrower body slab —
    realistic: outer extent matches the raft, body shadow is smaller. Rafts of
    neighbours overlap; nothing hangs off the plate. The pillar forest keeps
    the band-dominance gate accepting the cut (8 rings, dominance 1/8)."""
    pillars = [(-7, -7), (-7, 0), (-7, 7), (0, -7), (0, 7), (7, -7), (7, 0), (7, 7)]
    parts = [trimesh.creation.box(extents=(20, 20, 2))]
    parts[0].apply_translation([0, 0, 1])
    for x, y in pillars:
        p = trimesh.creation.box(extents=(1, 1, 6))
        p.apply_translation([x, y, 5])
        parts.append(p)
    body = trimesh.creation.box(extents=(10, 10, 4))
    body.apply_translation([0, 0, 10])
    parts.append(body)
    return trimesh.util.concatenate(parts)


def _write_pieces(stl_dir, n):
    stl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        _fused_piece().export(str(stl_dir / f"piece_{i}.stl"))


def _cfg(tmp_path, support_aware):
    p = tmp_path / "config.toml"
    p.write_text(
        f"[packing]\nsupport_aware = {'true' if support_aware else 'false'}\n", encoding="utf-8"
    )
    return p


@pytest.mark.parametrize("support_aware", [False, True], ids=["off", "on"])
def test_pack_self_check_passes(tmp_path, support_aware):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(_cfg(tmp_path, support_aware)),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "verify" in result.output
    assert "FAILED" not in result.output
    assert (tmp_path / "out" / "plate_01.stl").exists()


def test_banded_cached_raft_fusion_and_verification(tmp_path: Path) -> None:
    from plate_packer.footprint_io import load_doc

    models = tmp_path / "models"
    _write_pieces(models, 2)
    cfg = _cfg(tmp_path, True)
    with cfg.open("a") as file:
        file.write("z_bands=4\n[printer]\nplate_mm=[39,23]\n")
    fp = tmp_path / "fp"
    args = [
        "pack",
        str(models),
        "--config",
        str(cfg),
        "--footprints-dir",
        str(fp),
        "--out",
        str(tmp_path / "out"),
        "--budget",
        "0",
    ]
    runner = CliRunner()
    first = runner.invoke(app, [*args, "--no-verify"])
    assert first.exit_code == 0, first.output
    assert "skipping exported Z band checks" in first.stderr
    doc = load_doc(fp, file_sha256(models / "piece_0.stl"))
    assert doc.cut_z_mm and doc.cut_z_mm > 0
    # Two 20 mm rafts cannot fit side by side without fusion.
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "2 pieces -> 1 plate(s)" in result.output
    assert "exported Z bands: ok" in result.output


def test_pack_support_aware_stale_detector_version_falls_back_to_full_shadow(tmp_path, monkeypatch):
    """Regression: when a doc is stale (detector_version mismatch) but still has
    an old body_mask, and re-extraction fails, the piece must fall back to the
    full shadow rather than silently packing the stale body mask."""
    import plate_packer.cli as cli_mod
    from plate_packer.footprint import extract_footprints
    from plate_packer.footprint_io import file_sha256, save_doc

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 1)
    piece = next(stl_dir.glob("*.stl"))
    fp = tmp_path / "fp"
    sha = file_sha256(piece)

    # Pre-seed a doc that has_current_doc() considers current (schema_version
    # only) but whose detector_version is stale, with an old body_mask still
    # present -- the exact condition the review finding was about.
    full, body, origin, cut, stats = extract_footprints(cli_mod.load_piece_mesh(piece), 0.05, 4.0)
    save_doc(
        fp,
        sha,
        full,
        origin,
        stats,
        res_mm_per_px=0.05,
        body_mask=body,
        cut_z_mm=cut,
        detector_version=0,  # stale: any value != footprint.DETECTOR_VERSION
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated extraction failure")

    monkeypatch.setattr(cli_mod, "extract_footprints", _boom)

    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(_cfg(tmp_path, True)),
            "--footprints-dir",
            str(fp),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "body-mask extraction failed" in result.output
    assert "using full shadow" in result.output
    assert "verify" in result.output
    assert "FAILED" not in result.output


def test_pack_support_aware_overcap_cached_cut_is_stale(tmp_path, monkeypatch):
    """ADR-015: a cached doc whose cut_z_mm exceeds the active support_cut_cap_mm
    (e.g. cached under the old 5mm default cap) must be treated as stale even at
    the current DETECTOR_VERSION -- otherwise the fusion-zone ceiling is not
    enforced for pre-existing caches. The simulated extraction failure proves
    re-extraction was attempted (and falls back to the full shadow safely)."""
    import plate_packer.cli as cli_mod
    from plate_packer.footprint import DETECTOR_VERSION, extract_footprints
    from plate_packer.footprint_io import file_sha256, save_doc

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 1)
    piece = next(stl_dir.glob("*.stl"))
    fp = tmp_path / "fp"
    sha = file_sha256(piece)
    full, body, origin, _cut, stats = extract_footprints(cli_mod.load_piece_mesh(piece), 0.05, 3.0)
    save_doc(
        fp,
        sha,
        full,
        origin,
        stats,
        res_mm_per_px=0.05,
        body_mask=body,
        cut_z_mm=4.5,  # over the 3.0 cap: legacy cache from the 5mm-cap era
        detector_version=DETECTOR_VERSION,  # current -- version alone says "fresh"
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated extraction failure")

    monkeypatch.setattr(cli_mod, "extract_footprints", _boom)

    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(_cfg(tmp_path, True)),
            "--footprints-dir",
            str(fp),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "body-mask extraction failed" in result.output
    assert "using full shadow" in result.output
    assert "FAILED" not in result.output


def test_pack_support_aware_writes_body_mask(tmp_path):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 1)
    fp = tmp_path / "fp"
    CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(_cfg(tmp_path, True)),
            "--footprints-dir",
            str(fp),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    from plate_packer.footprint import DETECTOR_VERSION
    from plate_packer.footprint_io import file_sha256, load_doc

    doc = load_doc(fp, file_sha256(next(stl_dir.glob("*.stl"))))
    assert doc.body_mask is not None
    assert doc.detector_version == DETECTOR_VERSION
    assert DETECTOR_VERSION == 2  # gate added 2026-08-08: stale v1 body masks must regenerate


def test_pack_threads_nest_alpha_to_improve(tmp_path, monkeypatch):
    """config packing.nest_alpha must reach improve() -- guards the CLI wiring."""
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nsupport_aware = true\nnest_alpha = 0.75\n", encoding="utf-8")
    seen = {}
    real_improve = cli_mod.improve

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_improve(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "improve", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["nest_alpha"] == 0.75


def test_pack_budget0_support_aware_threads_nest_alpha(tmp_path, monkeypatch):
    """budget-0 support-aware path calls pack() directly -- same wiring guard."""
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nsupport_aware = true\nnest_alpha = 0.75\n", encoding="utf-8")
    seen = {}
    real_pack = cli_mod.pack

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "pack", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["nest_alpha"] == 0.75


def test_pack_threads_consolidate_to_improve(tmp_path, monkeypatch):
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nconsolidate = false\n", encoding="utf-8")
    seen = {}
    real_improve = cli_mod.improve

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_improve(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "improve", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["consolidate"] is False


@pytest.mark.parametrize(
    ("toml", "expect_line"),
    [
        pytest.param("[packing]\n", True, id="default-on-line-present"),
        pytest.param("[packing]\nconsolidate = false\n", False, id="off-line-absent"),
    ],
)
def test_pack_consolidation_report_line(tmp_path, toml, expect_line):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml, encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert ("consolidation:" in result.output) is expect_line
    report = (tmp_path / "out" / "report.txt").read_text(encoding="utf-8")
    assert ("consolidation:" in report) is expect_line


def test_pack_budget0_has_no_consolidation_line(tmp_path):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "consolidation:" not in result.output


def test_pack_threads_restart_knobs_to_improve(tmp_path, monkeypatch):
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "[packing]\nrestarts = 1\nstraggler_moves = false\nejection_trials = 2\n", encoding="utf-8"
    )
    seen = {}
    real_improve = cli_mod.improve

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_improve(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "improve", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["restarts"] == 1
    assert seen["ejection_trials"] == 2
    assert seen["straggler_moves"] is False


def test_pack_report_contains_restart_summary(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "1"])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert ", restarts " in report
    assert ", restarts " in result.output


def test_default_hybrid_stops_at_raster_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _setup(tmp_path, monkeypatch, boxes=((18, 18, 5),) * 4)
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == 0, result.output
    assert "geometry target 2 plate(s), target reached" in result.output
    assert (tmp_path / "plates" / "plate_02.stl").exists()


def test_hybrid_skip_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "0"])
    assert result.exit_code == 0, result.output
    assert "Hybrid search skipped (greedy only)" in result.output


@pytest.mark.parametrize(("extra", "expected"), [([], 37.5), (["--hybrid-budget", "11"], 11.0)])
def test_hybrid_budget_starts_after_fine_packing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], expected: float
) -> None:
    from typing import Any

    import plate_packer.cli as cli
    from plate_packer.improve import ImproveResult
    from plate_packer.packer import Placement

    src = _setup(tmp_path, monkeypatch, boxes=((12, 12, 5),) * 2)
    with (tmp_path / "config.toml").open("a") as f:
        print("hybrid_budget_s=37.5", file=f)
    now = 100.0
    deadlines = []

    def slow(*args: Any, **kwargs: Any) -> ImproveResult:
        nonlocal now
        assert kwargs["budget_s"] == 3
        now += 5000
        return ImproveResult([Placement(i, i, 0, 0, 0.0) for i in range(2)], 1, 0, 0.0, 0.0)

    def probe(*args: Any) -> Iterator[tuple[list[Placement], str]]:
        deadlines.append(args[-1])
        return iter(())

    monkeypatch.setattr(cli, "monotonic", lambda: now)
    monkeypatch.setattr(cli, "improve", slow)
    monkeypatch.setattr("plate_packer.hybrid.monotonic", lambda: now)
    monkeypatch.setattr("plate_packer.target.monotonic", lambda: now)
    monkeypatch.setattr("plate_packer.hybrid._proposals", probe)
    result = runner.invoke(app, ["pack", str(src), "--budget", "3", *extra])
    assert result.exit_code == 0, result.output
    assert deadlines == [now + expected]
    assert "no handoff, retained raster layout" in result.output


def test_zero_hybrid_budget_keeps_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _setup(tmp_path, monkeypatch, boxes=((22, 22, 5),) * 2)
    result = runner.invoke(app, ["pack", str(src), "--budget", "0.01", "--hybrid-budget", "0"])
    assert result.exit_code == 0, result.output
    assert "improvement:" in result.output
    assert "Hybrid search skipped (zero hybrid budget)" in result.output


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_cli_rejects_invalid_hybrid_budget(tmp_path: Path, bad: str) -> None:
    result = runner.invoke(app, ["pack", str(tmp_path), "--hybrid-budget", bad])
    assert result.exit_code == 2
    assert "finite" in result.output


@pytest.mark.parametrize("changed", [False, True])
def test_only_preflighted_bytes_inherit_hybrid_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    from typing import Any

    import plate_packer.cli as cli
    from plate_packer.improve import ImproveResult
    from plate_packer.packer import Placement

    src = _setup(tmp_path, monkeypatch)
    baseline = [Placement(i, i, 0, 0, 0.0) for i in range(2)]
    monkeypatch.setattr(cli, "improve", lambda *a, **kw: ImproveResult(baseline, 1, 0, 0.0, 0.0))
    writer = cli.export_plates

    def write(*args: Any, **kwargs: Any) -> list[Path]:
        paths = writer(*args, **kwargs)
        if changed:
            with paths[0].open("r+b") as stream:
                stream.write(b"altered header")
        return paths

    monkeypatch.setattr(cli, "export_plates", write)
    result = runner.invoke(app, ["pack", str(src)])
    assert result.exit_code == int(changed), result.output
    assert (
        "differs from hybrid preflight" if changed else "match hybrid mesh preflight"
    ) in result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert ("FAILED" if changed else "match hybrid mesh preflight") in report


def test_balanced_pack_already_on_one_plate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _setup(tmp_path, monkeypatch)
    (tmp_path / "config.toml").write_text(
        TEST_CONFIG + "hybrid_balance = true\nhybrid_plate_retries = 3\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["pack", str(src), "--budget", "1", "--hybrid-budget", "10"])
    assert result.exit_code == 0, result.output
    assert "2 pieces -> 1 plate(s)" in result.output
    assert "trying 0 plate" not in result.output
    assert "verify plate_01.stl: ok" in result.output
