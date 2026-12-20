"""Height-resolved nesting and preservation of full-shadow constraints."""

from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np
import pytest
import trimesh
from rich.text import Text
from typer.testing import CliRunner

from plate_packer.cli import app
from plate_packer.config import PackConfig, load_config
from plate_packer.packer import Placement, consolidate, pack, rotate_mask


def test_arbitrary_angle_uses_identical_sampling_grid_for_every_band() -> None:
    from plate_packer.packer import rotate_bands

    rng = np.random.default_rng(23)
    for _ in range(30):
        field = rng.integers(0, 3, (300, 460), dtype=np.uint8)
        field[:, :5] = 0
        angle = float(rng.uniform(0, 360))
        full, affine = rotate_mask((field != 0).astype(np.uint8), angle)
        fine, _ = rotate_bands(field, angle, affine, full, 4)
        np.testing.assert_array_equal(fine != 0, full)


def test_band_rotation_preserves_aligned_bits_and_coarse_union() -> None:
    from plate_packer.packer import rotate_bands

    field = np.zeros((7, 9), np.uint16)
    field[1:6, 2:5] = 1
    field[1:6, 5:7] = 32768
    for angle in [0.0, 90.0, 37.5]:
        full, affine = rotate_mask((field != 0).astype(np.uint8), angle)
        fine, coarse = rotate_bands(field, angle, affine, full, 3)
        assert np.array_equal(fine != 0, full)
        assert (fine & 32768).any()
        for r, c in np.ndindex(coarse.shape):
            block = fine[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
            assert coarse[r, c] == reduce(or_, map(int, block.ravel()))


def test_band_legality_in_pack_and_consolidate() -> None:
    full = np.ones((3, 4), np.uint8)
    variants = [{0.0: full} for _ in range(3)]
    fields = [{0.0: full * b} for b in [1, 2, 2]]
    border = np.zeros_like(full)
    result = pack([full] * 3, full.shape, prerotated=variants, boundary=variants, bands=fields)
    assert [p.plate for p in result] == [0, 0, 1]
    start = [Placement(i, i, 0, 0, 0.0) for i in range(3)]
    out, drops = consolidate(start, variants, variants, border, bands=fields)
    assert drops == 1
    assert [p.plate for p in out] == [0, 1, 0]


def test_strict_neighbor_never_inherits_raft_fusion() -> None:
    from plate_packer.bands import BandPlate

    full = np.ones((1, 3), np.uint8)
    body = np.array([[1, 0, 0]], np.uint8)
    state = BandPlate(full.shape, full.dtype)
    state.add(full, body, True, 0, 0)
    assert state.legal(full, body[:, ::-1], True).item()
    assert not state.legal(full, full, False).item()
    assert state.legal(full * 2, full, False).item()
    with pytest.raises(ValueError, match="collision"):
        state.add(full, full, False, 0, 0)


@pytest.mark.parametrize("bad", ["true", "0", "-1", "17", "2.5"])
def test_band_count_is_bounded(tmp_path: Path, bad: str) -> None:
    assert PackConfig().z_bands == 1
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[packing]\nz_bands={bad}\n")
    with pytest.raises(ValueError, match="z_bands"):
        load_config(cfg)


@pytest.mark.parametrize("budget", ["0", "0.01"])
@pytest.mark.parametrize("bands, expected", [(1, 2), (4, 1)])
def test_canopy_over_short_block(tmp_path: Path, budget: str, bands: int, expected: int) -> None:
    """Two pieces on the bed, a tall L with room beneath its horizontal arm."""
    stem = trimesh.creation.box([2, 6, 10])
    stem.apply_translation([1, 3, 5])
    arm = trimesh.creation.box([10, 6, 2])
    arm.apply_translation([5, 3, 9])
    block = trimesh.creation.box([5, 6, 2])
    block.apply_translation([2.5, 3, 1])
    models = tmp_path / "models"
    models.mkdir()
    (stem + arm).export(models / "canopy.stl")
    block.export(models / "block.stl")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"[printer]\nplate_mm=[12,8]\n[packing]\nspacing_mm=0.6\nz_bands={bands}\n")
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(models),
            "--config",
            str(cfg),
            "--budget",
            budget,
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output or str(result.exception)
    assert f"2 pieces -> {expected} plate(s)" in result.output
    assert "verify plate_01.stl: ok" in result.output
    if bands > 1:
        assert "Z bands: 4" in result.output
        assert "exported Z bands: ok" in result.output


def _pack_pair(tmp_path: Path, offset: float = 0.0, budget: str = "0") -> tuple[int, str]:
    for name, bottom in (("first", 0.0), ("second", offset)):
        box = trimesh.creation.box([3, 3, 2])
        box.apply_translation([0, 0, bottom + 1])
        box.export(tmp_path / f"{name}.stl")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[printer]\nplate_mm=[12,8]\n[packing]\nz_bands=4\nspacing_mm=0.6\n")
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(tmp_path),
            "--budget",
            budget,
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "plates"),
        ],
    )
    # Rich can insert color escapes inside --force on CI terminals.
    return result.exit_code, Text.from_ansi(result.output).plain


def test_export_collision_hidden_by_shadow_union(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plate_packer.cli as cli

    real = cli.export_plates

    def collide(
        files: list[Path],
        placements: list[Placement],
        transforms: list[np.ndarray],
        output_dir: Path,
    ) -> list[Path]:
        return real(files, placements, [transforms[0], transforms[0]], output_dir)

    monkeypatch.setattr(cli, "export_plates", collide)
    code, output = _pack_pair(tmp_path)
    assert code == 1, output
    assert "Z band collision" in output
    assert "second.stl" in output


def test_stale_shadow_names_piece_and_refresh_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plate_packer.cli as cli

    monkeypatch.setattr(cli, "raster_bands", lambda *_: np.zeros((1, 1), np.uint8))
    code, output = _pack_pair(tmp_path)
    assert code != 0
    assert "first.stl" in output and "--force" in output
    assert not (tmp_path / "plates").exists()


def test_cached_resolution_error_explains_how_to_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    import plate_packer.cli as cli

    read = cli.load_doc
    monkeypatch.setattr(cli, "load_doc", lambda *args: replace(read(*args), res_mm_per_px=0.075))
    code, output = _pack_pair(tmp_path)
    assert code != 0
    assert "first.stl" in output and "--force" in output


def test_invalid_job_never_computes_band_cuts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plate_packer.cli as cli

    monkeypatch.setattr(cli, "_job_cuts", lambda *_: pytest.fail("cuts before validation"))
    trimesh.creation.box([2, 2, 300]).export(tmp_path / "too_tall.stl")
    code, output = _pack_pair(tmp_path)
    assert code == 1 and "exceeds build height" in output


def test_offset_fails_before_band_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plate_packer.cli as cli

    monkeypatch.setattr(cli, "raster_bands", lambda *_: pytest.fail("raster before bed check"))
    code, output = _pack_pair(tmp_path, 0.5)
    assert code != 0 and "second.stl" in output and "Z=0" in output
    assert not (tmp_path / "plates").exists()


@pytest.mark.parametrize("budget", ["0", "0.01"])
def test_rotation_failure_identifies_input_before_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: str
) -> None:
    import plate_packer.cli as cli
    import plate_packer.improve as search

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("rotated Z bands disagree with the full shadow")

    monkeypatch.setattr(cli, "rotate_bands", fail)
    monkeypatch.setattr(search, "rotate_bands", fail)
    code, output = _pack_pair(tmp_path, budget=budget)
    assert code != 0
    assert "first.stl" in output and "angle" in output and "--force" in output


def test_fused_masks_do_not_multiply_band_bits() -> None:
    from plate_packer.bands import BandPlate

    field = np.array([[2, 0]], np.uint8)
    plate = BandPlate(field.shape, field.dtype)
    plate.add(field, np.array([[255, 0]], np.uint8), True, 0, 0)
    np.testing.assert_array_equal(plate.bodies, field)
    assert plate.legal(field * 2, np.array([[255, 0]], np.uint8), True).item()


def test_bands_cannot_open_a_hole_in_the_plate_margin() -> None:
    full = np.ones((4, 4), np.uint8)
    border = np.zeros_like(full)
    border[:, -1] = 1
    with pytest.raises(ValueError, match="does not fit"):
        pack([full], full.shape, plate_mask=border, bands=[{0.0: full}], validate=False)


def test_band_boundary_is_closed_in_world_coordinates() -> None:
    from plate_packer.bands import raster_bands

    triangle = np.array([[[0.0, 0.0, 12.0], [0.0, 1.0, 12.0], [1.0, 0.0, 12.0]]])
    field = raster_bands(triangle, np.array([10.0, 12.0, 14.0]), 0.1, 0.0)
    assert field[1, 1] == 0b0110


def test_export_spacing_uses_euclidean_pixel_distance() -> None:
    """Two half-gap ellipse kernels can extend past the requested distance."""
    from plate_packer.export import verify_export_bands

    tri = np.array([[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]])
    parts = [("first", 1, 0.0), ("second", 1, 0.0)]

    def check(dx: float) -> None:
        verify_export_bands(
            np.concatenate([tri, tri + np.array([dx, 0.3, 0.0])]),
            parts,
            np.array([0.5]),
            0.1,
            (4.0, 4.0),
            1.0,
        )

    check(1.0)  # sqrt(1.09) mm
    with pytest.raises(ValueError, match="collision"):
        check(0.9)  # sqrt(0.90) mm


def test_export_only_allows_fusion_for_two_eligible_rafts() -> None:
    from plate_packer.export import verify_export_bands

    def part(x: float) -> np.ndarray:
        raft = trimesh.creation.box([6, 4, 1])
        raft.apply_translation([0, 0, 0.5])
        body = trimesh.creation.box([1, 1, 4])
        body.apply_translation([x, 0, 3])
        return (raft + body).triangles

    left, right = part(-2.0), part(2.0)
    pieces = [("left", len(left), 1.0), ("right", len(right), 1.0)]
    cuts = np.array([2.5])

    def verify(other: np.ndarray) -> None:
        verify_export_bands(np.concatenate([left, other]), pieces, cuts, 0.1, (12.0, 8.0), 0.4)

    verify(right)
    with pytest.raises(ValueError, match="collision"):
        verify(left)
    pieces[1] = ("right", len(right), 0.0)
    with pytest.raises(ValueError, match="collision"):
        verify(right)


def test_band_resolution_rejects_fractional_pooling() -> None:
    from plate_packer.bands import raster_bands

    with pytest.raises(ValueError, match="integer multiple"):
        raster_bands(trimesh.creation.box().triangles, np.array([0.0]), 0.075, 0.0)


def test_solid_interior_and_z_clearance() -> None:
    from plate_packer.bands import raster_bands

    cube = trimesh.creation.box([2, 2, 6])
    cube.apply_translation([1, 1, 3])
    edges = np.array([1.0, 3.0, 5.0, 6.25])
    field = raster_bands(cube.triangles, edges, 0.1, 0.0)
    assert field[10, 10] == 0b01111
    assert raster_bands(cube.triangles, edges, 0.1, 0.6)[10, 10] == 0b11111


def test_overlap_map_matches_direct_bit_intersection() -> None:
    from plate_packer.bands import band_legal

    rng = np.random.default_rng(5)
    plate = 1 << rng.integers(0, 16, (12, 13), dtype=np.uint16)
    piece = 1 << rng.integers(0, 16, (4, 5), dtype=np.uint16)
    expected = np.array(
        [[not (plate[r : r + 4, c : c + 5] & piece).any() for c in range(9)] for r in range(9)]
    )
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(band_legal(plate, piece), expected)
