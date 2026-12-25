"""Measure mesh surface gaps at rejected poses without changing packing legality."""

from collections.abc import Callable
from functools import cache as memoize
from pathlib import Path

import numpy as np
import trimesh

from plate_packer.config import PackConfig
from plate_packer.export import _transform_triangles, placement_transform, read_stl_triangles
from plate_packer.footprint import DETECTOR_VERSION
from plate_packer.footprint_io import file_sha256, load_doc
from plate_packer.loading import prepare_mask
from plate_packer.packer import Placement, rotate_mask


def _pose(path: Path, p: Placement, cfg: PackConfig, cache: Path) -> tuple[np.ndarray, float]:
    doc = load_doc(cache, file_sha256(path))
    res = cfg.working_res_mm
    full, origin = prepare_mask(doc, cfg.spacing_mm, res)
    cut = 0.0
    if cfg.support_aware and doc.body_mask is not None:
        if doc.detector_version != DETECTOR_VERSION or (doc.cut_z_mm or 0) > cfg.support_cut_cap_mm:
            raise ValueError(f"Refresh stale body footprint for {path}")
        body, _ = prepare_mask(doc, cfg.spacing_mm, res, kind="model_body")
        if not np.array_equal(body, full):
            cut = doc.cut_z_mm or 0.0
    _, aff = rotate_mask(full, p.angle)
    return placement_transform(origin, aff, p.row, p.col, res, cfg.plate_mm), cut


def _surface(path: Path, pose: np.ndarray, cut: float) -> np.ndarray:
    tris = read_stl_triangles(path)
    # Match band rasterization before finding the local raft baseline.
    finite = np.isfinite(tris).all(axis=(1, 2))
    if not finite.all():
        import warnings

        warnings.warn(f"Skipping {int((~finite).sum())} nonfinite faces in {path}", stacklevel=2)
        tris = tris[finite]
    if cut and len(tris):
        # Match extract_footprints. Keep entire faces crossing the cut
        # measured relative to the lowest finite vertex of this STL.
        z = tris[:, :, 2]
        tris = tris[z.max(axis=1) > z.min() + cut]
    if not len(tris):
        raise ValueError(f"Missing or nonfinite triangles in {path}")
    return _transform_triangles(tris, pose)


def _near(tris: np.ndarray, other: np.ndarray, gap: float) -> np.ndarray:
    # Discard only whole faces whose bounds prove they cannot violate spacing.
    points = other.reshape(-1, 3)
    lo = points.min(axis=0).astype(float) - gap
    hi = points.max(axis=0).astype(float) + gap
    keep = np.ones(len(tris), bool)
    for axis in range(3):
        coords = tris[:, :, axis]
        keep &= (coords.max(axis=1) >= lo[axis]) & (coords.min(axis=1) <= hi[axis])
    return tris[keep]


def _mesh_distance(a: np.ndarray, b: np.ndarray) -> float:
    def manager(tris: np.ndarray) -> trimesh.collision.CollisionManager:
        try:
            result = trimesh.collision.CollisionManager()
        except ValueError as exc:
            raise RuntimeError("Mesh audit needs the optional python-fcl backend") from exc
        faces = np.arange(len(tris) * 3).reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=tris.reshape(-1, 3), faces=faces, process=False)
        result.add_object("surface", mesh)
        return result

    # Reuse both spatial indices if a negative collision test requires measuring a gap.
    first, second = manager(a), manager(b)
    if first.in_collision_other(second):
        return 0.0
    return float(first.min_distance_other(second))


def _gap(
    a: np.ndarray,
    b: np.ndarray,
    spacing: float,
    distance: Callable[[np.ndarray, np.ndarray], float] | None,
    bounds_only: bool,
) -> tuple[bool | None, float | None]:
    a = _near(a, b, spacing)
    if not len(a):
        return False, None
    b = _near(b, a, spacing)
    if not len(b):
        return False, None
    if bounds_only:
        return None, None
    if distance is None:
        distance = _mesh_distance
    value = float(distance(a, b))
    if not np.isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative surface distance")
    return value == 0, value if value <= spacing else None


def audit_pairs(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    pairs: list[tuple[int, int]],
    *,
    distance: Callable[[np.ndarray, np.ndarray], float] | None = None,
    bounds_only: bool = False,
) -> list[dict]:
    """Measure minimum 3D surface separation for selected same-plate pairs.

    Args:
        files: Source STLs indexed by piece.
        layout: Placements in the working resolution of cfg.
        cfg: Packing settings used to prepare the layout.
        cache: Directory of matching footprint documents.
        pairs: Piece index pairs to check.
        bounds_only: Skip narrow phase. Inconclusive pairs have both fields set to None.
        distance: Function taking two transformed triangle arrays of shape
            (n, 3, 3) and returning zero for surface contact or intersection,
            otherwise their minimum gap in mm. Defaults to trimesh's CollisionManager
            (requires python-fcl) for inconclusive bounds.

    Returns:
        Rows with zero-based piece indices, one-based plate, whether both
        rafts were excluded, surface intersection, and distance_mm (None
        for a gap larger than configured spacing). Surface measurements
        cannot rule out full containment or certify the plate for printing.
    """
    positions = {p.piece: p for p in layout}

    @memoize
    def pose(i: int) -> tuple[np.ndarray, float]:
        return _pose(files[i], positions[i], cfg, cache)

    rows = []
    for i, j in pairs:
        if i == j or positions[i].plate != positions[j].plate:
            raise ValueError("Expected two distinct pieces on the same plate")
        t1, c1 = pose(i)
        t2, c2 = pose(j)
        fused = bool(c1 and c2)
        intersects, gap = _gap(
            _surface(files[i], t1, c1 if fused else 0),
            _surface(files[j], t2, c2 if fused else 0),
            cfg.spacing_mm,
            distance,
            bounds_only,
        )
        rows.append(
            dict(
                i=i,
                j=j,
                plate=positions[i].plate + 1,
                fused=fused,
                intersects=intersects,
                distance_mm=gap,
            )
        )
    return rows
