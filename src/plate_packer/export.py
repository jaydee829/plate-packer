"""Export: placements -> exact rigid transforms -> merged plate STLs + self-check.

Composes the full pixel chain as 2D affines (mesh mm -> prepared px -> rotated
px -> plate px -> slicer mm with origin at plate center), so the mesh lands
exactly where the packer reserved pixels. The world rotation comes out of the
composed matrix -- nominal angle sign conventions are never trusted.
"""

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import trimesh


def placement_transform(
    prepared_origin_mm: tuple[float, float],
    rotation_affine: np.ndarray,
    row: int,
    col: int,
    working_res_mm: float,
    plate_mm: tuple[float, float],
) -> np.ndarray:
    """4x4 rigid transform (rotation about Z + XY translation, Z identity)."""
    res = working_res_mm
    ox, oy = prepared_origin_mm
    to_px = np.array([[1 / res, 0, -ox / res], [0, 1 / res, -oy / res], [0, 0, 1]])
    rot = np.vstack([rotation_affine, [0.0, 0.0, 1.0]])
    anchor = np.array([[1, 0, col], [0, 1, row], [0, 0, 1]], dtype=float)
    to_mm = np.array([[res, 0, 0], [0, res, 0], [0, 0, 1]])
    recenter = np.array(
        [[1, 0, -plate_mm[0] / 2], [0, 1, -plate_mm[1] / 2], [0, 0, 1]], dtype=float
    )
    m = recenter @ to_mm @ anchor @ rot @ to_px
    lin = m[:2, :2]
    if not np.allclose(lin @ lin.T, np.eye(2), atol=1e-6) or np.linalg.det(lin) < 0:
        raise ValueError("composed transform is not a proper rotation (mirroring or scale)")
    t4 = np.eye(4)
    t4[:2, :2] = lin
    t4[:2, 3] = m[:2, 2]
    return t4


def load_piece_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    return mesh


_STL_RECORD = np.dtype([("normal", "<f4", 3), ("verts", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl_triangles(path: Path) -> np.ndarray:
    """(n, 3, 3) float32 triangle soup from an STL, without building a mesh.

    Binary STLs (everything export_plates writes) are read directly with
    numpy: trimesh's loader materializes a Scene and deep-copies the merged
    mesh, which doubles peak memory on multi-hundred-MB plates and OOMed the
    first real-world verify run. Non-binary files fall back to trimesh.
    """
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as fh:
        fh.seek(80)
        count_bytes = fh.read(4)
    if len(count_bytes) == 4:
        n = int(np.frombuffer(count_bytes, "<u4")[0])
        if 84 + 50 * n == size:  # authoritative binary-STL signature
            # Field access is a view: the full 50-byte records (normals,
            # attrs included) stay resident, ~1.4x the bare vertex data.
            # A .copy() would trim that but spike to 86n bytes transiently;
            # either way the bound is ~file size, far below trimesh's 3-4x.
            return np.fromfile(path, dtype=_STL_RECORD, count=n, offset=84)["verts"]
    return np.asarray(load_piece_mesh(path).triangles, dtype=np.float32)


def _transform_triangles(tris: np.ndarray, t4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to an (n, 3, 3) triangle soup, in float32."""
    rot = t4[:3, :3].astype(np.float32)
    trans = t4[:3, 3].astype(np.float32)
    flat = tris.reshape(-1, 3).astype(np.float32)
    moved = flat @ rot.T + trans
    return moved.reshape(-1, 3, 3)


def _stl_records(tris: np.ndarray) -> np.ndarray:
    """Pack (n, 3, 3) triangles into binary-STL records with unit face normals
    (degenerate triangles get a zero normal, as slicers recompute anyway)."""
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    rec = np.zeros(len(tris), dtype=_STL_RECORD)
    rec["normal"] = normals.astype(np.float32)
    rec["verts"] = tris.astype(np.float32)
    return rec


# 80-byte binary-STL header. Must NOT begin with "solid" or ASCII parsers misread it.
_STL_HEADER = b"plate_packer binary STL".ljust(80, b"\x00")


def export_plates(
    files, placements, transforms, output_dir: Path, *, finite_only: bool = False
) -> list[Path]:
    """One merged binary STL per plate, written by streaming transformed
    triangle records piece-by-piece. Peak memory stays bounded to a single
    piece -- never the whole plate, and never trimesh's float64 triangle/cross/
    normal caches, which OOMed exporting multi-million-triangle plates. The
    per-piece triangles are read straight from the source STL (read_stl_triangles),
    transformed, and appended to the open file. Z is never modified."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_plates = max(p.plate for p in placements) + 1
    written: list[Path] = []
    for plate_idx in range(n_plates):
        path = output_dir / f"plate_{plate_idx + 1:02d}.stl"
        total = 0
        with open(path, "wb") as fh:
            fh.write(_STL_HEADER)
            fh.write(np.uint32(0).tobytes())  # triangle-count placeholder, backfilled below
            for pl in placements:
                if pl.plate != plate_idx:
                    continue
                source = read_stl_triangles(files[pl.piece])
                if finite_only:
                    source = source[np.isfinite(source).all(axis=(1, 2))]
                    if not len(source):
                        raise ValueError("No finite source triangles")
                tris = _transform_triangles(source, transforms[pl.piece])
                del source
                if finite_only and not np.isfinite(tris).all():
                    raise ValueError("Transform produced invalid coordinates")
                fh.write(_stl_records(tris).tobytes())
                total += len(tris)
            fh.seek(80)
            fh.write(np.uint32(total).tobytes())
        written.append(path)
    return written


def _rasterize_plate_shadow(mesh, working_res_mm, plate_mm, tol_px):
    """Shadow of a slicer-frame mesh on the plate pixel grid. Returns
    (canvas, n_oob_vertices): vertices beyond the plate (+/- tol_px slack)."""
    h_px = round(plate_mm[1] / working_res_mm)
    w_px = round(plate_mm[0] / working_res_mm)
    tris3 = mesh if isinstance(mesh, np.ndarray) else mesh.triangles
    tris = tris3[:, :, :2]
    finite = np.isfinite(tris).all(axis=(1, 2))
    tris = tris[finite]
    tris_px = np.round((tris + np.array(plate_mm) / 2) / working_res_mm).astype(np.int64)
    oob = (
        (tris_px[..., 0] < -tol_px)
        | (tris_px[..., 0] > w_px - 1 + tol_px)
        | (tris_px[..., 1] < -tol_px)
        | (tris_px[..., 1] > h_px - 1 + tol_px)
    )
    canvas = np.zeros((h_px, w_px), np.uint8)
    clipped = np.clip(tris_px, [0, 0], [w_px - 1, h_px - 1]).astype(np.int32)
    # One fill per triangle: batched fillPoly XORs overlaps (see bugs.md).
    for tri in clipped:
        cv2.fillConvexPoly(canvas, tri, 1)
    return canvas, int(oob.sum())


class BandCollisionError(ValueError):
    """Two projected parts overlap in at least one raster band."""


def verify_export_bands(
    triangles: np.ndarray,
    parts: list[tuple[str, int, float]],
    cuts: np.ndarray,
    res: float,
    plate_mm: tuple[float, float],
    spacing_mm: float,
) -> None:
    """Check each piece in the merged STL independently of the search rasters.

    Args:
        triangles: Reloaded plate triangles in export order.
        parts: Name, triangle count and accepted raft cut in mm per exported
            piece. A zero cut requires strict full geometry checks.
        cuts: Shared interior band boundaries in world Z.
        res: Verification pixel size in mm.
        plate_mm: Plate width and depth in mm.
        spacing_mm: Total requested clearance.

    Raises:
        ValueError: If part boundaries are invalid or a band collision is found.
    """
    if sum(n for _, n, _ in parts) != len(triangles):
        raise ValueError("export triangle count does not match input pieces")
    shape = (round(plate_mm[1] / res), round(plate_mm[0] / res))
    all_full = np.zeros(shape, np.uint16)
    strict = np.zeros_like(all_full)
    bodies = np.zeros_like(all_full)
    # Two rounded half-spacing ellipses can overlap beyond the requested
    # clearance. Test the full Euclidean distance once in the export grid.
    radius = int(np.ceil(spacing_mm / res))
    axis = np.arange(-radius, radius + 1) * res
    kernel = (np.hypot(axis[:, None], axis[None, :]) < spacing_mm).astype(np.uint8)
    kernel[radius, radius] = 1
    edges = np.r_[-np.inf, cuts, np.inf]
    offset = 0
    for name, count, cut in parts:
        # export_plates writes each mesh contiguously, even for overlapping XY shadows.
        part = triangles[offset : offset + count]
        offset += count
        finite = np.isfinite(part).all(axis=(1, 2))
        if not finite.all():
            part = part[finite]
        if not len(part):
            raise ValueError(f"No finite exported triangles for {name}")
        z = part[:, :, 2].astype(float)
        lo, hi = z.min(axis=1), z.max(axis=1)
        full = np.zeros_like(all_full)
        first = np.full(shape, len(cuts) + 1, np.uint8)
        last = np.zeros(shape, np.uint8)
        for k, (lower, upper) in enumerate(pairwise(edges)):
            touched = (lo <= upper + spacing_mm / 2) & (hi >= lower - spacing_mm / 2)
            if not touched.any():
                continue
            # verify_plate has already checked the entire STL against the plate edges.
            shadow, _ = _rasterize_plate_shadow(part[touched], res, plate_mm, 0)
            occupied = shadow != 0
            first[occupied] = np.minimum(first[occupied], k)
            last[occupied] = k
        # Opposite surface hits enclose the intervening slabs, even when
        # those slabs contain no surface triangles of their own.
        body = np.zeros_like(full)
        projected = None
        if cut:
            # Match extract_footprints: keep every face reaching above the raft cut.
            above = hi > lo.min() + cut
            projected, _ = _rasterize_plate_shadow(part[above], res, plate_mm, 0)
        for k in range(len(cuts) + 1):
            plane = ((first <= k) & (k <= last)).astype(np.uint8)
            if not plane.any():
                continue
            bit = 1 << k
            full[plane != 0] |= bit
            near = cv2.dilate(plane, kernel) != 0
            collision = ((strict if cut else all_full)[near] & bit).any()
            if projected is not None:
                solid = plane & projected
                body[solid != 0] |= bit
                near_body = cv2.dilate(solid, kernel) != 0
                collision |= (bodies[near_body] & bit).any()
            if collision:
                raise BandCollisionError(f"Z band collision on {name} in band {k + 1}")
        if cut:
            bodies |= body
        else:
            strict |= full
        all_full |= full


def verify_plate(plate_mesh, occupancy, working_res_mm, plate_mm, spacing_mm) -> int:
    """Merged-shadow self-check: count actual-shadow pixels outside the
    predicted occupancy (subset assertion -- occupancy legitimately includes
    spacing margins). 0 = pass. spacing == 0 gets 1 px rounding tolerance.

    plate_mesh: a Trimesh, or a raw (n, 3, 3) triangle array (see
    read_stl_triangles -- the CLI feeds triangles directly to keep peak
    memory bounded on large merged plates)."""
    tol_px = 0 if spacing_mm > 0 else 1
    shadow, n_oob = _rasterize_plate_shadow(plate_mesh, working_res_mm, plate_mm, tol_px)
    predicted = occupancy
    if tol_px:
        predicted = cv2.dilate(occupancy, np.ones((3, 3), np.uint8))
    violations = int((shadow.astype(bool) & ~predicted.astype(bool)).sum())
    return violations + n_oob
