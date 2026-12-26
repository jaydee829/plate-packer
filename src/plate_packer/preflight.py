"""Conservative preflight on a temporary round trip through the production STL writer."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from plate_packer.config import PackConfig
from plate_packer.containment import screen_pairs
from plate_packer.export import (
    BandCollisionError,
    export_plates,
    placement_transform,
    read_stl_triangles,
    verify_export_bands,
    verify_plate,
)
from plate_packer.footprint_io import CANONICAL_RES_MM, file_sha256
from plate_packer.mesh_audit import _gap
from plate_packer.packer import Placement, rotate_mask


def _components(tris: np.ndarray) -> tuple[np.ndarray, bool]:
    # Weld only identical STL vertices. A tolerance could hide a crack or join
    # an enclosed shell to a larger one. Normalize the two IEEE zeros first.
    xyz = tris.reshape(-1, 3).copy()
    xyz[xyz == 0] = 0
    keys = xyz.view(np.dtype((np.void, xyz.dtype.itemsize * 3))).ravel()
    _, inv = np.unique(keys, return_inverse=True)
    faces = inv.reshape(-1, 3)
    edges = trimesh.geometry.faces_to_edges(faces)
    tight, winding = trimesh.graph.is_watertight(edges)
    del edges, xyz, inv, keys
    adjacent = trimesh.graph.face_adjacency(faces=faces)
    labels = trimesh.graph.connected_component_labels(adjacent, node_count=len(tris))
    bounds = np.full((labels.max() + 1, 2, 3), np.inf)
    bounds[:, 1] *= -1
    np.minimum.at(bounds[:, 0], labels, tris.min(1))
    np.maximum.at(bounds[:, 1], labels, tris.max(1))
    return bounds, bool(tight and winding)


@dataclass
class Part:
    """Finite surface data and independent blockers for one exported piece."""

    full: np.ndarray
    body: np.ndarray
    boxes: np.ndarray
    nonfinite: int
    watertight: bool
    in_bounds: bool
    cut: float

    @property
    def ok(self) -> bool:
        """Return whether this part passes the individual checks."""
        return not self.nonfinite and self.watertight and self.in_bounds


def inspect_part(tris: np.ndarray, cfg: PackConfig, cut: float) -> Part:
    """Check physical bounds and closed, consistently wound edges before raft exclusion."""
    finite = np.isfinite(tris).all(axis=(1, 2))
    bad = int((~finite).sum())
    if bad:
        tris = tris[finite]
    if not len(tris):
        raise ValueError("No finite triangles")
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    bounds = np.array(cfg.plate_mm) / 2 - cfg.edge_margin_mm
    inside = bool(
        (lo[:2] >= -bounds).all()
        and (hi[:2] <= bounds).all()
        and abs(lo[2]) <= CANONICAL_RES_MM
        and hi[2] <= cfg.build_height_mm
    )
    boxes, tight = _components(tris)
    body = tris[tris[:, :, 2].max(1) > lo[2] + cut] if cut else tris
    if not len(body):
        raise ValueError("Empty body above raft cut")
    return Part(tris, body, boxes, bad, tight, inside, cut)


def possible_containment(inner: Part, outer: Part, fused: bool) -> bool:
    """Flag a whole shell fitting inside another shell's bounds for manual review.

    A necessary condition for full containment is enclosure on every axis.
    This intentionally rejects ambiguous cases. Check both directions.
    """
    boxes = inner.boxes
    if fused:
        boxes = boxes[boxes[:, 1, 2] > inner.boxes[:, 0, 2].min() + inner.cut]
    # Nonmanifold STLs can produce hundreds of thousands of fragments.
    # Reject groups outside the opposing envelope before comparing shells.
    candidates = outer.boxes
    boxes = boxes[
        ((boxes[:, 0] >= candidates[:, 0].min(0)) & (boxes[:, 1] <= candidates[:, 1].max(0))).all(1)
    ]
    if not len(boxes):
        return False
    candidates = candidates[
        ((candidates[:, 0] <= boxes[:, 0].max(0)) & (candidates[:, 1] >= boxes[:, 1].min(0))).all(1)
    ]
    for lo, hi in candidates:
        if ((boxes[:, 0] >= lo).all(axis=1) & (boxes[:, 1] <= hi).all(axis=1)).any():
            return True
    return False


def check_print(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    raft_cuts: list[float],
    cuts: np.ndarray,
    *,
    border: np.ndarray | None = None,
    hybrid: bool = False,
) -> dict:
    """Audit the exact merged output without publishing any candidate files."""
    n = len(files)
    if (
        not n
        or sorted(p.piece for p in layout) != list(range(n))
        or {p.plate for p in layout} != set(range(len({p.plate for p in layout})))
        or cfg.spacing_mm <= 0
        or len(cuts) != cfg.z_bands - 1
    ):
        raise ValueError(
            "Expected a complete layout, contiguous plates, matching bands and positive spacing"
        )
    res = cfg.working_res_mm
    shape = tuple(round(v / res) for v in reversed(cfg.plate_mm))
    # The STL writer indexes transforms by piece ID, even across plates.
    layout = sorted(layout, key=lambda p: p.piece)
    transforms = []
    masks = []
    for p in layout:
        mask, aff = rotate_mask(fulls[p.piece], p.angle)
        if (
            min(p.row, p.col) < 0
            or p.row + len(mask) > shape[0]
            or p.col + mask.shape[1] > shape[1]
        ):
            raise ValueError("Footprint outside plate")
        if border is not None and np.any(
            border[p.row : p.row + len(mask), p.col : p.col + mask.shape[1]] & mask
        ):
            raise ValueError("Footprint intersects plate margin")
        masks.append(mask)
        transforms.append(
            placement_transform(origins[p.piece], aff, p.row, p.col, res, cfg.plate_mm)
        )
    result: dict = dict(
        ok=False, pairs_checked=0, parts=[], spacing=[], containment=[], shadow=[], bands=[]
    )
    if hybrid:
        result.update(warnings=[], screened=0, hashes=[])
    with TemporaryDirectory() as folder:
        paths = export_plates(files, layout, transforms, Path(folder), finite_only=hybrid)
        for plate, path in enumerate(paths):
            parts: dict[int, Part] = {}
            pending = []
            tris = read_stl_triangles(path)
            occ = np.zeros(shape, np.uint8)
            offset = 0
            segments = []
            for p, mask in zip(layout, masks, strict=True):
                if p.plate != plate:
                    continue
                i = p.piece
                occ[p.row : p.row + len(mask), p.col : p.col + mask.shape[1]] |= mask
                source = read_stl_triangles(files[i])
                count = len(source)
                omitted = 0
                if hybrid:
                    finite = np.isfinite(source).all(axis=(1, 2))
                    omitted = count - int(finite.sum())
                    count -= omitted
                segments.append((files[i].name, count, raft_cuts[i]))
                part = inspect_part(tris[offset : offset + count], cfg, raft_cuts[i])
                parts[i] = part
                offset += count
                inherited = False
                if hybrid:
                    # A newly opened mesh still blocks export. Compare only
                    # against the same finite source faces used by the writer.
                    inherited = not part.watertight and not _components(source[finite])[1]
                    if omitted or inherited:
                        result["warnings"].append(
                            dict(piece=i, nonfinite=omitted, open_mesh=inherited)
                        )
                del source
                if not part.ok and not (inherited and part.in_bounds and not part.nonfinite):
                    result["parts"].append(
                        dict(
                            piece=i,
                            nonfinite=part.nonfinite,
                            watertight=part.watertight,
                            in_bounds=part.in_bounds,
                        )
                    )
            if offset != len(tris):
                raise ValueError("Export triangle count mismatch")
            for (i, a), (j, b) in combinations(parts.items(), 2):
                fused = bool(a.cut and b.cut)
                _, gap = _gap(
                    a.body if fused else a.full,
                    b.body if fused else b.full,
                    cfg.spacing_mm,
                    None,
                    False,
                )
                result["pairs_checked"] += 1
                if gap is not None and gap < cfg.spacing_mm:
                    result["spacing"].append(dict(i=i, j=j, gap_mm=gap))
                if possible_containment(a, b, fused) or possible_containment(b, a, fused):
                    if hybrid:
                        pending.append((i, j))
                    else:
                        result["containment"].append([i, j])
            if len(parts) > 1:
                del a, b
            if hybrid:
                result["hashes"].append(file_sha256(path))
                if pending and not any(result[k] for k in ("parts", "spacing", "containment")):
                    result["screened"] += len(pending)
                    result["containment"].extend(
                        screen_pairs(
                            {i: p.full for i, p in parts.items()},
                            {i: p.cut for i, p in parts.items()},
                            pending,
                        )
                    )
            del part, parts
            outside = verify_plate(tris, occ, res, cfg.plate_mm, cfg.spacing_mm)
            if outside:
                result["shadow"].append(dict(plate=plate + 1, pixels=outside))
            try:
                verify_export_bands(tris, segments, cuts, res, cfg.plate_mm, cfg.spacing_mm)
            except ValueError as exc:
                if hybrid and not isinstance(exc, BandCollisionError):
                    raise
                result["bands"].append(dict(plate=plate + 1, error=str(exc)))
            del tris
    result["ok"] = not any(result[k] for k in ("parts", "spacing", "containment", "shadow"))
    if not hybrid and result["bands"]:
        result["ok"] = False
    return result
