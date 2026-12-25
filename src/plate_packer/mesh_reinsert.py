"""Screen fixed-resident reinsertion anchors with surface-point witnesses."""

import logging
from dataclasses import replace
from itertools import combinations
from math import sqrt
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import fftconvolve

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.feedback import conflicts
from plate_packer.mesh_audit import _pose, _surface, audit_pairs
from plate_packer.mesh_refine import Offset, PairDistances, _pair_distances
from plate_packer.packer import Placement, legal_placement_map


def _points(
    vertices: np.ndarray, shape: tuple[int, int], res: float, z: float, height: float
) -> np.ndarray:
    layer = vertices[(vertices[:, 2] >= z) & (vertices[:, 2] < z + height)]
    xy = np.rint(layer[:, :2] / res).astype(int)
    x, y = xy.T
    keep = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    if not keep.all():
        logging.getLogger(__name__).debug(
            "Dropped %d out-of-mask samples at z=%g", (~keep).sum(), z
        )
    mask = np.zeros(shape, np.uint8)
    mask[y[keep], x[keep]] = 1
    return mask


def _scores(board: np.ndarray, piece: np.ndarray, res: float, gap: float) -> np.ndarray:
    # A shared slab bounds dz by half the spacing. Rounding each point
    # contributes half a pixel per axis. Leave 1 micron for transform error.
    reach = sqrt(3) * gap / 2 - 0.001
    radius = int(reach / (sqrt(2) * res)) - 1
    shape = (board.shape[0] - piece.shape[0] + 1, board.shape[1] - piece.shape[1] + 1)
    if radius < 0 or not board.any() or not piece.any():
        return np.zeros(shape, np.int32)
    mask = cv2.dilate(board, np.ones((2 * radius + 1,) * 2, np.uint8))
    return np.rint(
        fftconvolve(mask.astype(float), piece[::-1, ::-1].astype(float), "valid")
    ).astype(np.int32)


def _vertices(
    path: Path, p: Placement, cfg: PackConfig, cache: Path, allow_fusion: bool
) -> np.ndarray:
    pose, cut = _pose(path, p, cfg, cache)
    # Dropping raft samples when fusion is possible only weakens screening. A
    # mixed pair still needs its full surfaces for the final FCL query.
    points = _surface(path, pose, cut if allow_fusion else 0).reshape(-1, 3)
    points[:, :2] += np.array(cfg.plate_mm) / 2
    return points


def screen(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    g: Geometry,
    piece: int,
    layers: list[float],
) -> dict[tuple[int, float], np.ndarray]:
    """Count spacing witnesses per anchor, reserving negative scores for the border."""
    res = cfg.working_res_mm
    gap = cfg.spacing_mm
    plates = sorted({p.plate for p in layout})
    target = next(p for p in layout if p.piece == piece)
    fused = bool(_pose(files[piece], target, cfg, cache)[1])
    boards = {(k, z): np.zeros_like(g.border) for k in plates for z in layers}
    for p in layout:
        if p.piece == piece:
            continue
        points = _vertices(files[p.piece], p, cfg, cache, fused)
        for z in layers:
            boards[p.plate, z] |= _points(points, g.border.shape, res, z, gap / 2)
    result = {}
    for angle, full in g.full[piece].items():
        if any(a > b for a, b in zip(full.shape, g.border.shape, strict=True)):
            continue
        legal = legal_placement_map(g.border, full)
        points = _vertices(files[piece], Placement(piece, 0, 0, 0, angle), cfg, cache, fused)
        for z in layers:
            moving = _points(points, full.shape, res, z, gap / 2)
            for k in plates:
                cost = _scores(boards[k, z], moving, res, gap)
                if (k, angle) not in result:
                    result[k, angle] = cost
                else:
                    result[k, angle] += cost
        for k in plates:
            result[k, angle][~legal] = -1
    return result


def _classify(
    offsets: list[Offset],
    residents: list[int],
    query: PairDistances,
    gap: float,
    locked: int | None = None,
) -> list[list[int] | None]:
    # Only an empty list is a seat. Keep one-blocker alternatives for the
    # next ejection, but never propose undoing the move that opened the chain.
    active = list(range(len(offsets)))
    hits = [[] for _ in offsets]
    for j, piece in enumerate(residents, 1):
        if not active:
            break
        distances = query(0, j, [offsets[k] for k in active])
        keep = []
        for k, d in zip(active, distances, strict=True):
            if d < gap:
                hits[k].append(piece)
                if piece == locked or len(hits[k]) > 1:
                    continue
            keep.append(k)
        active = keep
    remaining = set(active)
    return [row if k in remaining else None for k, row in enumerate(hits)]


def check_anchors(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    piece: int,
    locked: int,
    costs: dict[tuple[int, float], np.ndarray],
) -> list[dict]:
    """Test every unscreened pose, allowing at most one further ejection."""
    trials = []
    for (plate, angle), cost in costs.items():
        anchors = np.argwhere(cost == 0)
        row: dict = dict(
            plate=plate + 1,
            angle=angle,
            anchors=int(np.count_nonzero(cost >= 0)),
            checked=len(anchors),
            seats=[],
            next_blockers={},
        )
        trials.append(row)
        if not len(anchors):
            continue
        residents = [p for p in layout if p.plate == plate and p.piece != piece]
        residents.sort(key=lambda p: p.piece != locked)
        y, x = map(int, (anchors.min(axis=0) + anchors.max(axis=0)) // 2)
        center = Placement(piece, plate, y, x, angle)
        query = _pair_distances(files, [center, *residents], cfg, cache)
        for first in range(0, len(anchors), 4096):
            offsets = [(int(r) - y, int(c) - x) for r, c in anchors[first : first + 4096]]
            hits = _classify(offsets, [p.piece for p in residents], query, cfg.spacing_mm, locked)
            for (dy, dx), blockers in zip(offsets, hits, strict=True):
                if blockers is None:
                    continue
                anchor = (y + dy, x + dx)
                if blockers:
                    row["next_blockers"].setdefault(blockers[0], []).append(anchor)
                else:
                    row["seats"].append(anchor)
        del query
    return trials


def reinsert(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    g: Geometry,
    piece: int,
    mover: int,
    dy: int,
    dx: int,
) -> dict:
    """Test seats for a single ejected piece after shifting a neighbor.

    Seats pass local mesh spacing checks. The masks enforce borders only. Other
    conflicts, solid containment and production validation remain separate.
    The six fixed Z samples use slabs half the requested spacing high.
    Secondary blockers are reported only for poses that survive screening.
    """
    poses = {p.piece: p for p in layout}
    if len(poses) != len(layout) or set(poses) != set(range(len(files))):
        raise ValueError("Expected a complete layout")
    if (
        piece == mover
        or mover not in poses
        or piece not in poses
        or poses[piece].plate != poses[mover].plate
        or cfg.spacing_mm <= 0
    ):
        raise ValueError("Expected distinct same-plate pieces and positive spacing")
    old = poses[mover]
    new = replace(old, row=old.row + dy, col=old.col + dx)
    mask = g.full[mover][old.angle]
    h, w = mask.shape
    region = g.border[new.row : new.row + h, new.col : new.col + w]
    if min(new.row, new.col) < 0 or region.shape != mask.shape or (region & (mask != 0)).any():
        raise ValueError("Shift crosses plate border")
    shifted = [new if p.piece == mover else p for p in layout]
    pairs = [
        (mover, p.piece) for p in shifted if p.plate == old.plate and p.piece not in (piece, mover)
    ]
    for row in audit_pairs(files, shifted, cfg, cache, pairs):
        if row["distance_mm"] is not None and row["distance_mm"] < cfg.spacing_mm:
            raise ValueError(f"Shift still blocked by {row['j']}")
    layers = [0.0, 0.5, 1.0, 10.0, 20.0, 30.0]
    costs = screen(files, shifted, cfg, cache, g, piece, layers)
    return dict(
        certified=False,
        piece=piece,
        mover=mover,
        dy_px=dy,
        dx_px=dx,
        spacing_mm=cfg.spacing_mm,
        slab_starts_mm=layers,
        trials=check_anchors(files, shifted, cfg, cache, piece, mover, costs),
    )


def verify_chain(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    g: Geometry,
    moves: list[dict],
) -> dict:
    """Apply proposed absolute grid anchors and audit every pair on the affected plates."""
    poses = {p.piece: p for p in layout}
    if (
        len(poses) != len(layout)
        or set(poses) != set(range(len(files)))
        or not isinstance(moves, list)
        or not moves
    ):
        raise ValueError("Expected a complete layout and nonempty move list")
    changed = set()
    existing = {p.plate + 1 for p in layout}
    plates = set()
    for move in moves:
        if not isinstance(move, dict) or set(move) - {"plate"} != {"piece", "row", "col", "angle"}:
            raise ValueError("Expected piece, row, col and angle")
        i, y, x, a = (move[k] for k in ("piece", "row", "col", "angle"))
        if (
            not all(isinstance(n, int) and not isinstance(n, bool) for n in (i, y, x))
            or i not in poses
            or i in changed
        ):
            raise ValueError("Invalid piece, repeated piece or invalid coordinates")
        # Candidate angles are already rounded to six decimals by angle_candidates.
        if isinstance(a, bool) or not isinstance(a, (float, int)) or a not in g.full[i]:
            raise ValueError(f"Expected a configured angle for piece {i}, got {a}")
        full = g.full[i][a]
        h, w = full.shape
        region = g.border[y : y + h, x : x + w]
        if min(y, x) < 0 or region.shape != full.shape or (region & (full != 0)).any():
            raise ValueError("Move crosses plate border")
        dest = move.get("plate", poses[i].plate + 1)
        if isinstance(dest, bool) or not isinstance(dest, int) or dest not in existing:
            raise ValueError("Expected an existing one-based plate number")
        plates.update((poses[i].plate, dest - 1))
        poses[i] = replace(poses[i], plate=dest - 1, row=y, col=x, angle=a)
        changed.add(i)

    affected = [p for p in poses.values() if p.plate in plates]
    pairs = [(p.piece, q.piece) for p, q in combinations(affected, 2) if p.plate == q.plate]
    rows = audit_pairs(files, affected, cfg, cache, pairs)
    bad = [r for r in rows if r["distance_mm"] is not None and r["distance_mm"] < cfg.spacing_mm]
    return dict(
        certified=False,
        plates=sorted(k + 1 for k in plates),
        moves=moves,
        pairs_checked=len(rows),
        violations=bad,
        fine_hits=sum(conflicts(g, affected, cfg.z_bands).values()),
    )
