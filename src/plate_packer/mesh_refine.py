"""Offline, fixed-angle translation search using pairwise mesh surface distances."""

from collections.abc import Callable
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.mesh_audit import _manager, _near, _pose, _surface
from plate_packer.packer import Placement

Offset = tuple[int, int]


def _options(p: Placement, full: np.ndarray, border: np.ndarray, step: int) -> list[Offset]:
    h, w = full.shape
    offsets = []
    for dy, dx in product((0, -step, step), repeat=2):
        y, x = p.row + dy, p.col + dx
        if not (y >= 0 and x >= 0 and y + h <= len(border) and x + w <= border.shape[1]):
            continue
        if not (border[y : y + h, x : x + w] & (full != 0)).any():
            offsets.append((dy, dx))
    if not offsets or offsets[0] != (0, 0):
        raise ValueError(f"Piece {p.piece} starts outside the usable plate")
    return offsets


def _distances(
    a: np.ndarray, b: np.ndarray, offsets: list[Offset], res: float, gap: float
) -> list[float]:
    # Relative shifts can be twice either piece's individual move budget.
    reach = gap + res * max(max(abs(y), abs(x)) for y, x in offsets)
    a = _near(a, b, reach)
    if not len(a):
        return [gap] * len(offsets)
    b = _near(b, a, reach)
    if not len(b):
        return [gap] * len(offsets)
    first, second = _manager(a), _manager(b)
    transform = np.eye(4)
    values = []
    for y, x in offsets:
        transform[:2, 3] = (x * res, y * res)
        first.set_transform("surface", transform)
        d = 0.0 if first.in_collision_other(second) else float(first.min_distance_other(second))
        if not np.isfinite(d) or d < 0:
            raise ValueError("Invalid mesh surface distance")
        values.append(min(d, gap))
    return values


def _choose(sizes: list[int], edges: dict[tuple[int, int], np.ndarray], gap: float) -> list[int]:
    """Select a joint move without adding contacts or violating a previously clear gap."""
    if not edges:
        return [0] * len(sizes)
    starts = np.cumsum([0, *sizes])
    n = int(starts[-1])
    width = n + sum(d.size for d in edges.values())
    height = len(sizes) + sum(sum(d.shape) for d in edges.values())
    matrix = lil_matrix((height, width))
    rhs = np.zeros(height)
    cost = np.zeros(width)
    upper = np.ones(width)
    # Each piece selects one offset. Matching the row and column sums to
    # those choices makes each pair's continuous table one-hot as well.
    for i in range(len(sizes)):
        matrix[i, starts[i] : starts[i + 1]] = 1
        rhs[i] = 1
        cost[starts[i] + 1 : starts[i + 1]] = 1e-4 / len(sizes)
    row = len(sizes)
    col = n
    base = len(edges) + 1
    for (i, j), dist in edges.items():
        indexes = np.arange(col, col + dist.size).reshape(dist.shape)
        for piece, table in ((i, indexes), (j, indexes.T)):
            for k, ids in enumerate(table):
                matrix[row, starts[piece] + k] = -1
                matrix[row, ids] = 1
                row += 1
        # A single contact outweighs all possible shortfalls. Then prefer
        # fewer violations and finally smaller normalized clearance deficits.
        cost[indexes] = (dist == 0) * base**2 + (dist < gap) * base + (gap - dist) / gap
        if dist[0, 0] >= gap:
            upper[indexes[dist < gap]] = 0
        elif dist[0, 0] > 0:
            upper[indexes[dist == 0]] = 0
        col += dist.size
    result = milp(
        cost,
        integrality=np.arange(width) < n,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix.tocsr(), rhs, rhs),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return [int(np.argmax(result.x[starts[i] : starts[i + 1]])) for i in range(len(sizes))]


PairDistances = Callable[[int, int, list[Offset]], list[float]]


def _pair_distances(
    files: list[Path], ps: list[Placement], cfg: PackConfig, cache: Path
) -> PairDistances:
    poses = [_pose(files[p.piece], p, cfg, cache) for p in ps]
    # Retain triangles for one plate and spatial indices for just one pair.
    surfaces = [_surface(files[p.piece], pose, 0) for p, (pose, _) in zip(ps, poses, strict=True)]
    boxes = [
        np.array([s.reshape(-1, 3).min(0), s.reshape(-1, 3).max(0)], dtype=float) for s in surfaces
    ]
    bodies = {}

    def triangles(i: int, fused: bool) -> np.ndarray:
        if not fused:
            return surfaces[i]
        if i not in bodies:
            s = surfaces[i]
            z = s[:, :, 2]
            bodies[i] = s[z.max(axis=1) > z.min() + poses[i][1]]
        return bodies[i]

    def query(i: int, j: int, offsets: list[Offset]) -> list[float]:
        reach = cfg.spacing_mm + cfg.working_res_mm * max(max(abs(y), abs(x)) for y, x in offsets)
        if (boxes[i][0] > boxes[j][1] + reach).any() or (boxes[j][0] > boxes[i][1] + reach).any():
            return [cfg.spacing_mm] * len(offsets)
        fused = bool(poses[i][1] and poses[j][1])
        return _distances(
            triangles(i, fused), triangles(j, fused), offsets, cfg.working_res_mm, cfg.spacing_mm
        )

    return query


def _plate(
    files: list[Path], ps: list[Placement], cfg: PackConfig, cache: Path, g: Geometry, step: int
) -> tuple[list[Placement], list[dict]]:
    gap = cfg.spacing_mm
    choices = [_options(p, g.full[p.piece][p.angle], g.border, step) for p in ps]
    distances = _pair_distances(files, ps, cfg, cache)
    tables = {}
    for i, j in combinations(range(len(ps)), 2):
        shifts = [(y - v, x - u) for (y, x), (v, u) in product(choices[i], choices[j])]
        unique = sorted(set(shifts))
        values = distances(i, j, unique)
        if min(values) < gap:
            lookup = dict(zip(unique, values, strict=True))
            tables[i, j] = np.array([lookup[s] for s in shifts]).reshape(len(choices[i]), -1)
    picks = _choose([len(c) for c in choices], tables, gap)
    moved = []
    for p, options, pick in zip(ps, choices, picks, strict=True):
        dy, dx = options[pick]
        moved.append(replace(p, row=p.row + dy, col=p.col + dx))
    rows = []
    for (i, j), table in tables.items():
        before = float(table[0, 0])
        after = float(table[picks[i], picks[j]])
        if after < gap and (before >= gap or (before > 0 and after == 0)):
            raise ValueError("New spacing violation or contact")
        if min(before, after) < gap:
            rows.append(
                dict(
                    plate=ps[i].plate + 1,
                    i=ps[i].piece,
                    j=ps[j].piece,
                    before_mm=before,
                    after_mm=after,
                )
            )
    return moved, rows


def refine(
    files: list[Path], layout: list[Placement], cfg: PackConfig, cache: Path, g: Geometry, step: int
) -> tuple[list[Placement], dict]:
    """Try a bounded three-by-three translation grid on each plate.

    Distances are capped at the required spacing. Check every same-plate
    pair and report pairs below spacing at either endpoint. Surface gaps
    cannot rule out containment. Results are for diagnostics only.
    """
    if step <= 0 or cfg.spacing_mm <= 0:
        raise ValueError("Positive step and spacing required")
    if sorted(p.piece for p in layout) != list(range(len(files))) or any(
        p.plate < 0 for p in layout
    ):
        raise ValueError("Expected one placement for every file")
    result = {}
    rows = []
    checked = 0
    for plate in sorted({p.plate for p in layout}):
        ps = [p for p in layout if p.plate == plate]
        checked += len(ps) * (len(ps) - 1) // 2
        placed, records = _plate(files, ps, cfg, cache, g, step)
        result.update({p.piece: p for p in placed})
        rows.extend(records)
    moved = [result[p.piece] for p in layout]
    return moved, dict(
        certified=False,
        step_px=step,
        spacing_mm=cfg.spacing_mm,
        pairs_checked=checked,
        violations=rows,
        moved=sum(a != b for a, b in zip(layout, moved, strict=True)),
    )
