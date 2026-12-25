"""Measure residual pair-band overlap without treating rejected poses as layouts."""

from collections import Counter
from dataclasses import replace

import numpy as np

from plate_packer.diagnostics import Geometry
from plate_packer.feedback import _translations, conflicts
from plate_packer.improve import _scale_placements
from plate_packer.packer import Placement, legal_placement_map


def hits(g: Geometry, p: Placement, q: Placement, bit: int) -> tuple[np.ndarray, np.ndarray]:
    """Return plate-space row and column indices for one colliding pair and band."""
    body = g.fused(p.piece) and g.fused(q.piece)
    a = g.plane(p.piece, p.angle, bit, body)
    b = g.plane(q.piece, q.angle, bit, body)
    y, x = max(p.row, q.row), max(p.col, q.col)
    h = min(p.row + len(a), q.row + len(b)) - y
    w = min(p.col + a.shape[1], q.col + b.shape[1]) - x
    if p.plate != q.plate or h <= 0 or w <= 0:
        return np.array([], int), np.array([], int)

    def clip(m: np.ndarray, r: Placement) -> np.ndarray:
        return m[y - r.row : y - r.row + h, x - r.col : x - r.col + w]

    rows, cols = np.nonzero(clip(a, p) & clip(b, q))
    return rows + y, cols + x


def compare_grids(
    coarse: Geometry, fine: Geometry, ps: list[Placement], factor: int, count: int
) -> list[dict]:
    """Count distinct coarse cells containing an actual fine hit for the same pair and band."""
    co = conflicts(coarse, ps, count)
    scaled = _scale_placements(ps, factor)
    fi = conflicts(fine, scaled, count)
    positions = {p.piece: p for p in scaled}
    rows = []
    for key in sorted(co.keys() | fi.keys()):
        i, j, bit = key
        p, q = positions[i], positions[j]
        y, x = hits(fine, p, q, bit)
        if len(y) != fi.get(key, 0):
            raise ValueError("fine mask count disagrees with solver")
        cells = set(zip(y // factor, x // factor, strict=True))
        rows.append(
            dict(
                plate=p.plate + 1,
                i=i,
                j=j,
                band=bit.bit_length(),
                coarse=co.get(key, 0),
                fine=len(y),
                surviving_cells=len(cells),
            )
        )
    return rows


def local_clearance(
    g: Geometry, ps: list[Placement], count: int, radius: int
) -> dict[int, float | None]:
    """Shortest legal integer translation within the window with other pieces frozen."""
    errors = conflicts(g, ps, count)
    active = {i for a, b, _ in errors for i in (a, b)}
    result: dict[int, float | None] = {}
    dy, dx = np.indices((2 * radius + 1,) * 2) - radius
    for p in ps:
        if p.piece not in active:
            continue
        others = [q for q in ps if q.piece != p.piece and q.plate == p.plate]
        full = g.full[p.piece][p.angle]
        y, x = dy + p.row, dx + p.col
        h, w = full.shape
        possible = (y >= 0) & (x >= 0) & (y + h <= len(g.border)) & (x + w <= g.border.shape[1])
        if g.border.any():
            possible[possible] = legal_placement_map(g.border, full)[y[possible], x[possible]]
        possible &= _translations(g, p, others, count, Counter(), radius) == 0
        result[p.piece] = None
        for idx in np.argsort(np.where(possible, dy * dy + dx * dx, np.inf), axis=None):
            if not possible.flat[idx]:
                break
            moved = replace(p, row=int(y.flat[idx]), col=int(x.flat[idx]))
            if not any(p.piece in key[:2] for key in conflicts(g, [moved, *others], count)):
                result[p.piece] = float(np.hypot(dy.flat[idx], dx.flat[idx]))
                break
    return result
