"""Repair residual band conflicts by optimizing connected groups of translations."""

from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.feedback import _translations, conflicts
from plate_packer.packer import Placement, legal_placement_map


def _bounds(g: Geometry, p: Placement, radius: int) -> np.ndarray:
    full = g.full[p.piece][p.angle]
    origin = np.array([p.row, p.col])
    lo = np.maximum(0, origin - radius)
    hi = np.minimum(np.subtract(g.border.shape, full.shape), origin + radius)
    if (lo > origin).any() or (hi < origin).any() or p.plate < 0:
        raise ValueError("out of bounds")
    y, x = hi + full.shape
    border = g.border[lo[0] : y, lo[1] : x]
    if border.any():
        legal = legal_placement_map(border, full)
        if not legal[tuple(origin - lo)]:
            raise ValueError("out of bounds")
        points = np.argwhere(legal) + lo
        lo, hi = points.min(0), points.max(0)
    return np.column_stack((lo - origin, hi - origin))


def _solve(
    fields: np.ndarray, i: np.ndarray, j: np.ndarray, bounds: np.ndarray, start: np.ndarray
) -> np.ndarray:
    # Bilinear interpolation supplies a continuous cost and its derivatives
    # without another raster correlation at every optimizer evaluation.
    last = fields.shape[1] - 1
    edge = np.arange(len(i))

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        shift = x.reshape(-1, 2)
        offsets = shift[i] - shift[j] + last // 2
        y, x0 = np.clip(np.floor(offsets).astype(int), 0, last - 1).T
        dy, dx = offsets.T - (y, x0)
        a, b = fields[edge, y, x0], fields[edge, y, x0 + 1]
        c, d = fields[edge, y + 1, x0], fields[edge, y + 1, x0 + 1]
        top, bottom = a + dx * (b - a), c + dx * (d - c)
        depth = np.maximum(0, top + dy * (bottom - top))
        slopes = np.column_stack((bottom - top, (1 - dy) * (b - a) + dy * (d - c)))
        force = depth[:, None] * slopes
        # Favor small shifts among similarly good repairs.
        grad = 1e-4 * shift
        np.add.at(grad, i, force)
        np.add.at(grad, j, -force)
        return float((depth @ depth + 1e-4 * (x @ x)) / 2), grad.ravel()

    result = minimize(
        objective,
        start.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 80},
    )
    return result.x.reshape(-1, 2)


def _inside(g: Geometry, p: Placement) -> bool:
    full = g.full[p.piece][p.angle]
    h, w = full.shape
    return not (g.border[p.row : p.row + h, p.col : p.col + w] & (full != 0)).any()


def _step(
    g: Geometry, ps: list[Placement], count: int, radius: int, rng: np.random.Generator
) -> list[Placement]:
    bounds = np.array([_bounds(g, p, radius) for p in ps])
    edges = {}
    graph = np.zeros((len(ps), len(ps)), bool)
    # A clear neighbor may need to yield. Include every pair within reach
    # of each other under the two independent displacement budgets.
    for i, j in combinations(range(len(ps)), 2):
        if ps[i].plate != ps[j].plate:
            continue
        cost = _translations(g, ps[i], [ps[j]], count, Counter(), 2 * radius)
        # Ignore exits that would require moving through a plate edge.
        lo = 2 * radius + bounds[i, :, 0] - bounds[j, :, 1]
        hi = 2 * radius + bounds[i, :, 1] - bounds[j, :, 0]
        blocked = cost[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1] > 0
        if not blocked.any():
            continue
        graph[i, j] = True
        if blocked.all():
            # No exit is reachable. Undo the base weight of four in
            # _translations, retaining double weight for the bottom band.
            edges[i, j] = np.sqrt(cost / 4)
        else:
            distance = np.where(
                blocked, distance_transform_edt(blocked), 1 - distance_transform_edt(~blocked)
            )
            edges[i, j] = np.pad(distance, np.column_stack((lo, 4 * radius - hi)), mode="edge")
    n, labels = connected_components(graph, directed=False)
    best = ps.copy()
    for label in range(n):
        ids = np.flatnonzero(labels == label)
        pairs = [pair for pair in edges if labels[pair[0]] == label]
        if not pairs:
            continue
        group = [ps[k] for k in ids]
        # No reachable conflict crosses components within this round.
        score = sum(conflicts(g, group, count).values())
        if not score:
            continue
        i, j = np.searchsorted(ids, pairs).T
        fields = np.stack([edges[pair] for pair in pairs])
        limits = bounds[ids].reshape(-1, 2)
        # Start off the raster vertices too, to escape symmetric overlaps.
        for spread in (0, 0.5, radius / 3):
            start = rng.uniform(-spread, spread, len(limits))
            shifts = _solve(fields, i, j, limits, start)
            if not np.isfinite(shifts).all():
                continue
            for scale in (1, 0.75, 0.5):
                candidate = [
                    replace(p, row=p.row + int(y), col=p.col + int(x))
                    for p, (y, x) in zip(group, np.rint(scale * shifts), strict=True)
                ]
                if not all(_inside(g, p) for p in candidate):
                    continue
                value = sum(conflicts(g, candidate, count).values())
                if value < score:
                    score = value
                    for k, p in zip(ids, candidate, strict=True):
                        best[k] = p
                if not score:
                    break
            if not score:
                break
    return best


def displace(
    g: Geometry, ps: list[Placement], count: int, *, rounds: int = 6, radius: int = 30
) -> tuple[list[Placement], list[dict]]:
    """Optimize fixed-angle translations jointly on each connected component.

    Each pass scores every same-plate pair, quadratic in pieces per plate.

    Args:
        g: Fine-grid rasters and plate boundary.
        ps: Complete in-bounds starting layout, possibly overlapping.
        count: Number of active height bands.
        rounds: Maximum number of group repair passes.
        radius: Per-axis displacement limit in fine pixels per pass.

    Returns:
        Best diagnostic state and exact conflict trace including round zero.
        Only a final trace entry with valid=True certifies a printable layout.
    """
    if radius < 1 or rounds < 0 or count < 1:
        raise ValueError("expected positive radius and band count, nonnegative rounds")
    rng = np.random.default_rng(0)
    best = ps.copy()
    trace = []
    for step in range(rounds + 1):
        trial = _step(g, best, count, radius, rng) if step else best
        errors = conflicts(g, trial, count)
        overlap = sum(errors.values())
        if step and overlap >= trace[-1]["overlap"]:
            trace.append({**trace[-1], "round": step})
            continue
        best = trial
        if not errors:
            validate_layout(g, best, (1 << count) - 1)
        trace.append(
            {
                "round": step,
                "overlap": overlap,
                "pairs": len({(i, j) for i, j, _ in errors}),
                "moved": sum(a != b for a, b in zip(ps, best, strict=True)),
                "valid": not errors,
            }
        )
        if not errors:
            break
    return best, trace
