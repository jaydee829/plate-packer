"""Coarse beam search over partial insertion orders with raster legality."""

from collections.abc import Callable
from heapq import nsmallest

import numpy as np

from plate_packer.bands import BandPlate, Variants
from plate_packer.packer import (
    Placement,
    _best_spot,
    _best_spot_bounded,
    _chooser_flag,
    contact_ring,
)

Plan = tuple[Placement, ...]


def partial_beam(
    order: list[int],
    border: np.ndarray,
    prerotated: Variants,
    *,
    width: int,
    choose: Callable,
    boundary: Variants | None = None,
    bands: Variants | None = None,
    edge_weight: float = 1.0,
    nest_alpha: float = 0.0,
    expired: Callable[[], bool] | None = None,
) -> list[tuple[list[int], list[Placement]]]:
    """Branch on the next two pieces and keep up to width distinct layouts.

    Each child extends a frozen prefix by exactly one first-fit insertion.
    Return completed orders and their placements, or no candidates on timeout.
    """
    if type(width) is not int or width < 1:
        raise ValueError("partial beam width must be a positive integer")
    if sorted(order) != list(range(len(prerotated))):
        raise ValueError("order must be a permutation of all piece indices")
    full = boundary if boundary is not None else prerotated
    fused = [
        any(not np.array_equal(m, full[i][a]) for a, m in v.items())
        for i, v in enumerate(prerotated)
    ]
    areas = [int(v.get(0.0, next(iter(v.values()))).sum()) for v in prerotated]

    def rank(plan: Plan) -> tuple[int, int, int]:
        # Penalize wasted space behind each plate's right edge. Crediting
        # packed area prevents easy small pieces from winning by width alone.
        ends: dict[int, int] = {}
        area = 0
        for p in plan:
            ends[p.plate] = max(ends.get(p.plate, 0), p.col + full[p.piece][p.angle].shape[1])
            area += areas[p.piece]
        return len(ends), sum(ends.values()) * border.shape[0] - area, -area

    def extend(plan: Plan, i: int) -> Placement:
        rings = (
            {a: contact_ring(m) for a, m in prerotated[i].items()}
            if _chooser_flag(choose, "uses_contact")
            else None
        )
        # Only one scratch plate is live per insertion. Keeping grids in beam
        # nodes would multiply peak memory by width, plate count and Z fields.
        for idx in range(max((p.plate for p in plan), default=-1) + 2):
            occupied = np.zeros_like(border)
            bodies = np.zeros_like(border)
            strict = np.zeros_like(border)
            rafts = np.zeros_like(border)
            z = (
                BandPlate(border.shape, next(iter(bands[i].values())).dtype)
                if bands is not None
                else None
            )
            for p in plan:
                if p.plate != idx:
                    continue
                body = prerotated[p.piece][p.angle]
                mask = full[p.piece][p.angle]
                region = np.s_[p.row : p.row + len(mask), p.col : p.col + mask.shape[1]]
                occupied[region] |= mask
                if fused[p.piece]:
                    bodies[region] |= body
                    rafts[region] |= mask
                else:
                    strict[region] |= mask
                if z is not None and bands is not None:
                    z.add(bands[p.piece][p.angle], body, fused[p.piece], p.row, p.col)
            if boundary is None and bands is None:
                target = _best_spot(occupied | border, prerotated[i], rings, choose, edge_weight)
            else:
                target = _best_spot_bounded(
                    bodies,
                    strict,
                    occupied,
                    rafts,
                    fused[i],
                    border,
                    prerotated[i],
                    full[i],
                    rings,
                    choose,
                    edge_weight,
                    nest_alpha,
                    z,
                    bands[i] if bands is not None else None,
                )
            if target is not None:
                (row, col), angle, score = target
                return Placement(i, idx, row, col, angle, score)
        raise ValueError(f"piece {i} does not fit an empty plate at any rotation")

    beam: list[Plan] = [()]
    for _ in order:
        children: dict[tuple[tuple[int, int, int, int, float], ...], Plan] = {}
        for plan in beam:
            placed = {p.piece for p in plan}
            for i in [i for i in order if i not in placed][:2]:
                if expired is not None and expired():
                    return []
                child = (*plan, extend(plan, i))
                # The same geometry can have different historical contact scores.
                signature = tuple(sorted((p.piece, p.plate, p.row, p.col, p.angle) for p in child))
                children.setdefault(signature, child)
        beam = nsmallest(width, children.values(), key=rank)
    return [([p.piece for p in plan], sorted(plan, key=lambda p: p.piece)) for plan in beam]
