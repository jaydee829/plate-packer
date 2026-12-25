"""Measure residual mesh contacts by fixed-angle XY translations."""

from math import hypot
from pathlib import Path

import numpy as np

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.mesh_refine import Offset, PairDistances, _pair_distances
from plate_packer.packer import Placement, legal_placement_map


def _disk(radius: int) -> list[Offset]:
    if radius < 1:
        raise ValueError("Expected a positive search radius")
    axis = range(-radius, radius + 1)
    return sorted(
        ((y, x) for y in axis for x in axis if y * y + x * x <= radius * radius),
        key=lambda p: p[0] ** 2 + p[1] ** 2,
    )


def _inspect(
    ps: list[Placement],
    i: int,
    j: int,
    masks: list[np.ndarray],
    border: np.ndarray,
    disk: list[Offset],
    res: float,
    gap: float,
    distances: PairDistances,
) -> dict:
    values = distances(i, j, disk)
    if values[0] != 0:
        raise ValueError(f"Expected contact between {ps[i].piece} and {ps[j].piece}")
    separated = [s for s, d in zip(disk, values, strict=True) if d > 0]
    clear = [s for s, d in zip(disk, values, strict=True) if d >= gap]
    movers = []
    for k, sign in ((i, 1), (j, -1)):
        p = ps[k]
        # The opposite endpoint sees the negated relative motion. Border
        # feasibility and all other pair distances depend on who moves.
        legal = legal_placement_map(border, masks[k])
        options = [
            (sign * y, sign * x)
            for y, x in clear
            if 0 <= p.row + sign * y < len(legal)
            and 0 <= p.col + sign * x < legal.shape[1]
            and legal[p.row + sign * y, p.col + sign * x]
        ]
        blocked: list[list[int]] = [[] for _ in options]
        if options:
            for other, q in enumerate(ps):
                if other in (i, j):
                    continue
                for hits, d in zip(blocked, distances(k, other, options), strict=True):
                    if d < gap:
                        hits.append(q.piece)
        # Keep the shortest suggestion per distinct set of required removals.
        best: dict[tuple[int, ...], dict] = {}
        for (y, x), hits in zip(options, blocked, strict=True):
            key = tuple(sorted(hits))
            if key not in best:
                best[key] = dict(dy_px=y, dx_px=x, travel_mm=hypot(y, x) * res, blockers=list(key))
        candidates = sorted(best.values(), key=lambda c: (len(c["blockers"]), c["travel_mm"]))
        movers.append(dict(piece=p.piece, legal_offsets=len(options), candidates=candidates))
    return dict(
        plate=ps[i].plate + 1,
        i=ps[i].piece,
        j=ps[j].piece,
        separate_mm=hypot(*separated[0]) * res if separated else None,
        clear_mm=hypot(*clear[0]) * res if clear else None,
        movers=movers,
    )


def inspect_contacts(
    files: list[Path],
    layout: list[Placement],
    cfg: PackConfig,
    cache: Path,
    g: Geometry,
    pairs: list[tuple[int, int]],
    radius: int,
) -> list[dict]:
    """Measure sampled XY separation and suggest fixed-neighbor ejections.

    The pair-only minima ignore borders. Candidate moves include hard
    borders and name every other neighbor below the requested spacing.
    No displaced neighbor is reinserted or certified by this diagnostic.
    """
    disk = _disk(radius)
    positions = {p.piece: p for p in layout}
    if cfg.spacing_mm <= 0 or set(positions) != set(range(len(files))) or len(layout) != len(files):
        raise ValueError("Expected a complete layout and positive spacing")
    targets: dict[int, list[tuple[int, int]]] = {}
    for i, j in pairs:
        if i == j or positions[i].plate != positions[j].plate:
            raise ValueError("Contacts must be distinct pieces on the same plate")
        targets.setdefault(positions[i].plate, []).append((i, j))
    rows = []
    for plate, edges in targets.items():
        ps = [p for p in layout if p.plate == plate]
        ids = {p.piece: k for k, p in enumerate(ps)}
        masks = [g.full[p.piece][p.angle] for p in ps]
        distances = _pair_distances(files, ps, cfg, cache)
        for i, j in edges:
            rows.append(
                _inspect(
                    ps,
                    ids[i],
                    ids[j],
                    masks,
                    g.border,
                    disk,
                    cfg.working_res_mm,
                    cfg.spacing_mm,
                    distances,
                )
            )
        # Release this plate before the next query allocates its triangle arrays.
        del distances
    return rows
