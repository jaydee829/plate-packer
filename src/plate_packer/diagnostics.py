"""Independent height-band relaxations for diagnosing a packing problem."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from plate_packer.bands import BandPlate, Variants, band_legal
from plate_packer.packer import Placement, bottom_left, contact_first, legal_placement_map, pack


@dataclass
class Geometry:
    """Rotated body, full and world-Z rasters in a shared placement frame."""

    bodies: Variants
    full: Variants
    fields: Variants
    border: np.ndarray

    def fused(self, i: int) -> bool:
        """Use the job's fusion decision even for a slab without raft pixels."""
        return any(not np.array_equal(m, self.full[i][a]) for a, m in self.bodies[i].items())

    def plane(self, i: int, angle: float, bit: int, body_only: bool = False) -> np.ndarray:
        """Return the selected band on the original full-shadow canvas."""
        mask = (self.fields[i][angle] & bit) != 0
        if body_only:
            mask &= self.bodies[i][angle] != 0
        return mask


def area_bound(g: Geometry, bit: int) -> tuple[int, int]:
    """Return mandatory pixel area and its plate lower bound over allowed angles.

    Fused bodies must clear one another, and strict pieces must clear even
    the rafts. Ignoring fusible raft material can only weaken the bound.
    """
    capacity = g.border.size - int(np.count_nonzero(g.border))
    if capacity <= 0:
        raise ValueError("no usable plate area")
    total = 0
    for i, variants in enumerate(g.fields):
        fused = g.fused(i)
        total += min(int(g.plane(i, a, bit, fused).sum()) for a in variants)
    return total, (total + capacity - 1) // capacity


def cross_conflicts(g: Geometry, layout: list[Placement], bit: int) -> list[tuple[int, int]]:
    """List colliding pairs in a target band, preserving all original poses."""
    result = []
    fused = [g.fused(i) for i in range(len(g.fields))]
    for p, q in combinations(layout, 2):
        if p.plate != q.plate:
            continue
        body_only = fused[p.piece] and fused[q.piece]
        a = g.plane(p.piece, p.angle, bit, body_only)
        b = g.plane(q.piece, q.angle, bit, body_only)
        y, x = q.row - p.row, q.col - p.col
        r, c = max(0, y), max(0, x)
        h, w = min(len(a), y + len(b)) - r, min(a.shape[1], x + b.shape[1]) - c
        if (
            h > 0
            and w > 0
            and (a[r : r + h, c : c + w] & b[r - y : r - y + h, c - x : c - x + w]).any()
        ):
            result.append((p.piece, q.piece))
    return result


def legal_counts(
    g: Geometry, residents: list[Placement], piece: int, plates: int, count: int
) -> tuple[list[int], int]:
    """Count legal plate, angle and anchor tuples per band and in their intersection."""
    counts = [0] * count
    joint = 0
    fused = g.fused(piece)
    for idx in range(plates):
        board = BandPlate(g.border.shape, np.dtype(np.uint16))
        for p in residents:
            if p.plate == idx and p.piece != piece:
                board.add(
                    g.fields[p.piece][p.angle],
                    g.bodies[p.piece][p.angle],
                    g.fused(p.piece),
                    p.row,
                    p.col,
                )
        for angle, full in g.full[piece].items():
            h, w = full.shape
            if h > g.border.shape[0] or w > g.border.shape[1]:
                continue
            inside = (
                legal_placement_map(g.border, full)
                if g.border.any()
                else np.ones((len(g.border) - h + 1, g.border.shape[1] - w + 1), bool)
            )
            possible = inside.copy()
            for k in range(count):
                bit = 1 << k
                occupied = board.strict if fused else board.all_full
                legal = band_legal((occupied & bit) != 0, g.plane(piece, angle, bit))
                if fused:
                    legal &= band_legal((board.bodies & bit) != 0, g.plane(piece, angle, bit, True))
                legal &= inside
                counts[k] += int(legal.sum())
                possible &= legal
            joint += int(possible.sum())
    return counts, joint


def solve_band(g: Geometry, bit: int, orders: list[list[int]]) -> list[Placement]:
    """Pack active pieces in one band while enforcing full plate boundaries."""
    planes = [{a: g.plane(i, a, bit).astype(np.uint8) for a in v} for i, v in enumerate(g.fields)]
    masks = [v[0.0] for v in planes]
    active = {i for i, m in enumerate(masks) if m.any()}
    if not active:
        return []

    def rank(ps: list[Placement]) -> tuple[int, int, int]:
        last = max(p.plate for p in ps)
        spill = [p for p in ps if p.plate == last]
        return last, len(spill), sum(int(masks[p.piece].sum()) for p in spill)

    candidates = []
    for j, order in enumerate(orders):
        if set(order) != active or len(order) != len(active):
            raise ValueError("expected one entry per active piece")
        candidates.append(
            pack(
                masks,
                g.border.shape,
                plate_mask=g.border,
                prerotated=g.bodies,
                boundary=g.full,
                bands=planes,
                order=order,
                validate=False,
                choose=bottom_left if j % 2 == 0 else contact_first,
            )
        )
    return min(candidates, key=rank)


def validate_layout(g: Geometry, layout: list[Placement], bits: int) -> None:
    """Replay every active piece once on the fine grid with the selected bands."""
    active = [i for i, v in enumerate(g.fields) if (v[0.0] & bits).any()]
    if sorted(p.piece for p in layout) != active:
        raise ValueError("missing or repeated pieces")
    for idx in {p.plate for p in layout}:
        board = BandPlate(g.border.shape, np.dtype(np.uint16))
        for p in layout:
            if p.plate != idx:
                continue
            i, a, y, x = p.piece, p.angle, p.row, p.col
            full = g.full[i][a]
            h, w = full.shape
            if (
                min(idx, y, x) < 0
                or y + h > len(g.border)
                or x + w > g.border.shape[1]
                or (g.border[y : y + h, x : x + w] & (full != 0)).any()
            ):
                raise ValueError("out of bounds")
            board.add(g.fields[i][a] & bits, g.bodies[i][a], g.fused(i), y, x)
