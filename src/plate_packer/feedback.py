"""Iterative plate repair with penalties for repeated same-height collisions."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random

import cv2
import numpy as np

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.packer import Placement, legal_placement_map

Key = tuple[int, int, int]
MAX_PENALTY = 8


def _penalize(penalties: Counter[Key], errors: dict[Key, int]) -> None:
    key = max(errors, key=lambda k: errors[k] / (1 + penalties[k]))
    penalties[key] = min(MAX_PENALTY, penalties[key] + 1)


def conflicts(g: Geometry, ps: list[Placement], count: int) -> dict[Key, int]:
    """Measure shared pixels per pair and band by direct raster intersection."""
    out = {}
    fused = [g.fused(i) for i in range(len(g.fields))]
    for p, q in combinations(sorted(ps, key=lambda x: x.piece), 2):
        if p.plate != q.plate:
            continue
        i, j = p.piece, q.piece
        a, b = g.fields[i][p.angle], g.fields[j][q.angle]
        y, x = max(p.row, q.row), max(p.col, q.col)
        h = min(p.row + len(a), q.row + len(b)) - y
        w = min(p.col + a.shape[1], q.col + b.shape[1]) - x
        if min(h, w) <= 0:
            continue
        u = np.s_[y - p.row : y - p.row + h, x - p.col : x - p.col + w]
        v = np.s_[y - q.row : y - q.row + h, x - q.col : x - q.col + w]
        shared = a[u] & b[v]
        if fused[i] and fused[j]:
            shared *= (g.bodies[i][p.angle][u] != 0) & (g.bodies[j][q.angle][v] != 0)
        if shared.any():
            for k in range(count):
                n = int(np.count_nonzero(shared & (1 << k)))
                if n:
                    out[i, j, 1 << k] = n
    return out


def _move(
    g: Geometry,
    ps: list[Placement],
    p: Placement,
    plates: int,
    count: int,
    penalties: Counter[Key],
    rng: Random,
    initial: bool,
    *,
    construct: bool = False,
    fixed: bool = False,
) -> Placement | None:
    i = p.piece
    angles = list(g.full[i])
    if not construct:
        rng.shuffle(angles)
    if not initial:
        angles = [p.angle, *[a for a in angles if a != p.angle][:5]]
    order = [p.plate] if fixed else list(range(plates))
    if not construct:
        rng.shuffle(order)
    best = None
    minimum = float("inf")
    fused = [g.fused(j) for j in range(len(g.fields))]
    for idx in order:
        # Separate boards preserve the full vs body rule. Addition keeps each
        # pair's penalty even when two residents temporarily overlap.
        boards: dict[tuple[int, bool], np.ndarray] = {}
        for q in ps:
            j = q.piece
            if q.plate != idx or i == j:
                continue
            body = fused[i] and fused[j]
            field = g.fields[j][q.angle]
            if body:
                field = field * (g.bodies[j][q.angle] != 0)
            h, w = field.shape
            for k in range(count):
                bit = 1 << k
                mask = (field & bit) != 0
                if not mask.any():
                    continue
                if (bit, body) not in boards:
                    boards[bit, body] = np.zeros(g.border.shape, np.float32)
                weight = (8 if k == 0 else 4) + penalties[min(i, j), max(i, j), bit]
                boards[bit, body][q.row : q.row + h, q.col : q.col + w] += weight * mask
        for angle in angles:
            full = g.full[i][angle]
            h, w = full.shape
            if h > len(g.border) or w > g.border.shape[1]:
                continue
            # OpenCV returns float32 per band. Preserve unit differences
            # when the sum of rounded correlations exceeds 2**24.
            cost = np.zeros((len(g.border) - h + 1, g.border.shape[1] - w + 1), np.float64)
            if g.border.any():
                cost[~legal_placement_map(g.border, full)] = np.inf
            for (bit, body), board in boards.items():
                plane = g.plane(i, angle, bit, body)
                if plane.any():
                    cost += np.rint(
                        cv2.matchTemplate(board, plane.astype(np.float32), cv2.TM_CCORR)
                    )
            value = cv2.minMaxLoc(cost)[0]
            if value < minimum:
                ties = np.flatnonzero(cost == value)
                row, col = divmod(int(ties[0] if construct else rng.choice(ties)), cost.shape[1])
                best = Placement(i, idx, row, col, angle)
                minimum = value
                if value == 0:
                    return best
    return best


def _translations(
    g: Geometry,
    p: Placement,
    neighbors: list[Placement],
    count: int,
    penalties: Counter[Key],
    radius: int,
) -> np.ndarray:
    """Score translations against fixed neighbors, including off-plate offsets."""
    i = p.piece
    h, w = g.full[i][p.angle].shape
    shape = (h + 2 * radius, w + 2 * radius)
    costs = np.zeros((2 * radius + 1, 2 * radius + 1), np.float64)
    fused = g.fused(i)
    for q in neighbors:
        if q.plate != p.plate:
            continue
        j = q.piece
        y, x = q.row - p.row + radius, q.col - p.col + radius
        hh, ww = g.full[j][q.angle].shape
        r, c = max(y, 0), max(x, 0)
        end_r, end_c = min(shape[0], y + hh), min(shape[1], x + ww)
        if end_r <= r or end_c <= c:
            continue
        body = fused and g.fused(j)
        for k in range(count):
            bit = 1 << k
            window = g.plane(j, q.angle, bit, body)[r - y : end_r - y, c - x : end_c - x]
            if not window.any():
                continue
            template = g.plane(i, p.angle, bit, body)
            if not template.any():
                continue
            board = np.zeros(shape, np.uint8)
            board[r:end_r, c:end_c] = window
            weight = (8 if k == 0 else 4) + penalties[min(i, j), max(i, j), bit]
            costs += weight * np.rint(
                cv2.matchTemplate(board, template.astype(np.uint8), cv2.TM_CCORR)
            )
    return costs


def _orientations(g: Geometry, p: Placement) -> list[Placement]:
    """Center the adjacent circular angle variants on the current full canvas."""
    variants = g.full[p.piece]
    angles = sorted(variants)
    index = angles.index(p.angle)
    h, w = variants[p.angle].shape
    poses = [p]
    for step in (-1, 1):
        angle = angles[(index + step) % len(angles)]
        if angle == p.angle or angle == poses[-1].angle:
            continue
        hh, ww = variants[angle].shape
        # A change in canvas parity puts the exact center between cells.
        # Start at the nearest cell and search neighboring translations.
        poses.append(
            replace(
                p, angle=angle, row=p.row + round((h - hh) / 2), col=p.col + round((w - ww) / 2)
            )
        )
    return poses


def _joint_move(
    g: Geometry,
    layout: list[Placement],
    a: Placement,
    b: Placement,
    count: int,
    penalties: Counter[Key],
    radius: int = 12,
    rotate: bool = False,
) -> tuple[Placement, Placement] | None:
    """Improve both poses together on one plate, allowing rotation in place."""
    others = [p for p in layout if p.piece not in (a.piece, b.piece)]

    y, x = np.indices((2 * radius + 1, 2 * radius + 1)) - radius

    def options(original: Placement) -> list[tuple[Placement, np.ndarray, np.ndarray, np.ndarray]]:
        result = []
        for p in _orientations(g, original) if rotate else [original]:
            full = g.full[p.piece][p.angle]
            h, w = full.shape
            r, c = p.row + y, p.col + x
            valid = (r >= 0) & (c >= 0) & (r + h <= len(g.border)) & (c + w <= g.border.shape[1])
            if valid.any() and g.border.any():
                valid[valid] = legal_placement_map(g.border, full)[r[valid], c[valid]]
            if p.angle == original.angle and not valid[radius, radius]:
                return []
            if valid.any():
                costs = _translations(g, p, others, count, penalties, radius)
                result.append((p, y[valid], x[valid], costs[valid]))
        return result

    best = None
    minimum = float("inf")
    b_options = options(b)
    for pa, ay, ax, ac in options(a):
        for pb, by, bx, bc in b_options:
            # Only relative displacement determines mutual cost for a fixed
            # angle pair. The original orientations are always scored first.
            mutual = _translations(g, pa, [pb], count, penalties, 2 * radius)
            cost = (
                ac[:, None]
                + bc
                + mutual[ay[:, None] - by + 2 * radius, ax[:, None] - bx + 2 * radius]
            )
            az = (ay == 0) & (ax == 0) & (pa.angle == a.angle)
            bz = (by == 0) & (bx == 0) & (pb.angle == b.angle)
            if az.any() and bz.any():
                minimum = cost[az, bz].item()
            cost[az, :] = np.inf
            cost[:, bz] = np.inf
            u, v = np.unravel_index(cost.argmin(), cost.shape)
            if cost[u, v] < minimum:
                minimum = float(cost[u, v])
                best = (
                    replace(pa, row=pa.row + int(ay[u]), col=pa.col + int(ax[u]), contact=0.0),
                    replace(pb, row=pb.row + int(by[v]), col=pb.col + int(bx[v]), contact=0.0),
                )
                if minimum == 0:
                    return best
    return best


def repair(
    g: Geometry,
    baseline: list[Placement],
    count: int,
    *,
    steps: int,
    seed: int,
    feedback: bool = True,
    reverse: bool = False,
    joint: bool = False,
    rotate: bool = False,
) -> tuple[list[Placement], list[dict]]:
    """Try to empty the final plate, retaining only complete legal improvements.

    Start each overflow piece in the lowest band. Later sweeps use every
    band and increase penalties for recurring conflicts before relocating
    their endpoints. The step budget and pair penalties carry across
    insertions because the same residents remain on the target plates.
    Joint trials spend two moves even if no simultaneous shift improves cost.
    With rotate enabled each endpoint may also use an adjacent orientation.
    """
    if rotate and not joint:
        raise ValueError("rotation requires joint moves")
    bits = (1 << count) - 1
    validate_layout(g, baseline, bits)
    last = max(p.plate for p in baseline)
    if last == 0 or steps <= 0:
        return baseline, []
    rng = Random(seed)
    ps = {p.piece: p for p in baseline}
    incumbent = baseline
    history: list[dict] = []
    penalties: Counter[Key] = Counter()
    moves = 0
    overflow = [p for p in baseline if p.plate == last]
    for incoming in sorted(overflow, key=lambda p: p.piece, reverse=reverse):
        best = float("inf")
        stalled = 0
        i = incoming.piece
        candidate = _move(g, list(ps.values()), incoming, last, 1, penalties, rng, True)
        if candidate is None:
            return incumbent, history
        ps[i] = candidate
        previous = i
        while True:
            layout = list(ps.values())
            errors = conflicts(g, layout, count)
            overlap = [
                sum(n for (_, _, b), n in errors.items() if b == 1 << k) for k in range(count)
            ]
            history.append(
                dict(step=moves, incoming=i, moved=previous, overlap=overlap, pairs=len(errors))
            )
            if not errors:
                validate_layout(g, layout, bits)
                incumbent = layout
                break
            if moves >= steps:
                return incumbent, history
            # Let ordinary descent run before changing a single pair's price.
            # Penalizing every active pair can swamp the original band weights.
            loss = sum(overlap) + overlap[0]
            if loss < best:
                best, stalled = loss, 0
            else:
                stalled += 1
            if stalled >= 8 and (feedback or joint):
                if feedback:
                    _penalize(penalties, errors)
                stalled = 0
                if joint and steps - moves >= 2:
                    weights: Counter[tuple[int, int]] = Counter()
                    for (a, b, bit), n in errors.items():
                        weights[a, b] += n * ((8 if bit == 1 else 4) + penalties[a, b, bit])
                    a, b = rng.choices(list(weights), list(weights.values()))[0]
                    pair = _joint_move(g, layout, ps[a], ps[b], count, penalties, rotate=rotate)
                    history[-1]["joint"] = dict(pieces=[a, b], accepted=pair is not None)
                    if rotate:
                        history[-1]["joint"]["rotated"] = [
                            p.piece for p in (pair or ()) if p.angle != ps[p.piece].angle
                        ]
                    if pair is not None:
                        ps[a], ps[b] = pair
                        previous = b
                    moves += 2
                    continue
            scores: Counter[int] = Counter()
            for key, n in errors.items():
                a, b, _ = key
                scores[a] += n
                scores[b] += n
            candidates = [j for j in scores if j != previous]
            j = rng.choices(candidates, [scores[c] for c in candidates])[0]
            candidate = _move(g, layout, ps[j], last, count, penalties, rng, False)
            if candidate is None:
                return incumbent, history
            ps[j] = candidate
            previous = j
            moves += 1
    return incumbent, history
