"""Iterative plate repair with penalties for repeated same-height collisions."""

from collections import Counter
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
) -> Placement | None:
    i = p.piece
    angles = list(g.full[i])
    rng.shuffle(angles)
    if not initial:
        angles = [p.angle, *[a for a in angles if a != p.angle][:5]]
    order = list(range(plates))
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
                row, col = divmod(int(rng.choice(ties)), cost.shape[1])
                best = Placement(i, idx, row, col, angle)
                minimum = value
                if value == 0:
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
) -> tuple[list[Placement], list[dict]]:
    """Try to empty the final plate, retaining only complete legal improvements.

    Start each overflow piece in the lowest band. Later sweeps use every
    band and increase penalties for recurring conflicts before relocating
    their endpoints. The step budget and pair penalties carry across
    insertions because the same residents remain on the target plates.
    """
    bits = (1 << count) - 1
    validate_layout(g, baseline, bits)
    last = max(p.plate for p in baseline)
    if last == 0 or steps <= 0:
        return baseline, []
    rng = Random(seed)
    ps = {p.piece: p for p in baseline}
    incumbent = baseline
    history = []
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
            if feedback and stalled >= 8:
                _penalize(penalties, errors)
                stalled = 0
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
