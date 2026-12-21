"""Find small sets of residents blocking joint last-plate placements."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from plate_packer.bands import Variants
from plate_packer.packer import Placement


def _pool(field: np.ndarray, step: int) -> np.ndarray:
    if step == 1:
        return field
    rows = np.bitwise_or.reduceat(field, np.arange(0, len(field), step), axis=0)
    return np.bitwise_or.reduceat(rows, np.arange(0, field.shape[1], step), axis=1)


def _hits(canvas: np.ndarray, stamp: np.ndarray) -> np.ndarray:
    """Count shared coarse cells per band at every contained anchor."""
    scores = np.zeros(tuple(np.subtract(canvas.shape, stamp.shape) + 1), np.float32)
    for k in range(min(int(canvas.max()), int(stamp.max())).bit_length()):
        a = ((canvas & (1 << k)) != 0).astype(np.uint8)
        b = ((stamp & (1 << k)) != 0).astype(np.uint8)
        if a.any() and b.any():
            scores += cv2.matchTemplate(a, b, cv2.TM_CCORR)
    return np.rint(scores)


@dataclass
class _Masks:
    full: Variants
    body: Variants
    fused: list[bool]
    bands: Variants | None

    def field(self, p: Placement, other_fused: bool) -> np.ndarray:
        body_only = self.fused[p.piece] and other_fused
        if self.bands is None:
            mask = (self.body if body_only else self.full)[p.piece][p.angle]
            return (mask != 0).astype(np.uint8)
        z = self.bands[p.piece][p.angle]
        return z * (self.body[p.piece][p.angle] != 0) if body_only else z

    def collide(self, p: Placement, q: Placement) -> bool:
        if p.plate != q.plate:
            return False
        a = self.field(p, self.fused[q.piece])
        b = self.field(q, self.fused[p.piece])
        y, x = q.row - p.row, q.col - p.col
        r, c = max(0, y), max(0, x)
        h, w = min(len(a), y + len(b)) - r, min(a.shape[1], x + b.shape[1]) - c
        return (
            h > 0
            and w > 0
            and bool((a[r : r + h, c : c + w] & b[r - y : r - y + h, c - x : c - x + w]).any())
        )


def _options(
    piece: int, keep: list[Placement], last: int, border: np.ndarray, masks: _Masks
) -> dict[tuple[int, ...], list[Placement]]:
    # Pool after positioning residents so off-grid origins cannot shift a blocker.
    step = max(1, max(border.shape) // 128)
    edge = _pool((border != 0).astype(np.uint8), step)
    residents = defaultdict(list)
    for q in keep:
        field = masks.field(q, masks.fused[piece])
        canvas = np.zeros(border.shape, field.dtype)
        canvas[q.row : q.row + len(field), q.col : q.col + field.shape[1]] = field
        residents[q.plate].append((q, _pool(canvas, step)))
    candidates = defaultdict(list)
    # Encode up to two resident IDs in one integer per anchor. Zero is empty.
    base = len(masks.full) + 1
    for angle, full in masks.full[piece].items():
        h, w = full.shape
        if h > border.shape[0] or w > border.shape[1]:
            continue
        origin = Placement(piece, 0, 0, 0, angle)
        stamps = {f: _pool(masks.field(origin, f), step) for f in (False, True)}
        frame = _pool((full != 0).astype(np.uint8), step)
        shape = ((border.shape[0] - h) // step + 1, (border.shape[1] - w) // step + 1)
        valid = (
            _hits(edge, frame)[: shape[0], : shape[1]] == 0 if edge.any() else np.ones(shape, bool)
        )
        for plate in range(last):
            count = np.zeros(shape, np.int32)
            ids = np.zeros(shape, np.int64)
            cost = np.zeros(shape, np.float32)
            for resident, canvas in residents[plate]:
                overlap = _hits(canvas, stamps[masks.fused[resident.piece]])[: shape[0], : shape[1]]
                hit = overlap > 0
                ids[hit & (count < 2)] = ids[hit & (count < 2)] * base + resident.piece + 1
                count += hit
                cost += overlap
            rows, cols = np.nonzero(valid & (count <= 2))
            keys = ids[rows, cols]
            # Sample both a grazing and a deep overlap for each blocker set.
            order = np.lexsort((cost[rows, cols], keys))
            if not len(order):
                continue
            breaks = np.flatnonzero(np.diff(keys[order])) + 1
            for idx in np.unique(
                np.r_[order[np.r_[0, breaks]], order[np.r_[breaks, len(order)] - 1]]
            ):
                r, c = int(rows[idx]), int(cols[idx])
                blockers = tuple(i - 1 for i in divmod(int(keys[idx]), base) if i)
                p = Placement(piece, plate, r * step, c * step, angle)
                candidates[blockers].append((float(cost[r, c]), p))
    by_id = {q.piece: q for q in keep}
    refined = defaultdict(list)
    for ids, samples in candidates.items():
        for cost, p in sorted(samples, key=lambda x: x[0])[:6]:
            actual = tuple(i for i in ids if masks.collide(p, by_id[i]))
            refined[actual].append((cost, p))
    return {k: [p for _, p in sorted(v, key=lambda x: x[0])[:6]] for k, v in refined.items()}


_MAX_ARRANGEMENTS = 4


def _diverse_plans(plans: list[list[Placement]]) -> list[list[Placement]]:
    """Keep the first plan, then favor changes to several incoming poses."""
    remaining = list(dict.fromkeys(tuple(plan) for plan in plans))
    selected: list[tuple[Placement, ...]] = []

    def distance(plan: tuple[Placement, ...]) -> tuple[int, int]:
        # Changing the same arrival repeatedly can leave the other gaps
        # untouched. Prefer more changed poses, then larger anchor shifts.
        return min(
            (
                sum(p != q for p, q in zip(plan, other, strict=True)),
                sum(
                    abs(p.row - q.row) + abs(p.col - q.col)
                    for p, q in zip(plan, other, strict=True)
                ),
            )
            for other in selected
        )

    while remaining and len(selected) < _MAX_ARRANGEMENTS:
        choice = max(remaining, key=distance) if selected else remaining[0]
        selected.append(choice)
        remaining.remove(choice)
    return [list(plan) for plan in selected]


def group_plans(
    keep: list[Placement],
    movers: list[Placement],
    last: int,
    border: np.ndarray,
    full: Variants,
    body: Variants,
    fused: list[bool],
    bands: Variants | None,
    area: list[int],
    limit: int,
) -> Iterator[tuple[list[Placement], list[Placement]]]:
    """Yield up to four arrangements per group. Limit counts distinct blocker sets."""
    if limit <= 0:
        return
    masks = _Masks(full, body, fused, bands)

    def rank(ids: tuple[int, ...]) -> tuple[int, int, int, tuple[int, ...]]:
        sizes = [area[i] for i in ids]
        return len(ids), sum(sizes), max(sizes, default=0), ids

    partial: dict[tuple[int, ...], list[list[Placement]]] = {(): [[]]}
    for mover in movers:
        options = _options(mover.piece, keep, last, border, masks)
        combined: dict[tuple[int, ...], list[list[Placement]]] = defaultdict(list)
        for old, plans in partial.items():
            for blockers, anchors in options.items():
                ids = tuple(sorted(set(old).union(blockers)))
                if len(ids) > 2:
                    continue
                for plan in plans:
                    for p in anchors:
                        if not any(masks.collide(p, q) for q in plan):
                            combined[ids].append([*plan, p])
        partial = {k: _diverse_plans(combined[k]) for k in sorted(combined, key=rank)}
        if not partial:
            return
    tried = 0
    for ids, plans in partial.items():
        if not ids:
            continue
        fixed = [q for q in keep if q.piece not in ids]
        displaced = [q for q in keep if q.piece in ids]
        sent = False
        for plan in plans:
            # Recheck against every resident independently of coarse discovery.
            actual = {q.piece for q in keep if any(masks.collide(p, q) for p in plan)}
            if actual != set(ids):
                continue
            if any(
                ((border[p.row : p.row + len(m), p.col : p.col + m.shape[1]] != 0) & (m != 0)).any()
                for p in plan
                for m in [full[p.piece][p.angle]]
            ):
                continue
            yield fixed + plan, displaced
            sent = True
        if sent:
            tried += 1
            if tried >= limit:
                return
