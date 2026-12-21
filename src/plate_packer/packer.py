"""Greedy plate packing: FFT-correlation legality, pluggable placement, spillover."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import fftconvolve

from plate_packer.bands import BandCollision, BandPlate, Variants
from plate_packer.loading import conservative_downsample

# Correlation of two 0/1 masks is >= 1 wherever they truly overlap; FFT noise
# is orders of magnitude below 0.5.
_OVERLAP_THRESHOLD = 0.5


@dataclass(frozen=True)
class Placement:
    piece: int  # index into the input piece list
    plate: int  # 0-based plate number
    row: int  # anchor (top-left) of the rotated mask on the plate
    col: int
    angle: float  # degrees CCW
    # chosen anchor's placement score: raw contact pixels when nest_alpha == 0,
    # the (1-a)*contact + a*nest blend when nest_alpha > 0, 0.0 under bottom_left
    contact: float = 0.0


def pack(
    pieces,
    plate_shape,
    rotations=1,
    plate_mask=None,
    choose=None,
    prerotated=None,
    order=None,
    validate=True,
    edge_weight=1.0,
    nest_alpha=0.0,
    boundary=None,
    bands: Variants | None = None,
):
    """Greedy-pack piece masks onto plates; spill to a new plate when full.

    plate_mask pre-encodes unusable plate regions as occupied pixels.
    prerotated (list of {angle: mask}) skips per-call rotation; order
    overrides the largest-area-first insertion order; validate=False skips
    the every-piece-fits-an-empty-plate check (improve() validates once).
    edge_weight scales the plate-border contact score (see contact_map).
    nest_alpha blends a nesting reward into the contact score on the raft-
    fusion path: score = (1-a)*contact_norm + a*nest_norm, where nest counts
    a fused candidate's full-mask overlap with placed fused fulls (the legal
    shared area, ADR-015). 0.0 (default) keeps raw contact scoring; ignored
    on the single-mask path and under bottom_left. Must be in [0, 1]: above 1
    the blended score can go negative on a legal anchor, colliding with
    contact_first's -1.0 illegal-anchor sentinel and silently returning an
    illegal (overlapping) anchor.
    boundary (per-piece list of {angle: full_rot}, parallel to prerotated's
    {angle: body_rot}, both sharing a canvas per angle) switches to raft-fusion
    collision (ADR-015): pieces whose body differs from their full (gate-
    accepted cut) may nest bodies over each other's rafts; body == full pieces
    keep strict full-shadow collision. Plate-boundary/dead-margin and the
    empty-plate fit check always use the full. When None the single-mask path
    below runs unchanged. bands supplies full-shadow Z bits per rotated
    pixel in that same frame, with a common bit assignment for all pieces.
    When bands are supplied without boundary, the rotated pieces are the full
    outlines, so every pair uses strict band checks without raft fusion.
    Raises ValueError if a piece cannot fit an empty plate at any rotation, or
    if nest_alpha is outside [0, 1].
    """
    if not 0.0 <= nest_alpha <= 1.0:
        raise ValueError(f"nest_alpha must be in [0, 1], got {nest_alpha}")
    choose = choose or contact_first
    empty = plate_mask.copy() if plate_mask is not None else np.zeros(plate_shape, np.uint8)
    if prerotated is None:
        angles = [i * 360.0 / rotations for i in range(rotations)]
        prerotated = [{a: rotate_mask(p, a)[0] for a in angles} for p in pieces]
    rings = (
        [{a: contact_ring(m) for a, m in variants.items()} for variants in prerotated]
        if getattr(choose, "uses_contact", False)
        else None
    )

    if bands is not None and boundary is None:
        boundary = prerotated
    if boundary is not None:
        return _pack_bounded(
            pieces,
            empty,
            prerotated,
            boundary,
            rings,
            choose,
            order,
            validate,
            edge_weight,
            nest_alpha,
            bands,
        )

    if validate:
        for i, variants in enumerate(prerotated):
            if not any(_fits(empty, m) for m in variants.values()):
                raise ValueError(f"piece {i} does not fit an empty plate at any rotation")

    if order is None:
        order = sorted(range(len(pieces)), key=lambda i: int(pieces[i].sum()), reverse=True)
    plates: list[np.ndarray] = []
    placements: list[Placement] = []
    for i in order:
        target = plate_idx = None
        piece_rings = rings[i] if rings is not None else None
        for idx, occupancy in enumerate(plates):
            target = _best_spot(occupancy, prerotated[i], piece_rings, choose, edge_weight)
            if target:
                plate_idx = idx
                break
        if target is None:
            plates.append(empty.copy())
            plate_idx = len(plates) - 1
            target = _best_spot(plates[plate_idx], prerotated[i], piece_rings, choose, edge_weight)
        if target is None:
            # Reachable only with validate=False (validate=True raises up front):
            # honor the documented contract instead of failing on the unpack.
            raise ValueError(f"piece {i} does not fit an empty plate at any rotation")
        (row, col), angle, score = target
        mask = prerotated[i][angle]
        plates[plate_idx][row : row + mask.shape[0], col : col + mask.shape[1]] |= mask
        placements.append(Placement(i, plate_idx, row, col, angle, score))
    return sorted(placements, key=lambda p: p.piece)


def _elongation(mask: np.ndarray) -> float:
    """long_side / short_side of the min-area bounding box (>= 1)."""
    pts = np.argwhere(mask > 0)[:, ::-1].astype(np.int32)
    (_, (w, h), _) = cv2.minAreaRect(pts)
    lo, hi = min(w, h), max(w, h)
    return hi / lo if lo > 0 else 1.0


def seed_order(pieces, ordering: str = "difficulty") -> list[int]:
    """Greedy insertion seed order. 'difficulty' = area * elongation descending
    (a long thin piece needs a long channel that only exists early); 'area' =
    legacy largest-area-first."""
    if ordering == "area":
        key = lambda i: float(pieces[i].sum())  # noqa: E731
    else:
        key = lambda i: float(pieces[i].sum()) * _elongation(pieces[i])  # noqa: E731
    return sorted(range(len(pieces)), key=key, reverse=True)


def _fits(plate, piece):
    return (
        piece.shape[0] <= plate.shape[0]
        and piece.shape[1] <= plate.shape[1]
        and legal_placement_map(plate, piece).any()
    )


def _best_spot(occupancy, variants, rings, choose, edge_weight=1.0):
    """Best (anchor, angle, contact) across rotations: highest contact, then
    lowest row/col; ties beyond that keep the earliest angle."""
    best = None  # (sort_key, anchor, angle, score)
    for angle, mask in variants.items():
        if mask.shape[0] > occupancy.shape[0] or mask.shape[1] > occupancy.shape[1]:
            continue
        legal = legal_placement_map(occupancy, mask)
        contact = (
            contact_map(occupancy, rings[angle], edge_weight)
            if rings is not None
            else np.zeros(legal.shape)
        )
        anchor = choose(legal, contact)
        if anchor is None:
            continue
        score = float(contact[anchor])
        key = (-score, anchor[0], anchor[1])
        if best is None or key < best[0]:
            best = (key, anchor, angle, score)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _best_spot_bounded(
    body_occ,
    full_nf_occ,
    full_all_occ,
    fused_full_occ,
    is_fused,
    border,
    variants,
    fullvars,
    rings,
    choose,
    edge_weight=1.0,
    nest_alpha=0.0,
    band_plate: BandPlate | None = None,
    band_variants: dict[float, np.ndarray] | None = None,
):
    """Best (anchor, angle, contact) under raft-fusion legality (ADR-015).

    A FUSED candidate (gate-accepted cut): its BODY must clear placed fused
    bodies, its FULL must clear placed non-fused fulls and the plate border;
    its body may nest over fused rafts and its raft may fuse with them.
    A NON-FUSED candidate (body == full): its FULL must clear ALL placed
    fulls -- strict both ways, since its low-Z material is unknown.
    body_rot and full_rot share a canvas (same shape), so legality maps AND
    directly.

    With nest_alpha > 0 the anchor score is (1-a)*contact/ring_area +
    a*shared_area/full_area (see nest_map); a == 0 keeps raw contact counts.
    """
    # Attraction mirrors each candidate's LEGAL boundary: a fused body travels
    # over rafts, so bodies + non-fused fulls attract it; a non-fused full
    # stops at every placed full, so all fulls attract it.
    attraction = (body_occ | full_nf_occ | border) if is_fused else (full_all_occ | border)
    shared = full_all_occ if band_plate is not None else fused_full_occ
    use_nest = (is_fused or band_plate is not None) and nest_alpha > 0.0 and shared.any()
    best = None
    for angle, body in variants.items():
        full = fullvars[angle]
        if body.shape[0] > body_occ.shape[0] or body.shape[1] > body_occ.shape[1]:
            continue
        if band_plate is not None and band_variants is not None:
            legal = band_plate.legal(band_variants[angle], body, is_fused)
            if border.any():
                legal &= legal_placement_map(border, full)
        elif is_fused:
            # body ⊆ full (rotate_pair shared-canvas contract): the full-vs-
            # full_nf term is what excludes this candidate's BODY from placed
            # non-fused fulls -- independently rotated masks would open a hole.
            legal = (
                legal_placement_map(body_occ, body)
                & legal_placement_map(full_nf_occ, full)
                & legal_placement_map(border, full)
            )
        else:
            legal = legal_placement_map(full_all_occ, full) & legal_placement_map(border, full)
        if rings is None:
            score_map = np.zeros(legal.shape)
        elif nest_alpha == 0.0:
            # Fast path: today's raw rounded halo counts, unnormalized.
            score_map = contact_map(attraction, rings[angle], edge_weight)
        else:
            contact = contact_map(attraction, rings[angle], edge_weight)
            score_map = (1.0 - nest_alpha) * (contact / rings[angle].sum())
            if use_nest:
                score_map = score_map + nest_alpha * (nest_map(shared, full) / full.sum())
        anchor = choose(legal, score_map)
        if anchor is None:
            continue
        score = float(score_map[anchor])
        key = (-score, anchor[0], anchor[1])
        if best is None or key < best[0]:
            best = (key, anchor, angle, score)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _pack_bounded(
    pieces,
    border,
    prerotated,
    boundary,
    rings,
    choose,
    order,
    validate,
    edge_weight,
    nest_alpha,
    bands: Variants | None = None,
):
    """Raft-fusion greedy pack (ADR-015). A piece is FUSED iff body != full at
    any angle (i.e. it carries a gate-accepted cut, ADR-014). Fused pieces may
    nest bodies over each other's rafts and fuse raft-with-raft; their bodies
    never overlap. A non-fused piece packs with strict full-shadow collision
    both ways. Each plate tracks four grids: union of fused bodies, union of
    non-fused fulls, union of ALL fulls, and union of fused fulls (nest_alpha
    attraction, ADR-015)."""
    plate_shape = border.shape
    fused = [
        any(not np.array_equal(boundary[i][a], prerotated[i][a]) for a in prerotated[i])
        for i in range(len(pieces))
    ]
    if validate:
        for i, fullvars in enumerate(boundary):
            if not any(_fits(border, m) for m in fullvars.values()):
                raise ValueError(f"piece {i} does not fit an empty plate at any rotation")
    if order is None:
        order = sorted(range(len(pieces)), key=lambda i: int(pieces[i].sum()), reverse=True)
    body_plates: list[np.ndarray] = []  # fused bodies
    band_plates: list[BandPlate] = []
    full_nf_plates: list[np.ndarray] = []  # non-fused fulls
    full_all_plates: list[np.ndarray] = []  # every full
    fused_full_plates: list[np.ndarray] = []  # fused fulls (nest attraction, ADR-015)
    placements: list[Placement] = []
    for i in order:
        piece_rings = rings[i] if rings is not None else None
        target = plate_idx = None
        for idx in range(len(body_plates)):
            target = _best_spot_bounded(
                body_plates[idx],
                full_nf_plates[idx],
                full_all_plates[idx],
                fused_full_plates[idx],
                fused[i],
                border,
                prerotated[i],
                boundary[i],
                piece_rings,
                choose,
                edge_weight,
                nest_alpha,
                band_plates[idx] if bands is not None else None,
                bands[i] if bands is not None else None,
            )
            if target:
                plate_idx = idx
                break
        if target is None:
            body_plates.append(np.zeros(plate_shape, np.uint8))
            full_nf_plates.append(np.zeros(plate_shape, np.uint8))
            full_all_plates.append(np.zeros(plate_shape, np.uint8))
            fused_full_plates.append(np.zeros(plate_shape, np.uint8))
            plate_idx = len(body_plates) - 1
            if bands is not None:
                band_plates.append(BandPlate(plate_shape, next(iter(bands[i].values())).dtype))
            target = _best_spot_bounded(
                body_plates[plate_idx],
                full_nf_plates[plate_idx],
                full_all_plates[plate_idx],
                fused_full_plates[plate_idx],
                fused[i],
                border,
                prerotated[i],
                boundary[i],
                piece_rings,
                choose,
                edge_weight,
                nest_alpha,
                band_plates[plate_idx] if bands is not None else None,
                bands[i] if bands is not None else None,
            )
        if target is None or plate_idx is None:
            raise ValueError(f"piece {i} does not fit an empty plate at any rotation")
        (row, col), angle, score = target
        body = prerotated[i][angle]
        full = boundary[i][angle]
        if bands is not None:
            band_plates[plate_idx].add(bands[i][angle], body, fused[i], row, col)
        if fused[i]:
            body_plates[plate_idx][row : row + body.shape[0], col : col + body.shape[1]] |= body
            fused_full_plates[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= (
                full
            )
        else:
            full_nf_plates[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
        full_all_plates[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
        placements.append(Placement(i, plate_idx, row, col, angle, score))
    return sorted(placements, key=lambda p: p.piece)


def group_rank(placements: list[Placement], piece_px: list[int]) -> tuple[int, int, int, int]:
    """Rank complete group layouts by plates, last-plate load, then fitness."""
    last = max(p.plate for p in placements)
    totals = [0] * (last + 1)
    count = 0
    for p in placements:
        totals[p.plate] += piece_px[p.piece]
        count += int(p.plate == last)
    # At equal plate count and usable area the Falkenauer denominator is
    # constant. Integer numerators avoid rounding ties triggering another round.
    return -last, -count, -totals[last], sum(t * t for t in totals)


def consolidate(
    placements,
    prerotated,
    boundary,
    border,
    choose=None,
    edge_weight=1.0,
    nest_alpha=0.0,
    *,
    group_trials: int = 0,
    ejection_trials: int = 0,
    bands: Variants | None = None,
    piece_px: list[int] | None = None,
):
    """Last-plate consolidation post-pass (ADR-017). Repeatedly try to move
    every piece of the last plate onto earlier plates using the same legality
    as packing. Direct and reinsertion moves use _best_spot_bounded.
    Group trials may leave one displaced resident on the last plate if
    group_rank strictly improves. Returns (placements sorted by piece,
    plates dropped). Partial improvements do not count as drops.

    Never worsens: output is the input piece set on <= the input plate count,
    every move re-verified by the packing legality maps. After direct placement
    fails, ejection_trials allows that many alternative residents per round.
    Each trial displaces one resident and restores it after placing the incoming
    pieces. group_trials then tries joint placements that displace up to
    two residents. With ejections disabled, this pass leaves pure greedy output
    unchanged (a spilled piece had no legal earlier
    anchor when placed, and plates only gain occupancy afterwards) -- it
    exists for layouts with slack, e.g. improve()'s realized-coarse
    candidates. boundary=None treats every piece as non-fused (full = body),
    reproducing single-mask legality. Precondition: placements' plate indices
    must be contiguous from 0, as pack()/improve() produce."""
    if not 0.0 <= nest_alpha <= 1.0:
        raise ValueError(f"nest_alpha must be in [0, 1], got {nest_alpha}")
    if type(group_trials) is not int or group_trials < 0:
        raise ValueError("group_trials must be a nonnegative integer")
    if ejection_trials < 0:
        raise ValueError("ejection_trials must be >= 0")
    choose = choose or contact_first
    current = list(placements)
    if not current:
        return [], 0
    fullvars = boundary if boundary is not None else prerotated
    fused = [
        any(not np.array_equal(fullvars[i][a], prerotated[i][a]) for a in prerotated[i])
        for i in range(len(prerotated))
    ]
    area = [int(next(iter(fullvars[i].values())).sum()) for i in range(len(prerotated))]
    plate_shape = border.shape
    # improve supplies its unrotated packing areas. Standalone callers may
    # have only rotated variants. Full area above orders blocker discovery only.
    if group_trials and piece_px is None:
        piece_px = [int(v.get(0.0, next(iter(v.values()))).sum()) for v in prerotated]

    def inside(p: Placement, full: np.ndarray) -> bool:
        if p.row < 0 or p.col < 0:
            return False
        region = border[p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]]
        return region.shape == full.shape and not np.logical_and(region, full).any()

    def try_round(
        keep: list[Placement], movers: list[Placement], last: int, *, check_plan: bool = False
    ) -> list[Placement] | None:
        # Rebuild from residents because removing one fused raft by subtraction
        # could erase pixels shared with a neighbor.
        body_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        full_nf_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        full_all_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        fused_full_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        band_plates = []
        if bands is not None:
            dtype = next(iter(bands[0].values())).dtype
            band_plates = [BandPlate(plate_shape, dtype) for _ in range(last)]
        for p in keep:
            body = prerotated[p.piece][p.angle]
            full = fullvars[p.piece][p.angle]
            # Group discovery proposes new anchors in keep. Check them against
            # the rebuilt occupancy before trusting them for reinsertion.
            region = np.s_[p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]]
            if check_plan and not inside(p, full):
                return None
            if bands is not None:
                # BandPlate.add checks strict and fused occupancy before writing.
                try:
                    band_plates[p.plate].add(
                        bands[p.piece][p.angle], body, fused[p.piece], p.row, p.col
                    )
                except BandCollision:
                    if check_plan:
                        return None
                    raise
            elif check_plan:
                strict = full_nf_g if fused[p.piece] else full_all_g
                if np.logical_and(strict[p.plate][region], full).any() or (
                    fused[p.piece] and np.logical_and(body_g[p.plate][region], body).any()
                ):
                    return None
            if fused[p.piece]:
                body_g[p.plate][p.row : p.row + body.shape[0], p.col : p.col + body.shape[1]] |= (
                    body
                )
                fused_full_g[p.plate][
                    p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]
                ] |= full
            else:
                full_nf_g[p.plate][
                    p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]
                ] |= full
            full_all_g[p.plate][p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]] |= (
                full
            )
        moved = []
        for p in movers:
            rings = (
                {a: contact_ring(m) for a, m in prerotated[p.piece].items()}
                if getattr(choose, "uses_contact", False)
                else None
            )
            target = plate_idx = None
            for idx in range(last):
                target = _best_spot_bounded(
                    body_g[idx],
                    full_nf_g[idx],
                    full_all_g[idx],
                    fused_full_g[idx],
                    fused[p.piece],
                    border,
                    prerotated[p.piece],
                    fullvars[p.piece],
                    rings,
                    choose,
                    edge_weight,
                    nest_alpha,
                    band_plates[idx] if bands is not None else None,
                    bands[p.piece] if bands is not None else None,
                )
                if target is not None:
                    plate_idx = idx
                    break
            if target is None or plate_idx is None:
                if (
                    check_plan
                    and len(movers) == 2
                    and len(moved) == 1
                    and {q.plate for q in keep + moved} == set(range(last))
                    and inside(p, fullvars[p.piece][p.angle])
                ):
                    # No band conflicts are possible on an empty plate.
                    remainder = Placement(p.piece, last, p.row, p.col, p.angle)
                    return sorted([*keep, *moved, remainder], key=lambda q: q.piece)
                return None
            (row, col), angle, score = target
            body = prerotated[p.piece][angle]
            full = fullvars[p.piece][angle]
            if bands is not None:
                band_plates[plate_idx].add(bands[p.piece][angle], body, fused[p.piece], row, col)
            if fused[p.piece]:
                body_g[plate_idx][row : row + body.shape[0], col : col + body.shape[1]] |= body
                fused_full_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= (
                    full
                )
            else:
                full_nf_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
            full_all_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
            moved.append(Placement(p.piece, plate_idx, row, col, angle, score))
        candidate = keep + moved
        if {p.plate for p in candidate} != set(range(last)):
            return None
        return sorted(candidate, key=lambda p: p.piece)

    dropped = 0
    while (last := max(p.plate for p in current)) > 0:
        keep = [p for p in current if p.plate != last]
        movers = sorted(
            (p for p in current if p.plate == last), key=lambda p: area[p.piece], reverse=True
        )
        result = try_round(keep, movers, last)
        if result is None and ejection_trials:
            # Smaller residents are likelier to fit in the remaining gaps.
            residents = sorted(keep, key=lambda p: (area[p.piece], p.piece))
            for resident in residents[:ejection_trials]:
                fixed = [p for p in keep if p.piece != resident.piece]
                # Seat the resident last regardless of size so it cannot reclaim
                # the opening meant for the stranded pieces.
                result = try_round(fixed, [*movers, resident], last)
                if result is not None:
                    break
        if result is None and group_trials:
            from plate_packer.groups import group_plans

            assert piece_px is not None
            best_rank = group_rank(current, piece_px)
            partial = None
            for fixed, displaced in group_plans(
                keep, movers, last, border, fullvars, prerotated, fused, bands, area, group_trials
            ):
                orders = (displaced, displaced[::-1]) if len(displaced) == 2 else (displaced,)
                for order in orders:
                    trial = try_round(fixed, order, last, check_plan=True)
                    if trial is None:
                        continue
                    if all(p.plate < last for p in trial):
                        result = trial
                        break
                    rank = group_rank(trial, piece_px)
                    if rank > best_rank:
                        best_rank, partial = rank, trial
                if result is not None:
                    break
            if result is None and partial is not None:
                current = partial
                continue
        if result is None:
            break
        current = result
        dropped += 1
    return sorted(current, key=lambda p: p.piece), dropped


def legal_placement_map(plate: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Boolean map of anchor positions (top-left) where piece fits on plate.

    Shape is (plate_h - piece_h + 1, plate_w - piece_w + 1): only placements
    fully inside the plate are considered.
    """
    overlap = fftconvolve(plate.astype(np.float32), piece[::-1, ::-1].astype(np.float32), "valid")
    return overlap < _OVERLAP_THRESHOLD


def contact_ring(mask: np.ndarray) -> np.ndarray:
    """1-px halo around a tight-cropped mask; shape (h+2, w+2)."""
    padded = np.pad(mask, 1).astype(np.uint8)
    return cv2.dilate(padded, np.ones((3, 3), np.uint8)) - padded


def contact_map(plate: np.ndarray, ring: np.ndarray, edge_weight: float = 1.0) -> np.ndarray:
    """Contact score at every anchor: halo pixels touching occupancy or the
    plate border. The border frame is weighted by edge_weight (occupancy stays
    weight 1). Same anchor coordinates/shape as legal_placement_map. Rounding to
    2 decimals collapses FFT float noise (measured <3e-4 on full-size plates, so
    2-decimal rounding is ~18x-safe) for stable ties, while preserving fractional
    edge_weight signal -- plain np.rint would quantize e.g. edge_weight=0.1 to 0."""
    attraction = np.pad(plate.astype(np.float32), 1, constant_values=edge_weight)
    raw = fftconvolve(attraction, ring[::-1, ::-1].astype(np.float32), "valid")
    return np.round(raw, 2)


def nest_map(fused_full_occ: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Shared-area score at every anchor: overlap between the candidate FULL
    and the union of placed fused fulls. At a fused candidate's LEGAL anchors
    this counts exactly the ADR-015-permitted overlap (body-over-raft,
    raft-over-body, raft-raft): body-over-body is zero there by legality.
    Same anchor coordinates/shape as legal_placement_map; rounded to 2
    decimals like contact_map (FFT noise collapse)."""
    raw = fftconvolve(
        fused_full_occ.astype(np.float32), full[::-1, ::-1].astype(np.float32), "valid"
    )
    return np.round(raw, 2)


def contact_first(legal: np.ndarray, contact: np.ndarray) -> tuple[int, int] | None:
    """Legal anchor with the highest contact score; ties resolve bottom-left
    (argmax first-occurrence in row-major order IS lowest row, then col)."""
    if not legal.any():
        return None
    r, c = np.unravel_index(int(np.argmax(np.where(legal, contact, -1.0))), legal.shape)
    return int(r), int(c)


contact_first.uses_contact = True


def _crop_to_content_bbox(binary: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Crop a binary mask to its content bounding box.

    Returns (cropped, r0, c0) where r0, c0 are the offsets of the crop.
    """
    if not binary.any():
        raise ValueError("cannot crop an empty mask")
    rows, cols = binary.any(axis=1), binary.any(axis=0)
    r0, c0 = int(np.argmax(rows)), int(np.argmax(cols))
    cropped = binary[
        r0 : len(rows) - np.argmax(rows[::-1]),
        c0 : len(cols) - np.argmax(cols[::-1]),
    ]
    return cropped, r0, c0


def rotate_mask(mask: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a binary mask about its center, expanding the canvas and cropping
    to the content bbox. Returns (rotated, affine): affine is the 2x3 map from
    input px (x=col, y=row) to output px, crop included.

    The linear part is [[cos, sin], [-sin, cos]] in (col,row) coords on BOTH
    paths (rot90 and warpAffine agree). Export derives world rotation from this
    affine; the nominal angle's sign convention is never trusted downstream."""
    angle_deg %= 360
    h, w = mask.shape
    if angle_deg % 90 == 0:
        k = int(angle_deg // 90)
        # Exact and lossless at right angles; warpAffine clips edge pixels.
        rotated = np.ascontiguousarray(np.rot90(mask, k))
        # Crop to content bbox even for right angles to ensure tight output
        cropped, r0, c0 = _crop_to_content_bbox(rotated)
        # Compute affine for this right angle with crop adjustment
        affines_base = {
            0: np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            1: np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1.0]]),
            2: np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0]]),
            3: np.array([[0.0, -1.0, h - 1.0], [1.0, 0.0, 0.0]]),
        }
        aff = affines_base[k].copy().astype(np.float64)
        aff[0, 2] -= c0
        aff[1, 2] -= r0
        return cropped, aff
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w = int(np.ceil(w * cos + h * sin)) + 2
    new_h = int(np.ceil(w * sin + h * cos)) + 2
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    # Linear interpolation + any-touched-pixel threshold: rotation may only
    # GROW the footprint. Losing boundary pixels would create false free
    # space in the collision map.
    rotated = cv2.warpAffine(mask.astype(np.float32), m, (new_w, new_h), flags=cv2.INTER_LINEAR)
    binary = (rotated > 0).astype(np.uint8)
    cropped, r0, c0 = _crop_to_content_bbox(binary)
    m[0, 2] -= c0
    m[1, 2] -= r0
    return cropped, m


def _paste(dst: np.ndarray, src: np.ndarray, r: int, c: int) -> None:
    """OR `src` into `dst` at top-left (r, c), clipped to `dst` bounds."""
    h, w = src.shape
    r0, c0 = max(r, 0), max(c, 0)
    r1, c1 = min(r + h, dst.shape[0]), min(c + w, dst.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    dst[r0:r1, c0:c1] |= src[r0 - r : r1 - r, c0 - c : c1 - c]


def _rotate_in_frame(
    layer: np.ndarray, angle: float, full_rot: np.ndarray, aff_full: np.ndarray
) -> np.ndarray:
    # Applying the crop before the warp changes OpenCV rounding at some angles.
    own, affine = rotate_mask(layer, angle)
    dr = round(aff_full[1, 2] - affine[1, 2])
    dc = round(aff_full[0, 2] - affine[0, 2])
    aligned = np.zeros_like(full_rot)
    _paste(aligned, own, dr, dc)
    return aligned


def rotate_bands(
    field: np.ndarray, angle: float, affine: np.ndarray, full: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Transform each plane in the full mask frame and pool bits independently."""
    fine = np.zeros_like(full, dtype=field.dtype)
    coarse = np.zeros_like(conservative_downsample(full, factor), dtype=field.dtype)
    for k in range(int(field.max()).bit_length()):
        bit = 1 << k
        plane = (field & bit) != 0
        if not plane.any():
            continue
        mask = _rotate_in_frame(plane.astype(np.uint8), angle, full, affine)

        fine[mask != 0] |= bit
        coarse[conservative_downsample(mask, factor) != 0] |= bit
    if not np.array_equal(fine != 0, full):
        raise ValueError("rotated Z bands disagree with the full shadow")
    return fine, coarse


def rotate_pair(full: np.ndarray, body: np.ndarray, angle_deg: float):
    """Rotate `full` and `body` (body ⊆ full, same input canvas) onto ONE shared
    canvas cropped to the full mask's content bbox.

    Returns (full_rot, body_rot, affine): full_rot == rotate_mask(full, ·)[0];
    body_rot has the same shape, with the body content placed at its position in
    the full frame; affine is full's 2x3 map (export/verify use it). Because both
    outputs share shape and anchor, downstream legality/verify need no crop-offset
    arithmetic. The body's crop origin sits (aff_full - aff_body) below/right of
    full's, so the body is pasted at that offset."""
    full_rot, aff_full = rotate_mask(full, angle_deg)
    body_rot = _rotate_in_frame(body, angle_deg, full_rot, aff_full)
    return full_rot, body_rot, aff_full


def bottom_left(legal: np.ndarray, contact: np.ndarray | None = None) -> tuple[int, int] | None:
    """Pick the legal anchor with the lowest row, then lowest column.

    The contact argument is ignored; it exists to match the contact_first signature.
    """
    flat = np.flatnonzero(legal)
    if len(flat) == 0:
        return None
    r, c = np.unravel_index(flat[0], legal.shape)
    return int(r), int(c)


CHOOSERS = {"contact": contact_first, "bottom_left": bottom_left}
