"""Opt-in coordinated mesh refinement of a proposed plate consolidation."""

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import combinations, product
from math import ceil, cos, radians, sin
from pathlib import Path
from random import Random

import cv2
import numpy as np
from scipy.optimize import linprog
from trimesh.collision import CollisionManager

from plate_packer.angles import angle_candidates
from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.export import placement_transform
from plate_packer.feedback import _move, conflicts
from plate_packer.mesh_audit import _manager, _near, _surface
from plate_packer.mesh_groups import group_candidates
from plate_packer.packer import Placement, rotate_bands, rotate_mask, rotate_pair
from plate_packer.preflight import check_print


def transform(center: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rigid motion in millimetres using the packer's clockwise XY matrix."""
    dx, dy, angle = x
    a = radians(angle)
    rotation = np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])
    t = np.eye(4)
    t[:2, :2] = rotation
    t[:2, 3] = center + np.array([dx, dy]) - rotation @ center
    return t


def tangent(center: np.ndarray, x: np.ndarray, pt: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Derivative of directional displacement per mm and per degree."""
    u, v = pt[:2] - center - x[:2]
    return np.array([n[0], n[1], radians(n[0] * v - n[1] * u)])


@dataclass
class _Body:
    center: np.ndarray
    hull: np.ndarray
    initial: np.ndarray
    surface: np.ndarray
    cut: float

    def triangles(self, fused: bool) -> np.ndarray:
        if not fused:
            return self.surface
        z = self.surface[:, :, 2]
        return self.surface[z.max(axis=1) > z.min() + self.cut]


def _body(
    path: Path,
    p: Placement,
    cfg: PackConfig,
    mask: np.ndarray,
    origin: tuple[float, float],
    cut: float,
) -> _Body:
    res = cfg.working_res_mm
    full, aff = rotate_mask(mask, p.angle)
    initial = placement_transform(origin, aff, p.row, p.col, res, cfg.plate_mm)
    center = (np.array(full.shape[::-1]) - 1) / 2
    xy = cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8))).reshape(-1, 2)
    base = np.array([p.col, p.row]) * res - np.array(cfg.plate_mm) / 2
    hull = (xy @ aff[:, :2].T + aff[:, 2]) * res + base
    return _Body(center * res + base, hull, initial, _surface(path, initial, 0), cut)


@dataclass
class _Pair:
    i: int
    j: int
    a: CollisionManager
    b: CollisionManager

    first: str = "a"
    second: str = "b"
    contact: bool = False

    def plane(self, bodies: list[_Body], x: np.ndarray) -> tuple[np.ndarray, float] | None:
        i, j = self.i, self.j
        ca, cb = bodies[i].center, bodies[j].center
        t = transform(ca, x[i])
        self.b.set_transform(self.second, transform(cb, x[j]))
        self.a.set_transform(self.first, t)
        offset = np.zeros(3)
        self.contact = self.a.in_collision_other(self.b)
        if self.contact:
            # At an intersection the closest points coincide. Probe a separated
            # pose, then transfer the witness back to the original frame.
            v = ca - cb
            v = v / max(float(np.linalg.norm(v)), 1e-8)
            shifts = [v * s for s in (0.25, 0.55, 1.0, 1.6, 2.3, 2.95, 3.6, 5.0, 7.0)]
            for shift in [
                *shifts,
                (3.0, 0.6),
                (0.0, 3.5),
                (0.0, -3.5),
                (-3.0, -0.6),
                (6.0, 0.0),
                (-6.0, 0.0),
                (0.0, 8.0),
                (0.0, -8.0),
            ]:
                offset[:2] = shift
                u = t.copy()
                u[:3, 3] += offset
                self.a.set_transform(self.first, u)
                if not self.a.in_collision_other(self.b):
                    break
            else:
                return None
        d, w = self.a.min_distance_other(self.b, return_data=True)
        if not np.isfinite(d) or d <= 1e-6:
            return None
        p, q = w.point(self.first), w.point(self.second)
        n = (p - q) / d
        if not np.isclose(np.linalg.norm(n), 1.0, atol=1e-4):
            return None
        grad = np.zeros_like(x)
        grad[i] = tangent(ca, x[i], p - offset, n)
        grad[j] = tangent(cb, x[j], q, -n)
        gap = float(d - offset @ n)
        return grad.ravel(), gap


def _step(
    bodies: list[_Body],
    cfg: PackConfig,
    x: np.ndarray,
    history: list[list[tuple[np.ndarray, float]]],
    step: int,
    *,
    scale: tuple[float, float] | None = None,
    separate: bool = False,
    fine: bool = False,
) -> np.ndarray | None:
    # Variables are absolute poses, worst spacing deficit and absolute changes.
    buffer = (1.5 if scale and not fine else 0.55) * cfg.working_res_mm
    n = x.size
    rows = []
    rhs = []
    for planes in history:
        for grad, d in planes:
            rows.append(np.r_[-grad, -1.0, np.zeros(n)])
            rhs.append(d - cfg.spacing_mm - buffer)
    n_planes = len(rows)
    for h, body in enumerate(bodies):
        t = transform(body.center, x[h])
        points = body.hull @ t[:2, :2].T + t[:2, 3]
        for axis, sign in product(range(2), (-1, 1)):
            p = points[np.argmax(points[:, axis] * sign)]
            normal = np.eye(2)[axis] * sign
            grad = np.zeros_like(x)
            grad[h] = tangent(body.center, x[h], p, normal)
            rows.append(np.r_[grad.ravel(), np.zeros(n + 1)])
            edge = cfg.plate_mm[axis] / 2 - cfg.edge_margin_mm
            if sign == 1:
                edge -= cfg.working_res_mm
            rhs.append(edge + 0.15 * cfg.working_res_mm - p @ normal + grad.ravel() @ x.ravel())
    for k in range(n):
        for sign in (-1, 1):
            row = np.zeros(2 * n + 1)
            row[k] = sign
            row[n + 1 + k] = -1.0
            rows.append(row)
            rhs.append(sign * x.ravel()[k])
    trust = np.tile([0.7, 0.7, 1.3] if step < 10 else [0.3, 0.3, 0.55], len(bodies))
    limits = np.tile([3.0, 3.0, 5.0], len(bodies))
    if scale is not None:
        mm, deg = scale
        trust = np.tile([mm, mm, deg], len(bodies))
        limits = np.tile([9.0, 9.0, 20.0], len(bodies))
    bounds = list(
        zip(
            np.maximum(-limits, x.ravel() - trust),
            np.minimum(limits, x.ravel() + trust),
            strict=True,
        )
    )
    cost = np.r_[np.zeros(n), 1.0, np.tile([0.001, 0.001, 0.0004], len(bodies))]
    matrix = np.array(rows)
    if separate:
        # A stubborn pair can otherwise consume the entire shared allowance,
        # leaving many unrelated gaps just short of the target.
        groups: dict[tuple[int, ...], int] = {}
        assignments = []
        for row in matrix[:n_planes]:
            key = tuple(np.flatnonzero(row[:n].reshape(-1, 3).any(axis=1)).tolist())
            assignments.append(groups.setdefault(key, len(groups)))
        cost[n] = 0.0
        matrix[:n_planes, n] = 0.0
        slack = np.zeros((len(rows), len(groups)))
        slack[np.arange(n_planes), assignments] = -1.0
        matrix = np.column_stack((matrix, slack))
        cost = np.r_[cost, np.ones(len(groups))]
    result = linprog(
        cost,
        A_ub=matrix,
        b_ub=np.array(rhs),
        bounds=bounds + [(0, None)] * (len(cost) - n),
    )
    return result.x[:n].reshape(x.shape) if result.success else None


def _search(bodies: list[_Body], cfg: PackConfig) -> np.ndarray:
    pairs = []
    for i, j in combinations(range(len(bodies)), 2):
        fused = bool(bodies[i].cut and bodies[j].cut)
        a, b = bodies[i].triangles(fused), bodies[j].triangles(fused)
        # Limit BVH memory for the local search. The independent preflight
        # rebuilds all pairs from the final STL without this heuristic window.
        a = _near(a, b, 9.0 + max(0.0, cfg.spacing_mm - 0.5))
        if not len(a):
            continue
        b = _near(b, a, 9.0 + max(0.0, cfg.spacing_mm - 0.5))
        if len(b):
            pairs.append(_Pair(i, j, _manager(a, "a"), _manager(b, "b")))
    x = np.zeros((len(bodies), 3))
    history = []
    best = x
    best_gap = -np.inf
    for step in range(28):
        planes = []
        minimum = np.inf
        for pair in pairs:
            plane = pair.plane(bodies, x)
            if plane is None:
                return best
            grad, gap = plane
            minimum = min(minimum, gap)
            if gap < cfg.spacing_mm + 2.0:
                planes.append((grad, float(gap - grad @ x.ravel())))
        if minimum > best_gap:
            best, best_gap = x, minimum
        if minimum >= cfg.spacing_mm + 0.55 * cfg.working_res_mm:
            break
        history.append(planes)
        y = _step(bodies, cfg, x, history[-5:], step)
        if y is None or np.max(np.abs(x - y)) < 1e-5:
            break
        x = y
    return best


def refine_plate(
    files: list[Path],
    poses: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    rafts: list[float],
    *,
    iterative: bool = False,
) -> list[Placement]:
    """Propose local grid poses for one plate. Always preflight before accepting."""
    if len({p.plate for p in poses}) != 1:
        raise ValueError("Expected one plate")
    if iterative:
        return _solve_iterative(files, poses, cfg, fulls, origins, rafts).poses
    bodies = [
        _body(files[p.piece], p, cfg, fulls[p.piece], origins[p.piece], rafts[p.piece])
        for p in poses
    ]
    return _snap(bodies, poses, cfg, fulls, origins, _search(bodies, cfg))[0]


def _snap(
    bodies: list[_Body],
    poses: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    x: np.ndarray,
) -> tuple[list[Placement], np.ndarray]:
    snapped = []
    actual = []
    res = cfg.working_res_mm
    margin = ceil(cfg.edge_margin_mm / res)
    for p, body, delta in zip(poses, bodies, x, strict=True):
        i = p.piece
        angle = round((p.angle + round(float(delta[2]), 2)) % 360, 6) % 360
        f, aff = rotate_mask(fulls[i], angle)
        # Match world translation after rotation crop, including wrap at 360.
        target = transform(body.center, np.array([*delta[:2], angle - p.angle])) @ body.initial
        zero = placement_transform(origins[i], aff, 0, 0, res, cfg.plate_mm)
        upper = np.rint(np.array(cfg.plate_mm) / res) - margin - f.shape[::-1]
        if (upper < margin).any():
            return poses, np.zeros_like(x)
        col, row = np.clip(np.rint((target[:2, 3] - zero[:2, 3]) / res), margin, upper)
        snapped.append(replace(p, angle=angle, row=int(row), col=int(col), contact=0.0))
        # Translation in the continuous frame must include the crop and grid correction.
        correction = zero[:2, 3] + np.array([col, row]) * res - target[:2, 3]
        actual.append([*(delta[:2] + correction), round(float(delta[2]), 2)])
    return snapped, np.array(actual)


@dataclass
class MeshCheckpoint:
    """One fully scored layout with contacts, failing pairs and total deficit in mm."""

    poses: list[Placement]
    score: tuple[float, float, float]
    pair: tuple[int, int] | None

    @property
    def deficit_rank(self) -> tuple[float, float, float]:
        """Keep contact count first even when minimizing total shortfall."""
        contacts, failures, deficit = self.score
        return contacts, deficit, failures


@dataclass
class _Trial(MeshCheckpoint):
    deficit_checkpoint: MeshCheckpoint | None = None

    @property
    def has_contact(self) -> bool:
        # Before a complete scan, _iterative only records a pair if the
        # probe detected contact. A missing plane alone is inconclusive.
        if not np.isfinite(self.score[0]):
            return self.pair is not None
        return self.score[0] > 0


def _iterative(
    bodies: list[_Body],
    poses: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
) -> _Trial:
    # Wider rotations can bring faces outside the local 9 mm window into contact.
    # Share complete trees by piece and raft policy across all pairs and levels.
    @cache
    def manager(i: int, fused: bool) -> CollisionManager:
        return _manager(bodies[i].triangles(fused), str(i))

    pairs = {}
    best = poses
    incumbent = np.zeros((len(bodies), 3))
    rank = (np.inf, np.inf, np.inf)
    stalled = None
    smallest: MeshCheckpoint | None = None
    smallest_motion = incumbent

    def result() -> _Trial:
        alternate = smallest if smallest is not None and smallest.poses != best else None
        return _Trial(best, rank, stalled, alternate)

    levels = ((1.6, 3.0, 12), (0.65, 1.0, 10), (0.25, 0.3, 8), (0.1, 0.08, 6))
    # Use the same full mesh trees and absolute motion limits. Only the
    # search margin and step sizes shrink, never the required spacing.
    extra = ((0.3, 0.55, 12), (0.1, 0.08, 10)) if cfg.mesh_checkpoints else ()
    for level, (mm, deg, rounds) in enumerate(levels + extra):
        fine = level >= len(levels)
        history = []
        x = incumbent
        candidate = best
        if level == len(levels) + 1:
            # The first fine pass can itself uncover a new deficit minimum.
            if smallest is None or smallest.poses == best:
                break
            candidate, x = smallest.poses, smallest_motion
        for step in range(rounds + 1):
            boxes = []
            for body, delta in zip(bodies, x, strict=True):
                t = transform(body.center, delta)
                points = body.hull @ t[:2, :2].T + t[:2, 3]
                boxes.append((points.min(0), points.max(0)))
            planes = []
            contacts = failed = 0
            worst = cfg.spacing_mm
            blocking = None
            deficit = 0.0
            complete = True
            for i, j in combinations(range(len(bodies)), 2):
                lo, hi = boxes[i]
                low, high = boxes[j]
                if (
                    np.maximum(lo - high, low - hi) > cfg.spacing_mm + 2 * mm + cfg.working_res_mm
                ).any():
                    continue
                if (i, j) not in pairs:
                    fused = bool(bodies[i].cut and bodies[j].cut)
                    pairs[i, j] = _Pair(i, j, manager(i, fused), manager(j, fused), str(i), str(j))
                pair = pairs[i, j]
                plane = pair.plane(bodies, x)
                if plane is None:
                    # The initial pair may be too deeply embedded for a separating
                    # probe. Preserve the contact for a discrete retry, without
                    # attributing a later failed probe to an earlier incumbent.
                    if smallest is not None:
                        # Abandon this move, leaving both scored starts available.
                        complete = False
                        break
                    if stalled is None and pair.contact:
                        stalled = (poses[i].piece, poses[j].piece)
                    return result()
                grad, gap = plane
                if pair.contact:
                    contacts += 1
                    gap = min(0.0, gap)
                if gap < worst:
                    worst = gap
                    blocking = (poses[i].piece, poses[j].piece)
                failed += int(gap < cfg.spacing_mm)
                deficit += max(0.0, cfg.spacing_mm - gap)
                if gap < cfg.spacing_mm + 2 * mm + 1:
                    planes.append((grad, float(gap - grad @ x.ravel())))
            if not complete:
                break
            score = (contacts, failed, deficit)
            if score < rank:
                rank, incumbent, best, stalled = score, x, candidate, blocking
            if not failed:
                return _Trial(candidate, score, None)
            if cfg.mesh_checkpoints:
                current = MeshCheckpoint(candidate, score, blocking)
                if smallest is None or current.deficit_rank < smallest.deficit_rank:
                    # _snap creates a fresh array. Keep its crop-corrected
                    # motion with the poses rather than reconstructing deltas.
                    smallest, smallest_motion = current, x
            if step == rounds:
                break
            history.append(planes)
            y = _step(
                bodies,
                cfg,
                x,
                history[-4:],
                step,
                scale=(mm, deg),
                separate=level not in (0, len(levels)),
                fine=fine,
            )
            if y is None:
                break
            proposal, actual = _snap(bodies, poses, cfg, fulls, origins, y)
            if proposal == candidate:
                break
            candidate, x = proposal, actual
    return result()


@dataclass
class GroupResult:
    """Best proposal and diagnostics for the optional group retry.

    The blocker in ``pair`` belongs to ``poses``. The original blocker in
    ``first_pair`` belongs to ``first`` and guides group selection. A missing
    blocker alone cannot establish clearance. Use ``clear`` for that check.
    A distinct minimum-shortfall layout from the selected solve is saved
    in ``deficit_checkpoint`` when the experiment is enabled.
    """

    poses: list[Placement]
    first: list[Placement]
    pair: tuple[int, int] | None
    group: list[int]
    seed: list[Placement] | None
    attempts: list[list[int]] = field(default_factory=list)
    has_contact: bool = False
    clear: bool = False
    first_pair: tuple[int, int] | None = None
    deficit_checkpoint: MeshCheckpoint | None = None


def _solve_iterative(
    files: list[Path],
    poses: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    rafts: list[float],
) -> _Trial:
    # Release the first set of full-resolution meshes before rebuilding the retry.
    bodies = [
        _body(files[p.piece], p, cfg, fulls[p.piece], origins[p.piece], rafts[p.piece])
        for p in poses
    ]
    return _iterative(bodies, poses, cfg, fulls, origins)


def refine_with_groups(
    files: list[Path],
    poses: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    rafts: list[float],
    bodies: list[np.ndarray],
    fields: list[np.ndarray],
    border: np.ndarray,
    *,
    max_groups: int = 1,
) -> GroupResult:
    """Retry blocker chains from the same stall. Proposals still need preflight."""
    if len({p.plate for p in poses}) != 1 or len({p.piece for p in poses}) != len(poses):
        raise ValueError("Expected one plate with distinct pieces")
    first = _solve_iterative(files, poses, cfg, fulls, origins, rafts)
    result = GroupResult(first.poses, first.poses, first.pair, [], None, first_pair=first.pair)
    result.deficit_checkpoint = first.deficit_checkpoint
    result.has_contact = first.has_contact
    result.clear = first.score[1] == 0
    if first.pair is None or max_groups == 0:
        return result
    g = Geometry(*[[{} for _ in fulls] for _ in range(3)], border)

    def prepare(i: int, a: float) -> None:
        full, body, aff = rotate_pair(fulls[i], bodies[i], a)
        g.full[i][a] = full
        g.bodies[i][a] = body
        g.fields[i][a] = rotate_bands(fields[i], a, aff, full, 1)[0]

    for p in first.poses:
        prepare(p.piece, p.angle)
    best = first.score

    def single_plate_key(ps: list[Placement]) -> tuple:
        return tuple(sorted((p.piece, p.row, p.col, p.angle) for p in ps))

    seen = {single_plate_key(first.poses)}
    for group in group_candidates(g, first.poses, first.pair, cfg.z_bands):
        if len(result.attempts) >= max_groups:
            break
        pivot = group[0]
        for angle in angle_candidates(
            bodies[pivot],
            cap=cfg.angle_cap,
            min_edge_frac=cfg.min_edge_frac,
            safety_grid=cfg.safety_grid,
        ):
            if angle not in g.full[pivot]:
                prepare(pivot, angle)
        seed = reseed_group(g, first.poses, group, cfg.z_bands)
        if not result.group:
            result.group = group
        if single_plate_key(seed) in seen:
            continue
        seen.add(single_plate_key(seed))
        result.attempts.append(group)
        retry = _solve_iterative(files, seed, cfg, fulls, origins, rafts)
        if result.seed is None:
            result.seed = seed
            result.group = group
        # A partial scan gives no reliable ranking against other failed poses.
        if retry.score < best and (np.isfinite(best[0]) or retry.score[1] == 0):
            result.poses, result.group, result.seed = retry.poses, group, seed
            best = retry.score
            result.pair = retry.pair
            result.deficit_checkpoint = retry.deficit_checkpoint
            result.has_contact = retry.has_contact
            result.clear = best[1] == 0
        if best[1] == 0 or len(result.attempts) >= max_groups:
            break
    return result


def consolidate_mesh(
    files: list[Path],
    baseline: list[Placement],
    cfg: PackConfig,
    fulls: list[np.ndarray],
    origins: list[tuple[float, float]],
    rafts: list[float],
    cuts: np.ndarray,
    bodies: list[np.ndarray],
    fields: list[np.ndarray],
    border: np.ndarray,
    *,
    iterative: bool = False,
) -> tuple[list[Placement], dict]:
    """Attempt one fewer plate, returning only a preflighted layout or raising."""
    last = max(p.plate for p in baseline)
    report = {}
    if last:
        g = Geometry([], [], [], border)
        for p in sorted(baseline, key=lambda p: p.piece):
            i = p.piece
            angles = [p.angle]
            if p.plate == last:
                angles = angle_candidates(
                    bodies[i],
                    cap=cfg.angle_cap,
                    min_edge_frac=cfg.min_edge_frac,
                    safety_grid=cfg.safety_grid,
                )
            full, body, z = {}, {}, {}
            for a in angles:
                fr, br, aff = rotate_pair(fulls[i], bodies[i], a)
                full[a], body[a] = fr, br
                z[a] = rotate_bands(fields[i], a, aff, fr, 1)[0]
            g.full.append(full)
            g.bodies.append(body)
            g.fields.append(z)
        placed = [p for p in baseline if p.plate != last]
        targets = set()
        for p in baseline:
            if p.plate != last:
                continue
            trial = _move(
                g, placed, p, last, cfg.z_bands, Counter(), Random(cfg.seed), True, construct=True
            )
            if trial is None:
                break
            placed.append(trial)
            targets.add(trial.plate)
        else:
            del g
            candidate = []
            for k in range(last):
                group = sorted((p for p in placed if p.plate == k), key=lambda p: p.piece)
                if k in targets and iterative:
                    group = refine_with_groups(
                        files, group, cfg, fulls, origins, rafts, bodies, fields, border
                    ).poses
                elif k in targets:
                    group = refine_plate(files, group, cfg, fulls, origins, rafts)
                candidate.extend(group)
            candidate.sort(key=lambda p: p.piece)
            report = check_print(files, candidate, cfg, fulls, origins, rafts, cuts, border=border)
            if report["ok"]:
                return candidate, report
    original = check_print(files, baseline, cfg, fulls, origins, rafts, cuts, border=border)
    if not original["ok"]:
        raise ValueError(f"Original layout failed print checks: {original}")
    return baseline, report


def reseed_group(
    g: Geometry, poses: list[Placement], group: list[int], count: int
) -> list[Placement]:
    """Propose a new start for iterative refinement on one stalled plate.

    Try each prepared orientation of the first member in both leading orders.
    Other members retain their angles. The result may still overlap and must
    be mesh-refined and checked before acceptance.
    """
    starts = {p.piece: p for p in poses}
    if (
        len(starts) != len(poses)
        or len({p.plate for p in poses}) != 1
        or len(group) < 2
        or len(group) != len(set(group))
        or not set(group) <= starts.keys()
    ):
        raise ValueError("Expected one plate and at least two distinct resident IDs")
    pivot, second, *others = group
    residents = [replace(p, plate=0) for p in poses if p.piece not in group]
    best = poses
    minimum = float("inf")
    for angle in g.full[pivot]:
        full, bodies = g.full.copy(), g.bodies.copy()
        for i in group:
            a = angle if i == pivot else starts[i].angle
            full[i], bodies[i] = {a: full[i][a]}, {a: bodies[i][a]}
        branch = Geometry(bodies, full, g.fields, g.border)
        for order in (group, [second, pivot, *others]):
            fixed = residents.copy()
            # Reseat earlier choices once with the final neighbor present.
            for i in [*order, *order[:-1]]:
                fixed = [p for p in fixed if p.piece != i]
                chosen = _move(
                    branch, fixed, starts[i], 1, count, Counter(), Random(0), True, construct=True
                )
                if chosen is None:
                    break
                fixed.append(chosen)
            else:
                loss = sum(conflicts(g, fixed, count).values())
                if loss < minimum:
                    minimum = loss
                    placed = {p.piece: p for p in fixed}
                    best = [replace(placed[p.piece], plate=p.plate) for p in poses]
    return best
