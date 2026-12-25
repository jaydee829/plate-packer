"""Opt-in coordinated mesh refinement of a proposed plate consolidation."""

from collections import Counter
from dataclasses import dataclass, replace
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
from plate_packer.feedback import _move
from plate_packer.mesh_audit import _manager, _near, _surface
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

    def plane(self, bodies: list[_Body], x: np.ndarray) -> tuple[np.ndarray, float] | None:
        i, j = self.i, self.j
        ca, cb = bodies[i].center, bodies[j].center
        t = transform(ca, x[i])
        self.b.set_transform("b", transform(cb, x[j]))
        self.a.set_transform("a", t)
        offset = np.zeros(3)
        if self.a.in_collision_other(self.b):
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
                self.a.set_transform("a", u)
                if not self.a.in_collision_other(self.b):
                    break
            else:
                return None
        d, w = self.a.min_distance_other(self.b, return_data=True)
        if not np.isfinite(d) or d <= 1e-6:
            return None
        p, q = w.point("a"), w.point("b")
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
) -> np.ndarray | None:
    # Variables are absolute poses, worst spacing deficit and absolute changes.
    n = x.size
    rows = []
    rhs = []
    for planes in history:
        for grad, d in planes:
            rows.append(np.r_[-grad, -1.0, np.zeros(n)])
            rhs.append(d - cfg.spacing_mm - 0.55 * cfg.working_res_mm)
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
    bounds = list(
        zip(
            np.maximum(-limits, x.ravel() - trust),
            np.minimum(limits, x.ravel() + trust),
            strict=True,
        )
    )
    result = linprog(
        np.r_[np.zeros(n), 1.0, np.tile([0.001, 0.001, 0.0004], len(bodies))],
        A_ub=np.array(rows),
        b_ub=np.array(rhs),
        bounds=bounds + [(0, None)] * (n + 1),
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
) -> list[Placement]:
    """Propose local grid poses for one plate. Always preflight before accepting."""
    if len({p.plate for p in poses}) != 1:
        raise ValueError("Expected one plate")
    bodies = [
        _body(files[p.piece], p, cfg, fulls[p.piece], origins[p.piece], rafts[p.piece])
        for p in poses
    ]
    x = _search(bodies, cfg)
    snapped = []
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
            return poses
        col, row = np.clip(np.rint((target[:2, 3] - zero[:2, 3]) / res), margin, upper)
        snapped.append(replace(p, angle=angle, row=int(row), col=int(col), contact=0.0))
    return snapped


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
                if k in targets:
                    group = refine_plate(files, group, cfg, fulls, origins, rafts)
                candidate.extend(group)
            candidate.sort(key=lambda p: p.piece)
            report = check_print(files, candidate, cfg, fulls, origins, rafts, cuts)
            if report["ok"]:
                return candidate, report
    original = check_print(files, baseline, cfg, fulls, origins, rafts, cuts)
    if not original["ok"]:
        raise ValueError(f"Original layout failed print checks: {original}")
    return baseline, report
