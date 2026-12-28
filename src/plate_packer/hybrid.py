"""Pursue a geometry-based target with a bounded raster search and preflighted FCL refinement."""

import importlib
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from plate_packer.angles import angle_candidates
from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.fixed_search import (
    first_orders,
    halving,
    paired_orders,
    plate_losses,
    plate_retries,
)
from plate_packer.improve import _prerotate_paired, _scale_placements
from plate_packer.loading import conservative_downsample
from plate_packer.mesh_optimize import GroupResult, refine_with_groups
from plate_packer.packer import Placement, seed_order
from plate_packer.preflight import check_print
from plate_packer.target import plate_target


def _prepare(
    cfg: PackConfig,
    bodies: list[np.ndarray],
    fulls: list[np.ndarray],
    fields: list[np.ndarray],
    border: np.ndarray,
    deadline: float,
) -> tuple[Geometry, list[list[int]], int]:
    factor = round(cfg.coarse_res_mm / cfg.working_res_mm)
    coarse = conservative_downsample(border, factor).copy()
    coarse[len(border) // factor :, :] = 1
    coarse[:, border.shape[1] // factor :] = 1
    angles = [
        angle_candidates(
            b, cap=cfg.angle_cap, min_edge_frac=cfg.min_edge_frac, safety_grid=cfg.safety_grid
        )
        for b in bodies
    ]
    fine, bc, ff, fc, z, zc = _prerotate_paired(bodies, fulls, angles, factor, fields)
    base = seed_order([v[0.0] for v in fine], cfg.ordering)
    goal = plate_target(fine, z, border, cfg.working_res_mm, deadline=deadline)
    del fine, ff, z
    orders = paired_orders(base) if len(base) >= 3 else first_orders(base)
    return Geometry(bc, fc, zc, coarse), orders, goal


def _proposals(
    cfg: PackConfig, geometry: Geometry, orders: list[list[int]], target: int, deadline: float
) -> Iterator[tuple[list[Placement], str]]:
    factor = round(cfg.coarse_res_mm / cfg.working_res_mm)
    # Preserve the physical overlap area when changing the coarse grid.
    limit = round(1500 * (0.4 / cfg.coarse_res_mm) ** 2)
    for _, rows in halving(
        geometry,
        orders,
        target,
        cfg.z_bands,
        6,
        cfg.seed,
        handoff=limit,
        retries=cfg.hybrid_opening_retries,
        balanced=cfg.hybrid_balance,
        preserve_assignments=cfg.hybrid_preserve_assignments,
        deadline=deadline,
    ):
        trial = rows[-1]
        if trial.proposal:
            detail = ""
            if trial.preserved_at is not None:
                detail += f", assignment fixed from sweep {trial.preserved_at}"
            if cfg.hybrid_balance:
                loads = plate_losses(geometry, trial.proposal, cfg.z_bands)
                detail += f", plate cells {[loads[k] for k in sorted(loads)]}"
                if trial.deferred:
                    detail += ", deferred fallback"
            yield (
                _scale_placements(trial.proposal, factor),
                (
                    f"handoff at {trial.history[-1]} cells, sweep {len(trial.history) - 1}, "
                    f"first pieces {trial.order[:2]}, seed {cfg.seed + int(trial.restarted)}"
                    f"{detail}"
                ),
            )


def _refine_proposal(
    geometry: Geometry,
    proposal: list[Placement],
    cfg: PackConfig,
    refine: Callable[[list[Placement]], GroupResult],
) -> tuple[list[Placement], str]:
    """Refine in priority order or retry the sole unresolved plate after the first pass."""
    factor = round(cfg.coarse_res_mm / cfg.working_res_mm)

    def repair(plate: int, poses: list[Placement]) -> GroupResult | None:
        nonlocal status
        # Only the original handoff has exact coarse-grid angles and anchors.
        if any(p.row % factor or p.col % factor for p in poses):
            status += f", skipped plate {plate + 1} retry off coarse grid"
            return None
        coarse = [replace(p, row=p.row // factor, col=p.col // factor) for p in poses]
        retries = plate_retries(geometry, coarse, cfg.z_bands, cfg.seed, cfg.hybrid_plate_retries)
        for n, (retry, loss) in enumerate(retries, 1):
            result = refine(_scale_placements(retry, factor))
            status += f", plate {plate + 1} retry {n} at {loss} cells, groups {result.attempts}"
            if result.clear:
                status += " clear"
                return result
        return None

    results = {}
    stalled = []
    contact = None
    status = ""
    plates = sorted({p.plate for p in proposal})
    prioritized = cfg.hybrid_balance and len(plates) > 1
    if prioritized:
        coarse = [replace(p, row=p.row // factor, col=p.col // factor) for p in proposal]
        loads = plate_losses(geometry, coarse, cfg.z_bands)
        plates.sort(key=lambda plate: -loads[plate])
        status += f", refinement order {[plate + 1 for plate in plates]}"
    for plate in plates:
        poses = [p for p in proposal if p.plate == plate]
        result = refine(poses)
        results[plate] = result
        if result.attempts:
            status += f", plate {plate + 1} groups {result.attempts}"
        if prioritized:
            if not result.clear:
                repaired = repair(plate, poses)
                if repaired is None:
                    return [], status + f", plate {plate + 1} unresolved"
                results[plate] = repaired
            continue
        if cfg.hybrid_plate_retries and not result.clear:
            stalled.append((plate, poses))
        if result.has_contact:
            contact = plate
        if (
            contact is not None
            and cfg.hybrid_opening_retries
            and (not cfg.hybrid_plate_retries or len(stalled) > 1)
        ):
            return [], status + f", plate {contact + 1} still in contact"

    if len(stalled) == 1:
        plate, poses = stalled[0]
        repaired = repair(plate, poses)
        if repaired is not None:
            results[plate] = repaired
    if cfg.hybrid_opening_retries:
        for plate, result in results.items():
            if result.has_contact:
                return [], status + f", plate {plate + 1} still in contact"
    return [p for result in results.values() for p in result.poses], status


def consolidate_hybrid(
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
    deadline: float,
    *,
    accepted_hashes: list[str] | None = None,
) -> tuple[list[Placement], str]:
    """Return a checked improvement or the untouched raster layout."""
    if accepted_hashes is not None:
        accepted_hashes.clear()

    def refine(poses: list[Placement]) -> GroupResult:
        return refine_with_groups(
            files,
            poses,
            cfg,
            fulls,
            origins,
            rafts,
            bodies,
            fields,
            border,
            max_groups=cfg.hybrid_group_retries,
        )

    best = baseline
    status = "Hybrid search"
    try:
        if monotonic() >= deadline:
            return baseline, status + ", budget expired, retained raster layout"
        importlib.import_module("fcl")
        geometry, orders, goal = _prepare(cfg, bodies, fulls, fields, border, deadline)
        status += f", geometry target {goal} plate(s)"
        # The last zero-based plate index equals the next smaller plate count.
        while (target := max(p.plate for p in best)) >= goal:
            if monotonic() >= deadline:
                status += ", budget expired"
                break
            status += f", trying {target} plate(s)"
            attempts = 0
            for proposal, detail in _proposals(cfg, geometry, orders, target, deadline):
                attempts += 1
                status += f", attempt {attempts}, {detail}"
                candidate, diagnostic = _refine_proposal(geometry, proposal, cfg, refine)
                status += diagnostic
                if len(candidate) != len(proposal):
                    continue
                candidate.sort(key=lambda p: p.piece)
                checks = check_print(
                    files, candidate, cfg, fulls, origins, rafts, cuts, border=border, hybrid=True
                )
                status += f", checked {checks['pairs_checked']} pairs"
                if checks["ok"]:
                    if max(p.plate for p in candidate) >= target:
                        raise ValueError("proposal did not reduce plate count")
                    if accepted_hashes is not None:
                        accepted_hashes[:] = checks["hashes"]
                    best = candidate
                    status += ", accepted"
                    if checks.get("screened"):
                        status += f", screened {checks['screened']} containment pairs"
                    if checks.get("warnings"):
                        ids = [w["piece"] for w in checks["warnings"]]
                        omitted = sum(w["nonfinite"] for w in checks["warnings"])
                        status += f", source mesh warnings on pieces {ids}"
                        status += f", omitted {omitted} nonfinite faces. Inspect in slicer"
                    if checks["bands"]:
                        plates = [b["plate"] for b in checks["bands"]]
                        status += f", diagnostic band conflicts on plates {plates}"
                    break
                failures = ", ".join(
                    f"{k}={len(checks[k])}"
                    for k in ("parts", "spacing", "containment", "shadow", "bands")
                    if checks[k]
                )
                status += f", preflight failed ({failures})"
            else:
                if not attempts:
                    status += ", budget expired" if monotonic() >= deadline else ", no handoff"
                break
        else:
            return best, status + ", target reached"
    except (ImportError, ValueError, RuntimeError, OSError, MemoryError) as exc:
        status += f", {type(exc).__name__} {exc}"
    return best, status + (
        ", retained raster layout" if best is baseline else ", retained checked improvement"
    )
