"""Pursue a geometry-based target with a bounded raster search and preflighted FCL refinement."""

import importlib
from collections.abc import Iterator
from pathlib import Path
from time import monotonic

import numpy as np

from plate_packer.angles import angle_candidates
from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.fixed_search import first_orders, halving, paired_orders
from plate_packer.improve import _prerotate_paired, _scale_placements
from plate_packer.loading import conservative_downsample
from plate_packer.mesh_optimize import refine_with_groups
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
        deadline=deadline,
    ):
        trial = rows[-1]
        if trial.proposal:
            yield (
                _scale_placements(trial.proposal, factor),
                (
                    f"handoff at {trial.history[-1]} cells, sweep {len(trial.history) - 1}, "
                    f"first pieces {trial.order[:2]}, seed {cfg.seed + int(trial.restarted)}"
                ),
            )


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
                candidate = []
                for plate in sorted({p.plate for p in proposal}):
                    poses = [p for p in proposal if p.plate == plate]
                    result = refine_with_groups(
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
                    if result.attempts:
                        status += f", plate {plate + 1} groups {result.attempts}"
                    if result.has_contact and cfg.hybrid_opening_retries:
                        status += f", plate {plate + 1} still in contact"
                        break
                    candidate.extend(result.poses)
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
