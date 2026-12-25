"""Try one fewer plate with a bounded raster search and preflighted FCL refinement."""

import importlib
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


def _proposal(
    cfg: PackConfig,
    bodies: list[np.ndarray],
    fulls: list[np.ndarray],
    fields: list[np.ndarray],
    border: np.ndarray,
    target: int,
    deadline: float,
) -> tuple[list[Placement], str]:
    if monotonic() >= deadline:
        return [], "budget expired"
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
    del fine, ff, z
    orders = paired_orders(base) if len(base) >= 3 else first_orders(base)
    # Preserve the physical overlap area when changing the coarse grid.
    limit = round(1500 * (0.4 / cfg.coarse_res_mm) ** 2)
    for _, rows in halving(
        Geometry(bc, fc, zc, coarse),
        orders,
        target,
        cfg.z_bands,
        6,
        cfg.seed,
        handoff=limit,
        deadline=deadline,
    ):
        trial = rows[-1]
        if trial.proposal:
            return _scale_placements(trial.proposal, factor), (
                f"handoff at {trial.history[-1]} cells, sweep {len(trial.history) - 1}, "
                f"first pieces {trial.order[:2]}"
            )
    return [], "budget expired" if monotonic() >= deadline else "no handoff"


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
) -> tuple[list[Placement], str]:
    """Return a checked improvement or the untouched raster layout."""
    target = max(p.plate for p in baseline)
    status = f"Hybrid search for {target} plate(s)"
    try:
        importlib.import_module("fcl")
        proposal, detail = _proposal(cfg, bodies, fulls, fields, border, target, deadline)
        status += f", {detail}"
        if proposal:
            candidate = []
            for plate in sorted({p.plate for p in proposal}):
                poses = [p for p in proposal if p.plate == plate]
                result = refine_with_groups(
                    files, poses, cfg, fulls, origins, rafts, bodies, fields, border
                )
                candidate.extend(result.poses)
                if result.group:
                    status += f", plate {plate + 1} group {result.group}"
            candidate.sort(key=lambda p: p.piece)
            checks = check_print(files, candidate, cfg, fulls, origins, rafts, cuts, border=border)
            status += f", checked {checks['pairs_checked']} pairs"
            if checks["ok"]:
                return candidate, status + ", accepted"
            failures = ", ".join(
                f"{k}={len(checks[k])}"
                for k in ("parts", "spacing", "containment", "shadow", "bands")
                if checks[k]
            )
            status += f", preflight failed ({failures})"
    except (ImportError, ValueError, RuntimeError, OSError, MemoryError) as exc:
        status += f", {type(exc).__name__} {exc}"
    return baseline, status + ", retained raster layout"
