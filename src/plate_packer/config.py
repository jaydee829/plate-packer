"""Pack configuration: printer + packing + paths, from config.toml (all optional)."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from plate_packer.footprint_io import CANONICAL_RES_MM, RES_RATIO_TOL


@dataclass(frozen=True)
class PackConfig:
    plate_mm: tuple[float, float] = (197.0, 122.0)  # Anycubic Photon Mono X 6K
    build_height_mm: float = 245.0
    working_res_mm: float = 0.1
    spacing_mm: float = 1.0  # true minimum gap between pieces (ADR-010); bump for beefier supports
    edge_margin_mm: float = 0.0
    rotations: int = 8
    footprints_dir: Path = Path("footprints")
    output_dir: Path = Path("plates")
    improve_budget_s: float = 2700.0
    hybrid_budget_s: float = 2700.0
    hybrid_opening_retries: int = 2
    hybrid_group_retries: int = 2
    hybrid_plate_retries: int = 0
    hybrid_balance: bool = False
    mesh_checkpoints: bool = False
    hybrid_diverse_openings: bool = False
    min_improvement: float = 0.005
    patience: int = 30
    seed: int = 0
    placement: str = "contact"
    coarse_res_mm: float = 0.4
    beam: int = 5
    angle_cap: int = 12
    min_edge_frac: float = 0.1
    safety_grid: int = 16  # uniform-rotation backstop unioned with shape-aware angles (ADR-012)
    edge_contact_weight: float = 1.0
    nest_alpha: float = 0.5  # anchor-score blend: (1-a)*contact + a*nesting (ADR-015 raft fusion)
    consolidate: bool = True  # beam-aware last-plate consolidation post-pass (ADR-017)
    ejection_trials: int = 0  # Each retry adds fine packing work outside the search budget.
    z_bands: int = 4
    restarts: int = 0  # epoch restarts on search stall; 0 = single-basin ILS (ADR-018)
    straggler_moves: bool = True  # straggler-promote perturbation operator (ADR-018)
    ordering: str = "difficulty"
    support_aware: bool = False  # opt-in: pack on base-excluded model_body footprint
    support_cut_cap_mm: float = 3.0  # search-window / max base-cut height (mm); also the
    # hard ceiling on the raft-fusion zone (ADR-015) -- geometry above it is untouchable


def load_config(path: Path | None = None) -> PackConfig:
    """Missing file or missing keys fall back to defaults; unknown keys ignored."""
    cfg_path = Path(path) if path else Path("config.toml")
    data = tomllib.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    printer = data.get("printer", {})
    packing = data.get("packing", {})
    paths = data.get("paths", {})
    cfg = PackConfig(
        plate_mm=tuple(printer.get("plate_mm", PackConfig.plate_mm)),
        build_height_mm=float(printer.get("build_height_mm", PackConfig.build_height_mm)),
        working_res_mm=float(packing.get("working_res_mm", PackConfig.working_res_mm)),
        spacing_mm=float(packing.get("spacing_mm", PackConfig.spacing_mm)),
        edge_margin_mm=float(packing.get("edge_margin_mm", PackConfig.edge_margin_mm)),
        rotations=int(packing.get("rotations", PackConfig.rotations)),
        footprints_dir=Path(paths.get("footprints_dir", PackConfig.footprints_dir)),
        output_dir=Path(paths.get("output_dir", PackConfig.output_dir)),
        improve_budget_s=float(packing.get("improve_budget_s", PackConfig.improve_budget_s)),
        # Preserve TOML booleans for validation. float(True) would silently allow one second.
        hybrid_budget_s=packing.get("hybrid_budget_s", PackConfig.hybrid_budget_s),
        hybrid_opening_retries=packing.get(
            "hybrid_opening_retries", PackConfig.hybrid_opening_retries
        ),
        hybrid_balance=packing.get("hybrid_balance", PackConfig.hybrid_balance),
        mesh_checkpoints=packing.get("mesh_checkpoints", PackConfig.mesh_checkpoints),
        hybrid_diverse_openings=packing.get(
            "hybrid_diverse_openings", PackConfig.hybrid_diverse_openings
        ),
        hybrid_plate_retries=packing.get("hybrid_plate_retries", PackConfig.hybrid_plate_retries),
        hybrid_group_retries=packing.get("hybrid_group_retries", PackConfig.hybrid_group_retries),
        min_improvement=float(packing.get("min_improvement", PackConfig.min_improvement)),
        patience=int(packing.get("patience", PackConfig.patience)),
        seed=int(packing.get("seed", PackConfig.seed)),
        placement=str(packing.get("placement", PackConfig.placement)),
        coarse_res_mm=float(packing.get("coarse_res_mm", PackConfig.coarse_res_mm)),
        beam=int(packing.get("beam", PackConfig.beam)),
        angle_cap=int(packing.get("angle_cap", PackConfig.angle_cap)),
        min_edge_frac=float(packing.get("min_edge_frac", PackConfig.min_edge_frac)),
        safety_grid=int(packing.get("safety_grid", PackConfig.safety_grid)),
        edge_contact_weight=float(
            packing.get("edge_contact_weight", PackConfig.edge_contact_weight)
        ),
        nest_alpha=float(packing.get("nest_alpha", PackConfig.nest_alpha)),
        consolidate=bool(packing.get("consolidate", PackConfig.consolidate)),
        ejection_trials=packing.get("ejection_trials", PackConfig.ejection_trials),
        z_bands=packing.get("z_bands", PackConfig.z_bands),
        restarts=packing.get("restarts", PackConfig.restarts),
        straggler_moves=bool(packing.get("straggler_moves", PackConfig.straggler_moves)),
        ordering=str(packing.get("ordering", PackConfig.ordering)),
        support_aware=bool(packing.get("support_aware", PackConfig.support_aware)),
        support_cut_cap_mm=float(packing.get("support_cut_cap_mm", PackConfig.support_cut_cap_mm)),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: PackConfig) -> None:
    if type(cfg.z_bands) is not int or not 1 <= cfg.z_bands <= 16:
        raise ValueError("packing.z_bands must be an integer from 1 to 16")
    if len(cfg.plate_mm) != 2 or any(v <= 0 for v in cfg.plate_mm):
        raise ValueError("printer.plate_mm must be two positive numbers")
    if cfg.build_height_mm <= 0:
        raise ValueError("printer.build_height_mm must be positive")
    if cfg.working_res_mm <= 0:
        raise ValueError("packing.working_res_mm must be positive")
    ratio = cfg.working_res_mm / CANONICAL_RES_MM
    if abs(ratio - round(ratio)) > RES_RATIO_TOL or ratio < 1:
        raise ValueError(
            f"packing.working_res_mm {cfg.working_res_mm} must be an integer multiple "
            f"of canonical res {CANONICAL_RES_MM}"
        )
    if cfg.spacing_mm < 0:
        raise ValueError("packing.spacing_mm must be >= 0")
    if cfg.edge_margin_mm < 0:
        raise ValueError("packing.edge_margin_mm must be >= 0")
    if cfg.rotations < 1:
        raise ValueError("packing.rotations must be >= 1")
    if (
        type(cfg.hybrid_budget_s) not in (int, float)
        or not math.isfinite(cfg.hybrid_budget_s)
        or cfg.hybrid_budget_s < 0
    ):
        raise ValueError("packing.hybrid_budget_s must be finite and >= 0")
    if not isinstance(cfg.hybrid_diverse_openings, bool):
        raise ValueError("packing.hybrid_diverse_openings must be a boolean")
    if not isinstance(cfg.mesh_checkpoints, bool):
        raise ValueError("packing.mesh_checkpoints must be a boolean")
    if not isinstance(cfg.hybrid_balance, bool):
        raise ValueError("packing.hybrid_balance must be a boolean")
    for name in ("hybrid_opening_retries", "hybrid_group_retries", "hybrid_plate_retries"):
        value = getattr(cfg, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"packing.{name} must be a nonnegative integer")
    if cfg.improve_budget_s < 0:
        raise ValueError("packing.improve_budget_s must be >= 0")
    if cfg.min_improvement < 0:
        raise ValueError("packing.min_improvement must be >= 0")
    if cfg.patience < 1:
        raise ValueError("packing.patience must be >= 1")
    if cfg.placement not in ("contact", "bottom_left"):
        raise ValueError('packing.placement must be "contact" or "bottom_left"')
    ratio = cfg.coarse_res_mm / cfg.working_res_mm
    if cfg.coarse_res_mm < cfg.working_res_mm or abs(ratio - round(ratio)) > RES_RATIO_TOL:
        raise ValueError(
            "packing.coarse_res_mm must be an integer multiple of working_res_mm and >= it"
        )
    if cfg.beam < 1:
        raise ValueError("packing.beam must be >= 1")
    if cfg.angle_cap < 1:
        raise ValueError("packing.angle_cap must be >= 1")
    if not (0 < cfg.min_edge_frac <= 1):
        raise ValueError("packing.min_edge_frac must be in (0, 1]")
    if cfg.safety_grid < 0:
        raise ValueError("packing.safety_grid must be >= 0")
    if cfg.edge_contact_weight < 0:
        raise ValueError("packing.edge_contact_weight must be >= 0")
    if not (0.0 <= cfg.nest_alpha <= 1.0):
        raise ValueError("packing.nest_alpha must be in [0, 1]")
    # int() would silently enable costly retries for TOML true or truncate a float.
    if type(cfg.ejection_trials) is not int or cfg.ejection_trials < 0:
        raise ValueError(
            f"packing.ejection_trials must be a nonnegative integer, got {cfg.ejection_trials!r}"
        )
    if type(cfg.restarts) is not int or cfg.restarts < 0:
        raise ValueError(f"packing.restarts must be a nonnegative integer, got {cfg.restarts!r}")
    if cfg.ordering not in ("difficulty", "area"):
        raise ValueError('packing.ordering must be "difficulty" or "area"')
    if cfg.support_cut_cap_mm <= 0:
        raise ValueError("packing.support_cut_cap_mm must be > 0")
