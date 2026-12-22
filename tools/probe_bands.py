"""Diagnose a saved multiband job without changing or exporting its layout."""

import argparse
import json
import math
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from plate_packer.angles import angle_candidates
from plate_packer.bands import raster_bands
from plate_packer.cli import _job_cuts
from plate_packer.config import PackConfig, load_config
from plate_packer.diagnostics import (
    Geometry,
    area_bound,
    cross_conflicts,
    legal_counts,
    solve_band,
    validate_layout,
)
from plate_packer.export import read_stl_triangles
from plate_packer.feedback import repair
from plate_packer.fixed_search import Trial, first_orders, halving, paired_orders, search
from plate_packer.footprint import DETECTOR_VERSION
from plate_packer.footprint_io import CANONICAL_RES_MM, file_sha256, has_current_doc, load_doc
from plate_packer.improve import _prerotate_paired, _scale_placements
from plate_packer.loading import conservative_downsample, dilation_radius_px, prepare_mask
from plate_packer.packer import Placement, bottom_left, contact_first, pack, seed_order


def _borders(cfg: PackConfig) -> tuple[np.ndarray, np.ndarray, int]:
    res = cfg.working_res_mm
    factor = round(cfg.coarse_res_mm / res)
    border = np.zeros((round(cfg.plate_mm[1] / res), round(cfg.plate_mm[0] / res)), np.uint8)
    margin = math.ceil(cfg.edge_margin_mm / res)
    if margin:
        border[:margin] = border[-margin:] = 1
        border[:, :margin] = border[:, -margin:] = 1
    coarse = conservative_downsample(border, factor)
    coarse[len(border) // factor :, :] = 1
    coarse[:, border.shape[1] // factor :] = 1
    return border, coarse, factor


def _prepare(
    files: list[Path], cfg: PackConfig, cache: Path, cuts: np.ndarray, angle_spacing: float
) -> tuple[Geometry, Geometry, int]:
    res = cfg.working_res_mm
    border, coarse, factor = _borders(cfg)
    bodies, fulls, angles, fields = [], [], [], []
    for path in files:
        sha = file_sha256(path)
        if not has_current_doc(cache, sha):
            raise ValueError(f"Refresh footprints for {path}")
        doc = load_doc(cache, sha)
        if doc.res_mm_per_px != CANONICAL_RES_MM or (
            cfg.support_aware
            and (
                doc.body_mask is None
                or doc.detector_version != DETECTOR_VERSION
                or (doc.cut_z_mm or 0) > cfg.support_cut_cap_mm
            )
        ):
            raise ValueError(f"Refresh footprint settings for {path}")
        full = prepare_mask(doc, cfg.spacing_mm, res)[0]
        body = (
            prepare_mask(doc, cfg.spacing_mm, res, kind="model_body")[0]
            if cfg.support_aware
            else full
        )
        field = raster_bands(read_stl_triangles(path), cuts, res, cfg.spacing_mm)
        if not np.array_equal(field != 0, full):
            raise ValueError(f"Band and cache geometry disagree for {path}")
        bodies.append(body)
        fulls.append(full)
        fields.append(field)
        # Keep the original angle list and order for matched spacing trials.
        angle_mask = body
        if angle_spacing != cfg.spacing_mm:
            kind = "model_body" if cfg.support_aware else "full_shadow"
            angle_mask = prepare_mask(doc, angle_spacing, res, kind=kind)[0]
        angles.append(
            angle_candidates(
                angle_mask,
                cap=cfg.angle_cap,
                min_edge_frac=cfg.min_edge_frac,
                safety_grid=cfg.safety_grid,
            )
        )
    b, bc, f, fc, z, zc = _prerotate_paired(bodies, fulls, angles, factor, fields)
    return Geometry(b, f, z, border), Geometry(bc, fc, zc, coarse), factor


def _replay(
    fine: Geometry, baseline: list[Placement], layout: list[Placement], factor: int, count: int
) -> tuple[list[Placement], str | None]:
    final = _scale_placements(layout, factor)
    try:
        validate_layout(fine, final, (1 << count) - 1)
    except ValueError as exc:
        return baseline, str(exc)
    return final, None


def main() -> None:
    """Probe independent packings and fixed-resident insertions for a saved job."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "config", "footprints-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plates", type=int, default=3)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Run eight multiband greedy packs with new angles and no saved anchors",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        help="Reduce spacing. Use new angles with --fresh or --fixed-sweeps",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Try simultaneous pair shifts on stalls during feedback repair",
    )
    parser.add_argument(
        "--joint-rotate",
        action="store_true",
        help="Include nearby candidate angles in simultaneous pair moves",
    )
    parser.add_argument(
        "--feedback-steps",
        type=int,
        default=0,
        help="Compare adaptive and fixed penalties instead of probing bands",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=12,
        help="Per band, use two solid orders, two full orders, then perturb full area",
    )
    parser.add_argument(
        "--fixed-sweeps",
        type=int,
        help="Try each piece first on fixed plates with this many global sweeps",
    )
    parser.add_argument(
        "--first",
        type=int,
        action="append",
        help="Restrict fixed starts to these zero-based piece IDs (repeatable)",
    )
    parser.add_argument(
        "--halving", type=int, help="Initial sweep budget for paired first and second piece orders"
    )
    args = parser.parse_args()
    if args.halving is not None and (
        args.halving < 1 or args.fixed_sweeps is not None or args.fresh or args.feedback_steps
    ):
        parser.error("halving needs a positive initial budget and a separate run")
    if args.first and args.fixed_sweeps is None:
        parser.error("--first requires --fixed-sweeps")
    if args.fixed_sweeps is not None and (
        args.fixed_sweeps < 0 or args.fresh or args.feedback_steps
    ):
        parser.error("fixed sweeps must be nonnegative and run separately")
    if args.fresh and args.feedback_steps:
        parser.error("--fresh and --feedback-steps are separate experiments")
    if args.joint_rotate and not args.joint:
        parser.error("--joint-rotate requires --joint")
    if args.joint and args.feedback_steps <= 0:
        parser.error("--joint requires positive --feedback-steps")
    if not args.config.is_file() or min(args.plates, args.trials) < 1:
        parser.error("need an existing config and positive plate and trial counts")
    start = perf_counter()
    cfg = load_config(args.config)
    configured_spacing = cfg.spacing_mm
    if args.spacing_mm is not None:
        if not 0 <= args.spacing_mm <= configured_spacing:
            parser.error("spacing must be between zero and the configured gap")
        cfg = replace(cfg, spacing_mm=args.spacing_mm)
    count = cfg.z_bands
    rows = sorted(
        json.loads(args.layout.read_text(encoding="utf-8")), key=lambda r: r["placement"]["piece"]
    )
    if count < 2 or not rows:
        parser.error("need a nonempty multiband job")
    if args.first and not set(args.first).issubset(range(len(rows))):
        parser.error("first piece outside the job")
    if args.halving is not None and len(rows) < 3:
        parser.error("halving needs at least three pieces")
    files = [Path(r["file"]) for r in rows]
    baseline = [Placement(**r["placement"]) for r in rows]
    if args.feedback_steps:
        if args.feedback_steps < 0 or max(p.plate for p in baseline) != args.plates:
            parser.error("repair requires a positive budget and one overflow plate")
        factor = round(cfg.coarse_res_mm / cfg.working_res_mm)
        if any(p.row % factor or p.col % factor for p in baseline):
            parser.error("repair requires coarse-aligned placements")
    cuts = _job_cuts(files, count)
    print("Cuts", cuts)
    angle_spacing = (
        cfg.spacing_mm
        if args.fresh or args.fixed_sweeps is not None or args.halving is not None
        else configured_spacing
    )
    fine, coarse, factor = _prepare(files, cfg, args.footprints_dir, cuts, angle_spacing)
    capacity = int((fine.border == 0).sum())
    bands = []
    probes = []
    result = dict(
        spacing_mm=cfg.spacing_mm,
        spacing_reduced=cfg.spacing_mm < configured_spacing,
        working_res_mm=cfg.working_res_mm,
        coarse_res_mm=cfg.coarse_res_mm,
        angle_spacing_mm=angle_spacing,
        radius_px=dilation_radius_px(cfg.spacing_mm, cfg.working_res_mm),
        files=[p.name for p in files],
        cuts_mm=cuts.tolist(),
        capacity_px=capacity,
        target=args.plates,
        trials=args.trials,
        bands=bands,
        probes=probes,
    )

    def save() -> None:
        result["seconds"] = perf_counter() - start
        args.out.write_text(json.dumps(result, indent=2, default=int), encoding="utf-8")
        print(round(result["seconds"], 1), "seconds")

    if args.halving is not None:
        base = seed_order([v[0.0] for v in fine.bodies], cfg.ordering)
        trials = []
        result.update(halving=trials, seed=cfg.seed, initial_sweeps=args.halving, base=base)

        def verify(ps: list[Placement]) -> None:
            validate_layout(fine, _scale_placements(ps, factor), (1 << count) - 1)

        def record(budget: int, row: Trial) -> None:
            order, ps, history = row.order, row.layout, row.history
            final = [asdict(p) for p in _scale_placements(ps, factor)] if ps is not None else None
            trials.append(
                dict(
                    budget=budget,
                    order=order,
                    overlap=history,
                    layout=final,
                    fine_valid=final is not None,
                    replay_error=row.error,
                )
            )
            print("Sweeps", budget, order[:2], "best", row.error or min(history))
            save()

        for budget, stage in halving(
            coarse, paired_orders(base), args.plates, count, args.halving, cfg.seed, record, verify
        ):
            print(
                "Stage",
                budget,
                len(stage),
                "best",
                min((min(row.history) for row in stage if row.error is None), default=None),
            )
        return
    if args.fixed_sweeps is not None:
        runs = []
        result["fixed_search"] = runs
        result["seed"] = cfg.seed
        result["sweeps"] = args.fixed_sweeps
        base = seed_order([v[0.0] for v in fine.bodies], cfg.ordering)
        for order in first_orders(base):
            if args.first and order[0] not in args.first:
                continue
            try:
                ps, history = search(coarse, order, args.plates, count, args.fixed_sweeps, cfg.seed)
            except ValueError as exc:
                print("Coarse search rejected", order[0], exc)
                runs.append(
                    dict(
                        order=order,
                        overlap=[],
                        layout=None,
                        fine_valid=False,
                        replay_error=f"coarse: {exc}",
                    )
                )
                save()
                continue
            final = None
            error = None
            if ps is not None:
                scaled = _scale_placements(ps, factor)
                try:
                    validate_layout(fine, scaled, (1 << count) - 1)
                except ValueError as exc:
                    error = str(exc)
                else:
                    final = [asdict(p) for p in scaled]
            runs.append(
                dict(
                    order=order,
                    overlap=history,
                    layout=final,
                    fine_valid=final is not None,
                    replay_error=error,
                )
            )
            print(
                "First",
                order[0],
                "initial",
                history[0],
                "best",
                min(history),
                "valid",
                final is not None,
            )
            save()
        return
    if args.fresh:
        fresh = []
        result["fresh"] = fresh
        pieces = [v[0.0] for v in fine.bodies]
        overflow = {p.piece for p in baseline if p.plate >= args.plates}
        for ordering, promote, choose in product(
            ("difficulty", "area"), (False, True), (contact_first, bottom_left)
        ):
            order = seed_order(pieces, ordering)
            if promote:
                order.sort(key=lambda i: i not in overflow)
            ps = pack(
                pieces,
                coarse.border.shape,
                plate_mask=coarse.border,
                choose=choose,
                prerotated=coarse.bodies,
                boundary=coarse.full,
                bands=coarse.fields,
                order=order,
                edge_weight=cfg.edge_contact_weight,
                nest_alpha=cfg.nest_alpha,
            )
            validate_layout(coarse, ps, (1 << count) - 1)
            final = _scale_placements(ps, factor)
            validate_layout(fine, final, (1 << count) - 1)
            sizes = np.bincount([p.plate for p in final]).tolist()
            print(ordering, promote, choose.__name__, sizes)
            fresh.append(
                dict(
                    order=order,
                    ordering=ordering,
                    promote=promote,
                    choose=choose.__name__,
                    sizes=sizes,
                    layout=[asdict(p) for p in final],
                )
            )
            save()
        return
    validate_layout(fine, baseline, (1 << count) - 1)
    print("Validated baseline")
    save()
    if args.feedback_steps:
        initial = [replace(p, row=p.row // factor, col=p.col // factor) for p in baseline]
        validate_layout(coarse, initial, (1 << count) - 1)
        if args.spacing_mm is not None:
            for k in range(count):
                mandatory, bound = area_bound(fine, 1 << k)
                shadow = sum(int(fine.plane(p.piece, p.angle, 1 << k).sum()) for p in baseline)
                bands.append(
                    dict(mandatory_px=mandatory, lower_bound=bound, summed_shadow_px=shadow)
                )
                print("Band", k + 1, bands[-1])
            save()
            for p in baseline:
                if p.plate >= args.plates:
                    counts, joint = legal_counts(fine, baseline, p.piece, args.plates, count)
                    probes.append(dict(piece=p.piece, counts=counts, joint=joint))
                    print(files[p.piece].name, counts, joint)
                    save()
        for reverse, enabled in product((False, True), (True, False)):
            label = "adaptive" if enabled else "fixed"
            if reverse:
                label += "_reverse"
            layout, history = repair(
                coarse,
                initial,
                count,
                steps=args.feedback_steps,
                seed=cfg.seed,
                feedback=enabled,
                reverse=reverse,
                joint=args.joint,
                rotate=args.joint_rotate,
            )
            final, error = _replay(fine, baseline, layout, factor, count)
            if error is not None:
                print(label, "Fine replay rejected candidate, retaining baseline", error)
            sizes = np.bincount([p.plate for p in final]).tolist()
            print(
                label,
                sizes,
                history[-1] if history else None,
                min(history, key=lambda x: sum(x["overlap"]), default=None),
            )
            result[label] = dict(
                replay_spacing_mm=cfg.spacing_mm,
                joint=args.joint,
                rotate=args.joint_rotate,
                fine_valid=error is None,
                replay_error=error,
                sizes=sizes,
                history=history,
                layout=[asdict(p) for p in final],
                seed=cfg.seed,
                steps=args.feedback_steps,
            )
            save()
        return
    rng = np.random.default_rng(cfg.seed)
    for k in range(count):
        bit = 1 << k
        mandatory, bound = area_bound(fine, bit)
        areas = [int(fine.plane(i, 0.0, bit).sum()) for i in range(len(files))]
        active = [i for i, a in enumerate(areas) if a]
        solids = [int(fine.plane(i, 0.0, bit, fine.fused(i)).sum()) for i in range(len(files))]
        orders = []
        for j in range(args.trials):
            scores = (
                solids
                if j < 2
                else areas
                if j < 4
                else np.array(areas) * rng.uniform(0.65, 1.35, len(files))
            )
            orders.append(sorted(active, key=lambda i: -scores[i]))
        print(
            "Band",
            k + 1,
            len(active),
            "active",
            mandatory / (capacity * args.plates),
            "mandatory",
            bound,
            "bound",
        )
        ps = _scale_placements(solve_band(coarse, bit, orders), factor)
        validate_layout(fine, ps, bit)
        collisions = [cross_conflicts(fine, ps, 1 << t) for t in range(count)]
        sizes = np.bincount([p.plate for p in ps]).tolist() if ps else []
        bands.append(
            dict(
                mandatory_px=mandatory,
                lower_bound=bound,
                shadow_px=areas,
                solid_px=solids,
                sizes=sizes,
                layout=[asdict(p) for p in ps],
                conflicts=collisions,
            )
        )
        print(sizes, "transfer conflicts", list(map(len, collisions)))
        save()
    for p in baseline:
        if p.plate >= args.plates:
            counts, joint = legal_counts(fine, baseline, p.piece, args.plates, count)
            print(files[p.piece].name, counts, joint)
            probes.append(dict(piece=p.piece, counts=counts, joint=joint))
            save()


if __name__ == "__main__":
    main()
