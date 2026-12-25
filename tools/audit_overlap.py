"""Replay the first best halving state and report residuals without exporting it."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import numpy as np
from probe_bands import _prepare

from plate_packer.bands import raster_bands
from plate_packer.cli import _job_cuts
from plate_packer.config import PackConfig, load_config
from plate_packer.diagnostics import Geometry
from plate_packer.export import read_stl_triangles
from plate_packer.feedback import conflicts
from plate_packer.fixed_search import replay_minimum
from plate_packer.footprint_io import file_sha256, load_doc
from plate_packer.improve import _scale_placements
from plate_packer.loading import dilation_radius_px, prepare_mask
from plate_packer.overlap_audit import compare_grids, local_clearance
from plate_packer.packer import Placement, _rotate_in_frame, rotate_bands, rotate_mask


def _refine(
    files: list[Path], cfg: PackConfig, g: Geometry, ps: list[Placement], cache: Path
) -> tuple[Geometry, Geometry]:
    # Keep full-mask transforms and the existing fusion decision fixed.
    cuts = _job_cuts(files, 16)
    fields = []
    raw_fields = []
    raw_bodies = [v.copy() for v in g.bodies]
    radius = dilation_radius_px(cfg.spacing_mm, cfg.working_res_mm)
    for i, path in enumerate(files):
        p = ps[i]
        tris = read_stl_triangles(path)
        field = raster_bands(tris, cuts, cfg.working_res_mm, cfg.spacing_mm)
        full, aff = rotate_mask((field != 0).astype(np.uint8), p.angle)
        if i != p.piece or not np.array_equal(full, g.full[i][p.angle]):
            raise ValueError("refinement changed footprint")
        banded, _ = rotate_bands(field, p.angle, aff, full, 1)
        fields.append({p.angle: banded})
        # Restore the missing border before rotating so removing spacing
        # changes occupancy without moving the model or its rotation center.
        raw = np.pad(raster_bands(tris, cuts, cfg.working_res_mm, 0.0), radius)
        del tris
        if raw.shape != field.shape or (raw & ~field).any():
            raise ValueError("unspaced field is not a subset")
        aligned = np.zeros_like(banded)
        for k in range(16):
            layer = ((raw & (1 << k)) != 0).astype(np.uint8)
            if layer.any():
                aligned[_rotate_in_frame(layer, p.angle, full, aff) != 0] |= 1 << k
        if (aligned & ~banded).any():
            raise ValueError("unspaced field misaligned")
        raw_fields.append({p.angle: aligned})
        if g.fused(i):
            doc = load_doc(cache, file_sha256(path))
            body = np.pad(prepare_mask(doc, 0.0, cfg.working_res_mm, kind="model_body")[0], radius)
            raw_bodies[i][p.angle] = _rotate_in_frame(body, p.angle, full, aff)
    unspaced = replace(g, fields=raw_fields, bodies=raw_bodies)
    if any(g.fused(i) != unspaced.fused(i) for i in range(len(files))):
        raise ValueError("fusion changed")
    return replace(g, fields=fields), unspaced


def _handoff_prefix(history: list[int], limit: int) -> list[int]:
    # The first crossing is a new minimum, so replay_minimum reproduces
    # precisely this state if it sees only this prefix.
    for i, loss in enumerate(history):
        if loss <= limit:
            return history[: i + 1]
    raise ValueError(f"Selected trajectory never reached {limit} hits")


def _group_audit(
    files: list[Path],
    poses: list[Placement],
    cfg: PackConfig,
    cache: Path,
    cuts: np.ndarray,
    border: np.ndarray,
) -> dict:
    from plate_packer.mesh_audit import audit_pairs
    from plate_packer.mesh_optimize import refine_with_groups

    fulls, origins, bodies, fields, rafts = [], [], [], [], []
    for path in files:
        doc = load_doc(cache, file_sha256(path))
        full, origin = prepare_mask(doc, cfg.spacing_mm, cfg.working_res_mm)
        body = (
            prepare_mask(doc, cfg.spacing_mm, cfg.working_res_mm, kind="model_body")[0]
            if cfg.support_aware
            else full
        )
        field = raster_bands(read_stl_triangles(path), cuts, cfg.working_res_mm, cfg.spacing_mm)
        if not np.array_equal(field != 0, full):
            raise ValueError(f"Band and cache geometry disagree for {path}")
        fulls.append(full)
        origins.append(origin)
        bodies.append(body)
        fields.append(field)
        rafts.append(0.0 if np.array_equal(full, body) else (doc.cut_z_mm or 0.0))
    plates = []
    rows = []
    for k in sorted({p.plate for p in poses}):
        start = sorted((p for p in poses if p.plate == k), key=lambda p: p.piece)
        result = refine_with_groups(
            files, start, cfg, fulls, origins, rafts, bodies, fields, border
        )
        pairs = list(combinations([p.piece for p in start], 2))
        rows.extend(audit_pairs(files, result.poses, cfg, cache, pairs))
        plates.append(dict(plate=k + 1, **asdict(result)))
        print(f"Plate {k + 1} group {result.group}", flush=True)
    bad = [r for r in rows if r["distance_mm"] is not None and r["distance_mm"] < cfg.spacing_mm]
    return dict(certified=False, plates=plates, pairs_checked=len(rows), violations=bad)


def main() -> None:
    """Diagnose the lowest overlap across completed halving stages."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Either experiment replaces the default clearance and 16-band scans.",
    )
    for name in ("layout", "trace", "config", "footprints-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--displace-rounds",
        type=int,
        default=0,
        help="Joint translation passes on the fine grid, up to 3 mm per axis per pass",
    )
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument(
        "--group-handoff",
        type=int,
        metavar="HITS",
        help="Refine and retry groups at the first crossing on the best recorded trajectory",
    )
    mesh.add_argument(
        "--mesh-bounds-only",
        action="store_true",
        help="Report inconclusive mesh bounds as unknown without python-fcl",
    )
    mesh.add_argument(
        "--mesh-audit",
        action="store_true",
        help="Measure surface distances for fine-grid conflict pairs (requires python-fcl)",
    )
    mesh.add_argument(
        "--mesh-step-px",
        nargs="+",
        type=int,
        help="Successive joint FCL steps in fine pixels, optionally after displacement",
    )
    parser.add_argument(
        "--escape-radius-px",
        type=int,
        help="Scan final mesh contacts for blockers within this fine-grid radius",
    )
    parser.add_argument(
        "--reinsert",
        nargs=4,
        type=int,
        metavar=("PIECE", "MOVER", "DY", "DX"),
        help="After mesh steps, shift MOVER by fine pixels and reseat PIECE (zero-based IDs)",
    )
    parser.add_argument(
        "--verify-chain", type=Path, help="Audit absolute JSON moves after mesh steps"
    )
    parser.add_argument(
        "--reinsert-pair",
        nargs=5,
        type=int,
        metavar=("FIRST", "SECOND", "MOVER", "DY", "DX"),
        help="Try tighter blocker first after mesh steps and optional chain replay",
    )
    parser.add_argument(
        "--allow-fine-angles",
        action="store_true",
        help="Rebuild unconfigured rotations for --verify-chain only",
    )
    parser.add_argument(
        "--print-check",
        action="store_true",
        help="Preflight all replayed plates through temporary STL export",
    )
    args = parser.parse_args()
    if args.group_handoff is not None and (args.group_handoff < 1 or args.displace_rounds):
        parser.error("--group-handoff requires positive hits and excludes displacement")
    if args.print_check and (not args.verify_chain or args.reinsert_pair):
        parser.error("--print-check requires --verify-chain and excludes --reinsert-pair")
    if args.allow_fine_angles and not args.verify_chain:
        parser.error("--allow-fine-angles requires --verify-chain")
    if args.reinsert_pair and (not args.mesh_step_px or args.reinsert):
        parser.error("--reinsert-pair requires mesh steps and excludes --reinsert")
    if args.verify_chain and (not args.mesh_step_px or args.reinsert):
        parser.error("--verify-chain requires mesh steps and excludes --reinsert")
    if args.verify_chain:
        try:
            moves = json.loads(args.verify_chain.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read chain moves: {exc}")
    if args.reinsert and not args.mesh_step_px:
        parser.error("--reinsert requires --mesh-step-px")
    if args.escape_radius_px is not None and (args.escape_radius_px < 1 or not args.mesh_step_px):
        parser.error("a positive escape radius requires --mesh-step-px")
    if args.mesh_step_px is not None and min(args.mesh_step_px) < 1:
        parser.error("expected a positive mesh translation step")
    if args.displace_rounds < 0:
        parser.error("expected nonnegative displacement rounds")
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    rows = sorted(
        json.loads(args.layout.read_text(encoding="utf-8")), key=lambda r: r["placement"]["piece"]
    )
    files = [Path(r["file"]) for r in rows]
    if not args.config.is_file() or [p.name for p in files] != trace["files"]:
        parser.error("check the original job and config")
    cfg = replace(load_config(args.config), spacing_mm=trace["spacing_mm"])
    for key in ("working_res_mm", "coarse_res_mm"):
        if key in trace and trace[key] != getattr(cfg, key):
            parser.error("resolution differs from trace")
    if trace["radius_px"] != dilation_radius_px(cfg.spacing_mm, cfg.working_res_mm):
        parser.error("dilation radius differs from trace")
    if not any(t.get("overlap") and not t.get("replay_error") for t in trace["halving"]):
        parser.error("no trace to replay")
    cuts = _job_cuts(files, cfg.z_bands)
    if cuts.tolist() != trace["cuts_mm"]:
        raise ValueError("band cuts differ")
    trial = min(
        (t for t in trace["halving"] if t.get("overlap") and not t.get("replay_error")),
        key=lambda t: min(t["overlap"]),
    )
    history = trial["overlap"]
    if args.group_handoff is not None:
        if cfg.spacing_mm <= 0 or cfg.z_bands < 2:
            parser.error("--group-handoff requires positive spacing and multiple bands")
        history = _handoff_prefix(history, args.group_handoff)
    step = history.index(min(history))
    print("Replaying through", step, "target", history[step])
    fine, coarse, factor = _prepare(
        files, cfg, args.footprints_dir, cuts, trace["angle_spacing_mm"]
    )
    ps = replay_minimum(
        coarse, trial["order"], trace["target"], cfg.z_bands, trace["seed"], history
    )
    pairs = compare_grids(coarse, fine, ps, factor, cfg.z_bands)
    if sum(r["coarse"] for r in pairs) != history[step]:
        raise ValueError("reconstructed score mismatch")
    scaled = _scale_placements(ps, factor)
    report: dict = dict(
        step=step,
        cuts_mm=cuts.tolist(),
        trace_includes_resolutions=all(k in trace for k in ("working_res_mm", "coarse_res_mm")),
        files=trace["files"],
        pairs=pairs,
        fine_mm=cfg.working_res_mm,
        coarse_mm=cfg.coarse_res_mm,
        members=[[p.piece for p in ps if p.plate == k] for k in range(trace["target"])],
    )

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    save()
    print("Matched", step + 1, "scores. Fine total", sum(r["fine"] for r in pairs))
    if args.group_handoff is not None:
        border = fine.border
        del coarse, fine
        report["handoff_hits"] = args.group_handoff
        report["mesh_groups"] = _group_audit(files, scaled, cfg, args.footprints_dir, cuts, border)
        save()
        print("Surface violations", len(report["mesh_groups"]["violations"]))
        return
    radius = round(3 / cfg.working_res_mm)
    if args.displace_rounds or args.mesh_audit or args.mesh_bounds_only or args.mesh_step_px:
        from plate_packer.displacement import displace
        from plate_packer.mesh_audit import audit_pairs

        del coarse
        if args.displace_rounds:
            moved, history = displace(
                fine, scaled, cfg.z_bands, rounds=args.displace_rounds, radius=radius
            )
            remaining = conflicts(fine, moved, cfg.z_bands)
            report["radius_px_per_round"] = radius
            report["displacement"] = history
            report["remaining"] = [
                dict(i=i, j=j, plate=moved[i].plate + 1, band=b.bit_length(), fine=n)
                for (i, j, b), n in remaining.items()
            ]
            save()
            print("Displacement", history[-1])
        if args.mesh_step_px:
            from plate_packer.mesh_refine import refine

            start = moved if args.displace_rounds else scaled
            trials = []
            report["mesh_refinement"] = trials
            for step_px in args.mesh_step_px:
                start, stats = refine(files, start, cfg, args.footprints_dir, fine, step_px)
                stats["fine_hits"] = sum(conflicts(fine, start, cfg.z_bands).values())
                trials.append(stats)
                save()
                print("Mesh refinement", stats)
            if args.escape_radius_px:
                from plate_packer.mesh_escape import inspect_contacts

                contacts = [
                    (row["i"], row["j"]) for row in trials[-1]["violations"] if row["after_mm"] == 0
                ]
                report["contact_scan"] = dict(
                    certified=False,
                    radius_px=args.escape_radius_px,
                    pairs=inspect_contacts(
                        files,
                        start,
                        cfg,
                        args.footprints_dir,
                        fine,
                        contacts,
                        args.escape_radius_px,
                    ),
                )
                save()
            replay = fine
            if args.allow_fine_angles:
                from plate_packer.mesh_reinsert import with_replay_angles

                replay = with_replay_angles(files, cfg, args.footprints_dir, fine, cuts, moves)
                report["allow_fine_angles"] = True
            if args.verify_chain:
                from plate_packer.mesh_reinsert import verify_chain

                report["chain_check"] = verify_chain(
                    files, start, cfg, args.footprints_dir, replay, moves
                )
                save()
                if args.print_check:
                    from plate_packer.mesh_reinsert import apply_moves
                    from plate_packer.preflight import check_print

                    poses, _ = apply_moves(start, replay, moves)
                    fulls, origins, rafts = [], [], []
                    for path in files:
                        doc = load_doc(args.footprints_dir, file_sha256(path))
                        full, origin = prepare_mask(doc, cfg.spacing_mm, cfg.working_res_mm)
                        cut = 0.0
                        if cfg.support_aware and doc.body_mask is not None:
                            body, _ = prepare_mask(
                                doc, cfg.spacing_mm, cfg.working_res_mm, kind="model_body"
                            )
                            if not np.array_equal(full, body):
                                cut = doc.cut_z_mm or 0.0
                        fulls.append(full)
                        origins.append(origin)
                        rafts.append(cut)
                    report["print_check"] = check_print(
                        files, poses, cfg, fulls, origins, rafts, cuts
                    )
                    save()
                    if not report["print_check"]["ok"]:
                        raise SystemExit(f"Print checks failed. See {args.out}")
            if args.reinsert_pair:
                from plate_packer.mesh_reinsert import apply_moves, reinsert_pair, verify_chain

                initial = apply_moves(start, replay, moves)[0] if args.verify_chain else start
                result = reinsert_pair(
                    files, initial, cfg, args.footprints_dir, replay, *args.reinsert_pair
                )
                report["pair_search"] = result
                if result["moves"]:
                    result["audit"] = verify_chain(
                        files, initial, cfg, args.footprints_dir, replay, result["moves"]
                    )
                save()
            if args.reinsert:
                from plate_packer.mesh_reinsert import reinsert

                report["reinsertion"] = reinsert(
                    files, start, cfg, args.footprints_dir, fine, *args.reinsert
                )
                save()
        if args.mesh_audit or args.mesh_bounds_only:

            def measure(layout: list[Placement], rows: list[dict]) -> list[dict]:
                ids = sorted({(r["i"], r["j"]) for r in rows if r["fine"]})
                return audit_pairs(
                    files, layout, cfg, args.footprints_dir, ids, bounds_only=args.mesh_bounds_only
                )

            report["bounds_only"] = args.mesh_bounds_only
            report["mesh_before"] = measure(scaled, pairs)
            save()
            if args.displace_rounds:
                report["mesh_after"] = measure(moved, report["remaining"])
                save()
        return
    report["window_px"] = radius
    report["clearance_px"] = local_clearance(fine, scaled, cfg.z_bands, radius)
    save()
    print("Local scan complete")
    if cfg.z_bands < 16 and 16 % cfg.z_bands == 0:
        refined, raw = _refine(files, cfg, fine, scaled, args.footprints_dir)
        no_gap = conflicts(raw, scaled, 16)
        report["refined_cuts_mm"] = _job_cuts(files, 16).tolist()
        report["refined"] = [
            dict(
                i=i,
                j=j,
                plate=scaled[i].plate + 1,
                band=b.bit_length(),
                original_band=(b.bit_length() - 1) * cfg.z_bands // 16 + 1,
                fine=n,
                no_gap=no_gap.get((i, j, b), 0),
            )
            for (i, j, b), n in conflicts(refined, scaled, 16).items()
        ]
        save()
        print("Refined", len(report["refined"]), "pair-band hits")


if __name__ == "__main__":
    main()
