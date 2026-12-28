"""plate-packer CLI (typer). Subcommands: footprints (generate cache docs), pack."""

import gc
import importlib
import math
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import typer

from plate_packer.angles import angle_candidates
from plate_packer.bands import raster_bands
from plate_packer.config import _validate, load_config
from plate_packer.export import (
    export_plates,
    load_piece_mesh,
    placement_transform,
    read_stl_triangles,
    verify_export_bands,
    verify_plate,
)
from plate_packer.footprint import DETECTOR_VERSION, extract_footprints
from plate_packer.footprint_io import (
    CANONICAL_RES_MM,
    file_sha256,
    has_current_doc,
    load_doc,
    save_doc,
)
from plate_packer.improve import BandRotationError, improve
from plate_packer.loading import prepare_mask
from plate_packer.packer import (
    CHOOSERS,
    _fits,
    pack,
    rotate_bands,
    rotate_mask,
    rotate_pair,
    seed_order,
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main():
    """plate-packer: pack pre-supported resin models onto build plates."""


_EXTENSIONS = {".stl", ".obj"}


def _z_extent(path: Path) -> tuple[float, float]:
    # Export preserves world Z. Normalizing each mesh independently would
    # silently compare different physical heights for offset meshes.
    tris = (
        read_stl_triangles(path)
        if path.suffix.lower() == ".stl"
        else load_piece_mesh(path).triangles
    )
    z = tris[np.isfinite(tris).all(axis=(1, 2)), :, 2]
    if not z.size:
        raise typer.BadParameter(f"{path.name} has no finite triangles")
    return float(z.min()), float(z.max())


def _job_cuts(files: list[Path], count: int) -> np.ndarray:
    extents = []
    for f in files:
        try:
            extents.append(_z_extent(f))
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(f"Cannot measure Z for {f.name}. {exc}") from exc
    low = min(lo for lo, _ in extents)
    for f, (lo, _) in zip(files, extents, strict=True):
        if abs(lo) > CANONICAL_RES_MM or lo - low > CANONICAL_RES_MM:
            raise typer.BadParameter(
                f"{f.name} has minimum Z {lo:g} mm. Seat each mesh at Z=0 "
                f"within {CANONICAL_RES_MM} mm of the bed and each other before banded packing."
            )
    return np.linspace(low, max(hi for _, hi in extents), count + 1)[1:-1]


_BAND_HINT = "Rebuild with --force and check working_res_mm. Use z_bands=1 to disable nesting."


def _discover(paths: list[Path], *, output_dir: Path | None = None) -> list[Path]:
    output = output_dir.resolve() if output_dir is not None else None
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            root = p.resolve()
            if output == root:
                raise typer.BadParameter("The output directory cannot be the input directory.")
            meshes = (q.resolve() for q in sorted(p.rglob("*")) if q.suffix.lower() in _EXTENSIONS)
            if output is not None and output.is_relative_to(root):
                meshes = (q for q in meshes if not q.is_relative_to(output))
            files.extend(meshes)
        elif p.suffix.lower() in _EXTENSIONS:
            files.append(p.resolve())
    # Dedupe while preserving order, using resolved paths
    return list(dict.fromkeys(files))


def _read_selection(from_file: Path) -> list[Path]:
    """Read newline-separated input paths from a list file (blank lines and
    #-comment lines ignored). Paths resolve relative to the current directory.
    Raises typer.BadParameter if the list file or any listed path is missing."""
    if not from_file.exists():
        raise typer.BadParameter(f"--from-file: {from_file} does not exist")
    entries = [
        Path(s)
        for line in from_file.read_text(encoding="utf-8-sig").splitlines()
        if (s := line.strip()) and not s.startswith("#")
    ]
    missing = [p for p in entries if not p.exists()]
    if missing:
        listed = ", ".join(str(p) for p in missing)
        raise typer.BadParameter(f"--from-file lists missing path(s): {listed}")
    return entries


@app.command()
def footprints(
    paths: list[Path] = typer.Argument(..., exists=True),  # noqa: B008
    footprints_dir: Path = typer.Option(  # noqa: B008
        None, help="cache dir (default: config.toml or ./footprints)"
    ),
    force: bool = typer.Option(False, help="regenerate even if a current doc exists"),
):
    """Generate footprint cache documents for STL/OBJ files."""
    out_dir = footprints_dir or load_config(None).footprints_dir
    cap = load_config(None).support_cut_cap_mm
    files = _discover(paths)
    if not files:
        typer.echo("no STL/OBJ files found")
        return
    written = skipped = 0
    failures: list[tuple[Path, str]] = []
    for f in files:
        try:
            sha = file_sha256(f)
            if not force and has_current_doc(out_dir, sha):
                skipped += 1
                continue
            full, body, origin, cut, stats = extract_footprints(
                load_piece_mesh(f), CANONICAL_RES_MM, cap
            )
            save_doc(
                out_dir,
                sha,
                full,
                origin,
                stats,
                res_mm_per_px=CANONICAL_RES_MM,
                body_mask=body,
                cut_z_mm=cut,
                detector_version=DETECTOR_VERSION,
            )
            written += 1
            typer.echo(
                f"  {f.name}: ok ({stats['mask_px'][1]}x{stats['mask_px'][0]}px, cut={cut:.2f}mm)"
            )
        except Exception as e:  # per-file failures never halt the batch
            failures.append((f, str(e)))
            typer.echo(f"  {f.name}: FAILED ({e})")
    typer.echo(f"{written} written, {skipped} skipped, {len(failures)} failed -> {out_dir}")
    if failures:
        raise typer.Exit(code=1)


@app.command("pack")
def pack_command(
    paths: list[Path] = typer.Argument(None, exists=True),  # noqa: B008
    config: Path = typer.Option(None, help="config TOML (default ./config.toml)"),  # noqa: B008
    out: Path = typer.Option(None, help="output dir (default: config output_dir)"),  # noqa: B008
    footprints_dir: Path = typer.Option(None, help="cache dir (default: config)"),  # noqa: B008
    from_file: Path = typer.Option(  # noqa: B008
        None,
        "--from-file",
        help="read newline-separated input paths from a file "
        "(# comments and blank lines ignored); unioned with PATHS",
    ),
    hybrid: bool = typer.Option(
        True, "--hybrid/--no-hybrid", help="Try halving and mesh refinement after raster packing."
    ),
    mesh_refine: bool = typer.Option(
        False,
        "--mesh-refine",
        help="Try one fewer plate with python-fcl and preflight before export.",
    ),
    mesh_iterative: bool = typer.Option(
        False,
        "--mesh-iterative",
        help="Try one fewer plate with coarse-to-fine mesh refinement and preflight.",
    ),
    no_verify: bool = typer.Option(False, "--no-verify", help="skip shadow and Z band checks"),
    force: bool = typer.Option(False, help="regenerate footprint docs even if current"),
    budget: float = typer.Option(
        None,
        "--budget",
        help="coarse-search budget in seconds (0 = plain greedy; default: config). "
        "Up to (beam+1) fine packs, ejection retries, FCL and preflight run outside this budget.",
    ),
    hybrid_budget: float | None = typer.Option(
        None,
        "--hybrid-budget",
        help="Seconds for hybrid prep and halving after raster packing (0 disables both). "
        "Mesh refinement and preflight run outside this budget.",
    ),
    seed: int = typer.Option(None, help="improvement search RNG seed (default: config)"),
    coarse_res: float = typer.Option(
        None, "--coarse-res", help="coarse search resolution mm/px (default: config)"
    ),
    beam: int = typer.Option(None, "--beam", help="fine-refinement beam width (default: config)"),
):
    """Pack STL/OBJ files onto build plates and export one merged STL per plate."""
    cfg = load_config(config)
    if hybrid_budget is not None:
        if not math.isfinite(hybrid_budget) or hybrid_budget < 0:
            raise typer.BadParameter("--hybrid-budget must be finite and >= 0")
        cfg = replace(cfg, hybrid_budget_s=hybrid_budget)
    if mesh_refine or mesh_iterative:
        if no_verify or cfg.z_bands < 2 or cfg.spacing_mm <= 0:
            raise typer.BadParameter(
                "Mesh refinement requires verification, positive spacing and z_bands >= 2"
            )
        try:
            importlib.import_module("fcl")
        except ImportError as exc:
            raise typer.BadParameter(
                "Run with uv run --with python-fcl==0.7.0.11 plate-packer pack ..."
            ) from exc
    if coarse_res is not None or beam is not None:
        cfg = replace(
            cfg,
            coarse_res_mm=cfg.coarse_res_mm if coarse_res is None else coarse_res,
            beam=cfg.beam if beam is None else beam,
        )
        _validate(cfg)
    fp_dir = footprints_dir or cfg.footprints_dir
    out_dir = out or cfg.output_dir
    res = cfg.working_res_mm
    inputs = list(paths) if paths else []
    if from_file is not None:
        inputs += _read_selection(from_file)
    files = _discover(inputs, output_dir=out_dir)
    if not files:
        typer.echo("no STL/OBJ files found")
        return

    # Stage 1+2: ensure cache docs, prepare masks, validate. Collect ALL errors.
    raft_cuts: list[float] = []
    plate_shape = (round(cfg.plate_mm[1] / res), round(cfg.plate_mm[0] / res))
    plate_mask = np.zeros(plate_shape, np.uint8)
    m_px = math.ceil(cfg.edge_margin_mm / res) if cfg.edge_margin_mm > 0 else 0
    if m_px:
        plate_mask[:m_px, :] = plate_mask[-m_px:, :] = 1
        plate_mask[:, :m_px] = plate_mask[:, -m_px:] = 1

    errors: list[tuple[Path, str]] = []
    piece_files: list[Path] = []
    masks: list[np.ndarray] = []
    full_masks: list[np.ndarray] = []
    origins: list[tuple[float, float]] = []
    areas: list[int] = []
    for f in files:
        try:
            sha = file_sha256(f)
            if force or not has_current_doc(fp_dir, sha):
                full, body, origin, cut, stats = extract_footprints(
                    load_piece_mesh(f), CANONICAL_RES_MM, cfg.support_cut_cap_mm
                )
                save_doc(
                    fp_dir,
                    sha,
                    full,
                    origin,
                    stats,
                    res_mm_per_px=CANONICAL_RES_MM,
                    body_mask=body,
                    cut_z_mm=cut,
                    detector_version=DETECTOR_VERSION,
                )
            doc = load_doc(fp_dir, sha)
            body_ok = True
            if cfg.support_aware and (
                doc.body_mask is None
                or doc.detector_version != DETECTOR_VERSION
                # An over-cap cached cut (e.g. from the pre-ADR-015 5mm default)
                # would defeat the fusion-zone ceiling: re-extract under the
                # active cap. cut_z_mm <= cap stays valid regardless of the cap
                # it was found under.
                or (doc.cut_z_mm or 0.0) > cfg.support_cut_cap_mm
            ):
                try:
                    full, body, origin, cut, stats = extract_footprints(
                        load_piece_mesh(f), CANONICAL_RES_MM, cfg.support_cut_cap_mm
                    )
                    save_doc(
                        fp_dir,
                        sha,
                        full,
                        origin,
                        stats,
                        res_mm_per_px=CANONICAL_RES_MM,
                        body_mask=body,
                        cut_z_mm=cut,
                        detector_version=DETECTOR_VERSION,
                    )
                    doc = load_doc(fp_dir, sha)
                except Exception as e:
                    typer.echo(f"  {f.name}: body-mask extraction failed ({e}); using full shadow")
                    body_ok = False
            if doc.z_height_mm > cfg.build_height_mm:
                errors.append(
                    (
                        f,
                        f"height {doc.z_height_mm:.1f}mm exceeds build height "
                        f"{cfg.build_height_mm:.1f}mm",
                    )
                )
                continue
            if cfg.z_bands > 1 and doc.res_mm_per_px != CANONICAL_RES_MM:
                raise ValueError(f"Unexpected cached resolution {doc.res_mm_per_px}. {_BAND_HINT}")
            use_body = cfg.support_aware and doc.body_mask is not None and body_ok
            pack_kind = "model_body" if use_body else "full_shadow"
            mask, origin = prepare_mask(doc, cfg.spacing_mm, res, kind=pack_kind)
            if use_body:
                full_mask, _ = prepare_mask(doc, cfg.spacing_mm, res, kind="full_shadow")
            else:
                full_mask = mask
            # Same predicate pack()/improve() would run with validate=True; call
            # it directly so the two never drift (both later run validate=False).
            # Validate against the FULL mask -- it, not the body, must clear an
            # empty plate (the body may be smaller/off-center after base removal).
            cand = angle_candidates(
                mask,
                cap=cfg.angle_cap,
                min_edge_frac=cfg.min_edge_frac,
                safety_grid=cfg.safety_grid,
            )
            fits = any(_fits(plate_mask, rotate_mask(full_mask, a)[0]) for a in cand)
            if not fits:
                errors.append((f, "does not fit an empty plate at any rotation"))
                continue
            undilated, _ = prepare_mask(doc, 0.0, res, kind=pack_kind)
            piece_files.append(f)
            if cfg.z_bands > 1:
                raft_cuts.append(
                    (doc.cut_z_mm or 0.0) if not np.array_equal(mask, full_mask) else 0.0
                )
            masks.append(mask)
            full_masks.append(full_mask)
            origins.append(origin)
            areas.append(int(undilated.sum()))
        except Exception as e:
            errors.append((f, str(e)))
    if errors:
        typer.echo(f"{len(errors)} piece(s) cannot be packed:")
        for f, msg in errors:
            typer.echo(f"  {f.name}: {msg}")
        raise typer.Exit(code=1)

    # Stage 3: pack (placements come back sorted by piece index). budget > 0
    # wraps greedy in the improvement search; per-piece validation already ran.
    choose = CHOOSERS[cfg.placement]
    cuts = None
    band_fields = None
    export_parts: list[tuple[str, int, float]] = []
    if cfg.z_bands > 1:
        cuts = _job_cuts(piece_files, cfg.z_bands)
        if no_verify:
            typer.echo("Warning: skipping exported Z band checks and XY verification.", err=True)
        band_fields = []
        for path, full, raft_cut in zip(piece_files, full_masks, raft_cuts, strict=True):
            triangles = load_piece_mesh(path).triangles
            field = raster_bands(triangles, cuts, res, cfg.spacing_mm)
            if not np.array_equal(field != 0, full):
                raise typer.BadParameter(
                    f"{path.name}: Z bands disagree with cached full shadow. {_BAND_HINT}"
                )
            band_fields.append(field)
            export_parts.append((path.name, len(triangles), raft_cut))
            del triangles
    budget_s = cfg.improve_budget_s if budget is None else budget
    if cfg.ejection_trials and (not cfg.consolidate or budget_s <= 0):
        typer.echo(
            "ejection_trials inactive. Enable consolidation and use a positive budget.", err=True
        )
    seed_val = cfg.seed if seed is None else seed
    improve_line = None
    consolidation_line = None
    skip = next(
        (
            reason
            for condition, reason in (
                (not hybrid, "disabled"),
                (mesh_refine or mesh_iterative, "local mesh mode"),
                (budget_s <= 0, "greedy only"),
                (cfg.hybrid_budget_s == 0, "zero hybrid budget"),
                (no_verify, "verification disabled"),
                (not cfg.consolidate, "consolidation disabled"),
                (cfg.z_bands < 2, "single band"),
                (cfg.spacing_mm <= 0, "zero spacing"),
                (len(masks) < 2, "one piece"),
            )
            if condition
        ),
        None,
    )
    if skip is None:
        typer.echo(
            f"Hybrid search has a separate {cfg.hybrid_budget_s:g} s budget. "
            "FCL and preflight can add minutes and require several GB of RAM."
        )
    if budget_s > 0:
        try:
            res_improve = improve(
                masks,
                plate_shape,
                plate_mask=plate_mask,
                choose=choose,
                budget_s=budget_s,
                min_improvement=cfg.min_improvement,
                patience=cfg.patience,
                seed=seed_val,
                working_res_mm=res,
                coarse_res_mm=cfg.coarse_res_mm,
                beam=cfg.beam,
                angle_cap=cfg.angle_cap,
                min_edge_frac=cfg.min_edge_frac,
                safety_grid=cfg.safety_grid,
                edge_contact_weight=cfg.edge_contact_weight,
                nest_alpha=cfg.nest_alpha,
                consolidate=cfg.consolidate,
                ejection_trials=cfg.ejection_trials,
                band_fields=band_fields,
                restarts=cfg.restarts,
                straggler_moves=cfg.straggler_moves,
                ordering=cfg.ordering,
                boundary_pieces=full_masks if cfg.support_aware else None,
                validate=False,
                on_improve=lambda evals, plates, fit: typer.echo(
                    f"  improve: eval {evals}: {plates} plate(s), fitness {fit:.4f}"
                ),
            )
        except BandRotationError as exc:
            raise typer.BadParameter(f"{piece_files[exc.index].name}, {exc}. {_BAND_HINT}") from exc
        placements = res_improve.placements
        improve_line = (
            f"improvement: {res_improve.evaluations} evaluations, "
            f"{res_improve.improvements} improvements, "
            f"fitness {res_improve.fitness_initial:.4f} -> {res_improve.fitness_final:.4f}, "
            f"restarts {res_improve.restarts_used}/{cfg.restarts}"
        )
        if cfg.consolidate:
            n = res_improve.plates_dropped
            consolidation_line = (
                f"consolidation: dropped {n} plate"
                if n == 1
                else f"consolidation: dropped {n} plates"
                if n
                else "consolidation: no plates dropped"
            )
    elif cfg.support_aware or band_fields is not None:
        prerot, bound = [], []
        band_variants = []
        for i in range(len(masks)):
            cand = angle_candidates(
                masks[i],
                cap=cfg.angle_cap,
                min_edge_frac=cfg.min_edge_frac,
                safety_grid=cfg.safety_grid,
            )
            b, fd, zd = {}, {}, {}
            for a in cand:
                fr, br, affine = rotate_pair(full_masks[i], masks[i], a)
                if band_fields is not None:
                    try:
                        zd[a], _ = rotate_bands(band_fields[i], a, affine, fr, 1)
                    except ValueError as exc:
                        raise typer.BadParameter(
                            f"{piece_files[i].name}, angle {a:g} degrees: {exc}. {_BAND_HINT}"
                        ) from exc
                fd[a], b[a] = fr, br
            band_variants.append(zd)
            prerot.append(b)
            bound.append(fd)
        placements = pack(
            masks,
            plate_shape,
            plate_mask=plate_mask,
            choose=choose,
            prerotated=prerot,
            boundary=bound,
            bands=band_variants if band_fields is not None else None,
            order=seed_order(masks, cfg.ordering),
            validate=False,
            edge_weight=cfg.edge_contact_weight,
            nest_alpha=cfg.nest_alpha,
        )
        del band_variants, prerot, bound
    else:
        prerot = [
            {
                a: rotate_mask(masks[i], a)[0]
                for a in angle_candidates(
                    masks[i],
                    cap=cfg.angle_cap,
                    min_edge_frac=cfg.min_edge_frac,
                    safety_grid=cfg.safety_grid,
                )
            }
            for i in range(len(masks))
        ]
        placements = pack(
            masks,
            plate_shape,
            plate_mask=plate_mask,
            choose=choose,
            prerotated=prerot,
            order=seed_order(masks, cfg.ordering),
            validate=False,
            edge_weight=cfg.edge_contact_weight,
        )

    # Echo the search summary before export so the (expensive) fitness result
    # is visible even if a downstream export/verify stage fails on a large job.
    if improve_line:
        typer.echo(improve_line)
    if consolidation_line:
        typer.echo(consolidation_line)

    if mesh_refine or mesh_iterative:
        from plate_packer.mesh_optimize import consolidate_mesh

        assert cuts is not None and band_fields is not None
        previous = sorted(placements, key=lambda p: p.piece)
        try:
            placements, checks = consolidate_mesh(
                piece_files,
                previous,
                cfg,
                full_masks,
                origins,
                raft_cuts,
                cuts,
                masks,
                band_fields,
                plate_mask,
                iterative=mesh_iterative,
            )
        except (ValueError, RuntimeError) as exc:
            raise typer.BadParameter(f"Mesh preflight stopped export: {exc}") from exc
        if placements is previous:
            typer.echo(f"Mesh refinement retained the original layout. Candidate checks: {checks}")
        else:
            typer.echo(f"Mesh refinement saved one plate. Checked {checks['pairs_checked']} pairs.")
    accepted_hashes: list[str] = []
    if skip is None and max(p.plate for p in placements) == 0:
        skip = "already one plate"
    if skip is not None:
        hybrid_line = f"Hybrid search skipped ({skip})"
    else:
        from plate_packer.hybrid import consolidate_hybrid

        assert cuts is not None and band_fields is not None
        typer.echo("Hybrid search starting")
        placements, hybrid_line = consolidate_hybrid(
            piece_files,
            placements,
            replace(cfg, seed=seed_val),
            full_masks,
            origins,
            raft_cuts,
            cuts,
            masks,
            band_fields,
            plate_mask,
            monotonic() + cfg.hybrid_budget_s,
            accepted_hashes=accepted_hashes,
        )
        hybrid_line += f" (hybrid budget {cfg.hybrid_budget_s:g} s)"
        typer.echo(hybrid_line)
    # Stage 4: exact transforms + export. When support-aware, the placement
    # anchor (row, col) lives in the FULL-shadow frame (rotate_pair's shared
    # canvas), so the transform is derived from the full mask, not the body
    # used for packing; off support-aware, full_masks[i] is masks[i].
    transforms = []
    for pl in placements:
        ref = full_masks[pl.piece] if cfg.support_aware else masks[pl.piece]
        _, aff = rotate_mask(ref, pl.angle)
        transforms.append(
            placement_transform(origins[pl.piece], aff, pl.row, pl.col, res, cfg.plate_mm)
        )
    if accepted_hashes:
        plate_files = export_plates(piece_files, placements, transforms, out_dir, finite_only=True)
    else:
        plate_files = export_plates(piece_files, placements, transforms, out_dir)

    # Stage 5: report, built (and written) BEFORE verification so the mask
    # arrays can be freed ahead of reloading multi-hundred-MB merged plates,
    # and so the report survives a verify failure for inspection.
    usable = plate_shape[0] * plate_shape[1] - int(plate_mask.sum())
    lines = []
    if cuts is not None:
        lines.append(
            f"Z bands: {cfg.z_bands}, interior boundaries (mm): "
            + ", ".join(f"{z:.4f}" for z in cuts)
        )
    for idx, path in enumerate(plate_files):
        on_plate = [pl for pl in placements if pl.plate == idx]
        pct = sum(areas[pl.piece] for pl in on_plate) / usable
        label = "occupied" if cuts is None else "summed projected area / usable area"
        lines.append(f"{path.name}: {len(on_plate)} pieces, {pct:.1%} {label}")
        for pl in on_plate:
            t4 = transforms[pl.piece]
            ref = full_masks[pl.piece] if cfg.support_aware else masks[pl.piece]
            rm, _ = rotate_mask(ref, pl.angle)
            rr, cc = np.nonzero(rm)
            cx = (pl.col + cc.mean()) * res - cfg.plate_mm[0] / 2
            cy = (pl.row + rr.mean()) * res - cfg.plate_mm[1] / 2
            rot = math.degrees(math.atan2(t4[1, 0], t4[0, 0])) % 360
            lines.append(
                f"  {piece_files[pl.piece].name}  x={cx:+.1f}mm  y={cy:+.1f}mm  rot={rot:.1f}deg"
            )
    lines.append(f"{len(piece_files)} pieces -> {len(plate_files)} plate(s)")
    if improve_line:
        lines.append(improve_line)
    if consolidation_line:
        lines.append(consolidation_line)
    lines.append(hybrid_line)
    matched = True
    if accepted_hashes:
        # Only the identical STL bytes inherit the mesh preflight decision.
        matched = [file_sha256(path) for path in plate_files] == accepted_hashes
        lines.append(
            "Final STLs match hybrid mesh preflight."
            if matched
            else "FAILED: Final STL differs from hybrid preflight. Output kept for inspection."
        )
    report = "\n".join(lines)
    (Path(out_dir) / "report.txt").write_text(report + "\n", encoding="utf-8")

    # Stage 6: self-check (subset assertion per plate).
    if not matched:
        typer.echo(lines[-1])
        raise typer.Exit(code=1)
    if not accepted_hashes and not no_verify:
        occs = [np.zeros(plate_shape, np.uint8) for _ in plate_files]
        for pl in placements:
            ref = full_masks[pl.piece] if cfg.support_aware else masks[pl.piece]
            rm, _ = rotate_mask(ref, pl.angle)
            occs[pl.plate][pl.row : pl.row + rm.shape[0], pl.col : pl.col + rm.shape[1]] |= rm
        # Free everything the verify loop doesn't need; the reloaded plate
        # triangle soups are the peak allocation of the whole run.
        del masks, full_masks, band_fields
        gc.collect()
        failed = 0
        for idx, (path, occ) in enumerate(zip(plate_files, occs, strict=True)):
            triangles = read_stl_triangles(path)
            n = verify_plate(triangles, occ, res, cfg.plate_mm, cfg.spacing_mm)
            status = "ok" if n == 0 else f"FAILED ({n} px outside prediction)"
            if cuts is not None and n == 0:
                parts = [export_parts[p.piece] for p in placements if p.plate == idx]
                try:
                    verify_export_bands(triangles, parts, cuts, res, cfg.plate_mm, cfg.spacing_mm)
                    status += " (exported Z bands: ok)"
                except ValueError as exc:
                    status = f"FAILED ({exc})"
                    n = 1
            del triangles
            typer.echo(f"  verify {path.name}: {status}")
            failed += n > 0
        if failed:
            typer.echo(f"self-check failed on {failed} plate(s); output kept for inspection")
            raise typer.Exit(code=1)

    typer.echo(report)
