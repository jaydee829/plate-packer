"""Replay the first best halving state and report residuals without exporting it."""

import argparse
import json
from dataclasses import replace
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
from plate_packer.improve import _scale_placements
from plate_packer.overlap_audit import compare_grids, local_clearance
from plate_packer.packer import Placement, rotate_bands, rotate_mask


def _refine(files: list[Path], cfg: PackConfig, g: Geometry, ps: list[Placement]) -> Geometry:
    # Keep full-mask transforms and the existing fusion decision fixed.
    cuts = _job_cuts(files, 16)
    fields = []
    for i, path in enumerate(files):
        p = ps[i]
        field = raster_bands(read_stl_triangles(path), cuts, cfg.working_res_mm, cfg.spacing_mm)
        full, aff = rotate_mask((field != 0).astype(np.uint8), p.angle)
        if i != p.piece or not np.array_equal(full, g.full[i][p.angle]):
            raise ValueError("refinement changed footprint")
        banded, _ = rotate_bands(field, p.angle, aff, full, 1)
        fields.append({p.angle: banded})
    return replace(g, fields=fields)


def main() -> None:
    """Diagnose the lowest overlap across completed halving stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "trace", "config", "footprints-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    rows = sorted(
        json.loads(args.layout.read_text(encoding="utf-8")), key=lambda r: r["placement"]["piece"]
    )
    files = [Path(r["file"]) for r in rows]
    if not args.config.is_file() or [p.name for p in files] != trace["files"]:
        parser.error("check the original job and config")
    cfg = replace(load_config(args.config), spacing_mm=trace["spacing_mm"])
    cuts = _job_cuts(files, cfg.z_bands)
    if cuts.tolist() != trace["cuts_mm"]:
        raise ValueError("band cuts differ")
    trial = min(
        (t for t in trace["halving"] if not t.get("replay_error")), key=lambda t: min(t["overlap"])
    )
    history = trial["overlap"]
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
    report = dict(
        step=step,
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
    radius = round(3 / cfg.working_res_mm)
    report["window_px"] = radius
    report["clearance_px"] = local_clearance(fine, scaled, cfg.z_bands, radius)
    save()
    print("Local scan complete")
    if cfg.z_bands < 16 and 16 % cfg.z_bands == 0:
        refined = _refine(files, cfg, fine, scaled)
        report["refined"] = [
            dict(i=i, j=j, plate=scaled[i].plate + 1, band=b.bit_length(), fine=n)
            for (i, j, b), n in conflicts(refined, scaled, 16).items()
        ]
        save()
        print("Refined", len(report["refined"]), "pair-band hits")


if __name__ == "__main__":
    main()
