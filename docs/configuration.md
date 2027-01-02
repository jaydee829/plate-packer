# Configuration Reference

All knobs live in `config.toml` (or a file passed via `plate-packer pack
--config`). **Every key is optional**: a missing file or missing key falls
back to the default below; unknown keys are ignored. Values are validated on
load — a bad value fails fast with the messages noted per knob.

**Single-source rule:** this file documents every `PackConfig` field.
`tests/test_docs.py` fails CI if a knob is added without documenting it here.

The CLI enables `nest_alpha`, `consolidate` and `straggler_moves` by default.
Library callers opt in explicitly. Both the CLI and the library default
`restarts` and `ejection_trials` to zero.

Restarts and ejections are opt-in. Both counts require nonnegative TOML
integers. Floats and booleans are rejected to prevent accidental retries.
Each ejection trial rebuilds occupancy and repeats the placement search.
On the 30-piece Tome benchmark (seed 0), 301 retries increased elapsed time
from 1h 23m to 4h 05m with no improvement. Leave them off for routine runs.

## `[printer]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `plate_mm` | `[float, float]` | `[197.0, 122.0]` | two positive numbers | Usable build-plate size in mm, `[width (X), depth (Y)]`. Default: Anycubic Photon Mono X 6K. |
| `build_height_mm` | float | `245.0` | > 0 | Maximum print height. Taller pieces are hard per-piece errors before packing starts (never mysterious spillover). |

## `[packing]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `working_res_mm` | float | `0.1` | integer multiple of the canonical cache resolution 0.05 | Raster resolution (mm/px) the packer works at. Cached footprints are stored at 0.05 mm/px and downsampled on load (ADR-009). |
| `spacing_mm` | float | `1.0` | >= 0 | True minimum gap between pieces, applied by dilation at load time (ADR-010); the packer itself is margin-unaware. Bump for beefier supports. |
| `edge_margin_mm` | float | `0.0` | >= 0 | Dead border of the plate masked off as unusable. |
| `rotations` | int | `8` | >= 1 | **Legacy.** Uniform rotation count for direct library `pack(rotations=)` calls; the CLI ignores it — the CLI's rotation set is shape-aware angles (`angle_cap`, `min_edge_frac`) unioned with the `safety_grid` backstop (ADR-012). |
| `improve_budget_s` | float | `2700.0` | >= 0 | Coarse ordering time in seconds. Override with `--budget`. Zero selects greedy packing and skips hybrid search. |
| `hybrid_budget_s` | float | `2700.0` | finite, >= 0 | Independent seconds for hybrid preparation and successive halving after raster packing. Override with `--hybrid-budget`. Zero skips this stage. The deadline is checked between sweeps. This limits coarse work only. Mesh refinement and preflight pause the coarse timer between retries at the same plate count. Total elapsed time can exceed the budget by the duration of all mesh attempts. |
| `hybrid_opening_retries` | int | `2` | >= 0 | Maximum additional mesh handoffs per target. Zero stops at the first handoff. Up to six alternative starting pairs and one fresh random walk compete for these slots. |
| `hybrid_diverse_openings` | bool | `false` | | In multi-plate hybrid search, skip identical starting poses and give promising openings a second path with plate assignments fixed. With no duplicates, allow one extra first-round path. Keep the original survivor cap. |
| `hybrid_balance` | bool | `false` | | Rank hybrid openings by total plus peak plate overlap. With three or more occupied plates, defer handoffs with more than half the overlap on one plate. Refine the highest overlap first and exhaust its retries before continuing. On multi-plate handoffs, even with zero retries, a plate that fails to establish full mesh clearance ends the attempt before preflight. One-plate behavior is unchanged. |
| `hybrid_plate_retries` | int | `0` | >= 0 | Experimental. Retry only the stalled plate’s residents. With balancing enabled, each stalled plate can use this limit. Otherwise, only a single stalled plate qualifies. Each walk adds up to 48 sweeps and one mesh refinement with its own group retries per handoff. The opening timer excludes these retries. There is no total wall-time cap. Zero disables it. |
| `mesh_checkpoints` | bool | `false` | | Experimental. In hybrid and `--mesh-iterative` refinement, retain the layouts with the fewest short gaps and the smallest total shortfall. Both minimize contacts first. Allow up to 12 extra steps from the first layout and 10 from a distinct second layout per solve, including each group retry. These steps are outside the coarse budget. Spacing and export checks stay unchanged. |
| `hybrid_group_retries` | int | `2` | >= 0 | Maximum group reseatings per stalled plate per handoff. Zero keeps only the initial joint pose refinement. |
| `min_improvement` | float | `0.005` | >= 0 | Cumulative coarse-fitness gain that resets the stall marker; smaller values make the search more patient with slow progress. |
| `patience` | int | `30` | >= 1 | Coarse evaluations without `min_improvement` gain before the search stalls. With `restarts > 0` the stall triggers a restart instead of stopping, so patience is per-epoch (ADR-018). |
| `seed` | int | `0` | — | RNG seed for the ordering search. Deterministic per seed when the stall stop fires before the budget (see key_facts.md). |
| `placement` | str | `"contact"` | `"contact"` or `"bottom_left"` | Placement heuristic: highest-contact anchor, or lowest-then-leftmost. |
| `coarse_res_mm` | float | `0.4` | integer multiple of `working_res_mm`, >= it | Resolution of the coarse search raster. Coarse masks are conservative supersets, so coarse-legal implies fine-legal (ADR-012). |
| `beam` | int | `5` | >= 1 | Number of best distinct orderings re-packed at fine resolution after the coarse search. |
| `angle_cap` | int | `12` | >= 1 | Maximum shape-aware rotation candidates per piece (ADR-012). |
| `min_edge_frac` | float | `0.1` | in (0, 1] | Minimum fraction of a piece's outline an edge must span to nominate its angle (ADR-012). |
| `safety_grid` | int | `16` | >= 0 | Uniform-rotation backstop unioned with the shape-aware angles; `0` disables (ADR-012). |
| `edge_contact_weight` | float | `1.0` | >= 0 | Weight of plate-border pixels in the contact score; > 1 favors hugging the plate edge. |
| `nest_alpha` | float | `0.5` | in [0, 1] | Anchor-score blend on the raft-fusion path: `(1-a)*contact + a*nesting`. `0` = pure contact scoring (ADR-016). |
| `consolidate` | bool | `true` | — | Beam-aware last-plate consolidation post-pass: every fine candidate is consolidated and the winner is chosen plate-count-first (ADR-017). |
| `ejection_trials` | int | `0` | >= 0 | With consolidation and a positive CLI search budget, retry a failed round by moving one resident at a time, smallest first. Limits alternatives per round per fine candidate. Extra fine packing time falls outside the coarse budget. Zero disables retries. |
| `restarts` | int | `0` | >= 0 | Extra searches after a stall. Positive values rotate through straggler-first, random and jittered difficulty orderings (ADR-018). |
| `straggler_moves` | bool | `true` | — | Adds the straggler-promote perturbation (all min-fill-plate pieces to the ordering front) to the search's move table (ADR-018). |
| `ordering` | str | `"difficulty"` | `"difficulty"` or `"area"` | Greedy seed order: area x elongation descending, or legacy largest-area-first. |
| `z_bands` | int | `4` | 1–16 | Shared height bands for collision checks. One preserves the original XY search. Four is the default. Use --no-hybrid to keep bands without FCL refinement. See [height-aware nesting](#height-aware-nesting). |
| `support_aware` | bool | `false` | — | Opt-in: pack on the base-excluded `model_body` footprint, recovering interior concavity; enables raft-fusion nesting (ADR-013, ADR-015). |
| `support_cut_cap_mm` | float | `3.0` | > 0 | Base-cut detector search window AND the hard ceiling of the raft-fusion zone — geometry above it never overlaps (ADR-014, ADR-015). |

## Height-aware nesting

With the new four-band default, unseated meshes fail the Z=0 check. Set `z_bands = 1` to restore the legacy XY path.

Set `z_bands = 8` under `[packing]` for eight equal intervals across the
combined Z extent of this job. A job spanning 0–80 mm gets 10 mm bands.
All models share those heights and retain their input Z coordinates. Seat
the bottoms within 0.05 mm of Z=0 and each other before banded packing. A short
piece can fit beneath an overhang when their occupied bands are disjoint.
Models are never lifted or stacked.

Every triangle contributes its entire projection to every band it touches.
Each piece gets half of `spacing_mm` in Z and the usual XY padding. The
packer treats gaps between surface hits in a vertical column as solid, so
some physically valid layouts may be rejected. The full outline must fit
inside the plate. Enabling `support_aware` retains the existing raft fusion
exception for pairs with accepted raft cuts.

More bands increase processing time. The report lists interior cuts in
millimeters. Projected areas are summed and may exceed 100% with overhangs.
The export check tests the merged XY shadow and independently rebuilds
each piece's occupied bands from the written STL in plate coordinates.
It checks spacing and honors the raft exception. Raster rounding near
the clearance limit can affect the result. Inspect the sliced result before
printing. `--no-verify` skips both checks.

A mismatch between any rotated band's union and the full shadow stops
the job before search. This is intentional. Dropping individual rotations
would change the set of legal placements. Rebuild stale footprints with
`--force`. If the named rotation still fails, use one band and report
the mesh, angle and working resolution.

## `[paths]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `footprints_dir` | path | `footprints` | — | Content-addressed footprint cache (shared with stl_curator, ADR-009). |
| `output_dir` | path | `plates` | — | Where `plate_NN.stl` and `report.txt` land. |
