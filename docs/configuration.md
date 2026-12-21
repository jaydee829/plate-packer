# Configuration Reference

All knobs live in `config.toml` (or a file passed via `plate-packer pack
--config`). **Every key is optional**: a missing file or missing key falls
back to the default below; unknown keys are ignored. Values are validated on
load — a bad value fails fast with the messages noted per knob.

**Single-source rule:** this file documents every `PackConfig` field.
`tests/test_docs.py` fails CI if a knob is added without documenting it here.

The CLI enables `nest_alpha`, `consolidate` and `straggler_moves` by default.
Library callers opt in explicitly. Both the CLI and the library default
`restarts`, `ejection_trials` and `group_trials` to zero.

Restarts and ejections are opt-in. All counts require nonnegative TOML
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
| `improve_budget_s` | float | `2700.0` | >= 0 | Wall-clock budget for the coarse ordering search. `0` = plain greedy (no search). Fine refinement afterwards is NOT budgeted: total runtime is roughly budget + (beam+1) fine packs. |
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
| `group_trials` | int | `0` | >= 0 | Maximum distinct blocker sets per failed consolidation round per fine candidate. Requires consolidation and a positive CLI budget. See group ejection below. |
| `ejection_trials` | int | `0` | >= 0 | With consolidation and a positive CLI search budget, retry a failed round by moving one resident at a time, smallest first. Limits alternatives per round per fine candidate. Extra fine packing time falls outside the coarse budget. Zero disables retries. |
| `restarts` | int | `0` | >= 0 | Extra searches after a stall. Positive values rotate through straggler-first, random and jittered difficulty orderings (ADR-018). |
| `straggler_moves` | bool | `true` | — | Adds the straggler-promote perturbation (all min-fill-plate pieces to the ordering front) to the search's move table (ADR-018). |
| `ordering` | str | `"difficulty"` | `"difficulty"` or `"area"` | Greedy seed order: area x elongation descending, or legacy largest-area-first. |
| `z_bands` | int | `1` | 1–16 | Shared height bands for collision checks. One preserves the original XY search. Start with 4 or 8 to allow overhangs. See [height-aware nesting](#height-aware-nesting). |
| `support_aware` | bool | `false` | — | Opt-in: pack on the base-excluded `model_body` footprint, recovering interior concavity; enables raft-fusion nesting (ADR-013, ADR-015). |
| `support_cut_cap_mm` | float | `3.0` | > 0 | Base-cut detector search window AND the hard ceiling of the raft-fusion zone — geometry above it never overlaps (ADR-014, ADR-015). |

## Height-aware nesting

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

## Group ejection

Group ejection is experimental. Set `group_trials = 3` under `[packing]`
to try up to three distinct groups
per failed round on each fine candidate. Leave `ejection_trials = 0` to skip
the separate single-resident search. When both are enabled, that search runs
first. Both add work outside the coarse search budget.

After a direct move fails, the packer samples positions and angles for all
pieces on the last plate. It combines compatible positions that require
moving at most two earlier residents, possibly on different plates. The
search prefers fewer residents, smaller total projected area and then a
smaller largest resident. It checks the proposed positions at full working
resolution and tries up to four distinct arrangements per group. The first
uses the original candidate order. Later choices favor changing more incoming
pieces and then moving their anchors farther apart. Each arrangement tries
both reinsertion orders for a pair unless the first removes the plate.
If just one of the two residents fits back, the other can take its original
position on the emptied last plate. The packer prefers a plate removal over
any partial improvement. Otherwise it keeps the best strict improvement and
retries consolidation, with a fresh group limit for each round.

With group trials enabled, the packer ranks complete layouts by fewer plates,
then fewer pieces on the last plate, then smaller summed projected packing
area on that plate, then higher fitness. As with fitness, the area sum can
include overlapping projections. A smaller remainder can win with lower
fitness. The drops count only includes plates that actually disappeared.

This is a bounded heuristic. Coarse pooling and sampling can miss legal
positions. Reinsertion is greedy. The limit counts distinct groups sent to
reinsertion, including failed attempts. With three groups of two residents,
one round can run up to 24 reinsertion attempts outside the search budget.
The limit resets after each improvement. There is no wall-clock cap on
consolidation. In the four-band Tome replay, testing five more arrangements
added about six minutes of reinsertion work without changing the layout.
Failure does not rule out a smaller packing.

The 30-piece Tome replay found two groups that made room for the final
pieces. Neither allowed the displaced residents to return. The feature has
only reduced plate count on synthetic cases so far.
