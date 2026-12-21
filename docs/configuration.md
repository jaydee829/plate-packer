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
| `improve_budget_s` | float | `2700.0` | >= 0 | Wall-clock budget for the coarse ordering search. `0` = plain greedy (no search). Fine refinement afterwards is NOT budgeted: total runtime is roughly budget + (beam+1) fine packs. |
| `min_improvement` | float | `0.005` | >= 0 | Cumulative coarse-fitness gain that resets the stall marker; smaller values make the search more patient with slow progress. |
| `patience` | int | `30` | >= 1 | Coarse evaluations without `min_improvement` gain before the search stalls. With `restarts > 0` the stall triggers a restart instead of stopping, so patience is per-epoch (ADR-018). |
| `seed` | int | `0` | — | RNG seed for the ordering search. Deterministic per seed when the stall stop fires before the budget (see key_facts.md). |
| `placement` | str | `"contact"` | `"contact"`, `"bottom_left"`, `"minimum_length"`, `"minimum_length_contact"` | Choose maximum contact, bottom-left, or the smallest right edge across legal anchors and rotations on the first feasible plate. The last mode breaks length ties by contact (including the nesting blend when enabled). Remaining ties favor the lowest row, then the leftmost column. |
| `coarse_res_mm` | float | `0.4` | integer multiple of `working_res_mm`, >= it | Resolution of the coarse search raster. Coarse masks are conservative supersets, so coarse-legal implies fine-legal (ADR-012). |
| `beam` | int | `5` | >= 1 | Number of best distinct orderings re-packed at fine resolution after the coarse search. |
| `jostle_passes` | int | `0` | >= 0 | Maximum alternating repacks, starting from the right. Stops on a repeated order and direction. |
| `partial_beam_width` | int | `0` | >= 0 | Maximum partial layouts kept at each insertion depth. Each branches on the next two unplaced pieces. |
| `overlap_trials` | int | `0` | >= 0 | Maximum conflict repair moves on the final layout after inserting the entire last plate into earlier plates. Zero disables this pass. |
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

## Trying the search stages

Start from an existing configuration and change one setting at a time.
These options belong under `[packing]`.

```toml
placement = "minimum_length_contact"
jostle_passes = 6
partial_beam_width = 2
overlap_trials = 8
```

1. **Placement.** Set only `placement` to compare a new rule under the
   existing iterated local search (ILS). Both length rules optimize the
   incoming piece's right edge on the first plate where it fits.
2. **Jostle.** A positive pass limit replaces ILS with alternating repacks.
   Each pass reads the previous layout from the opposite edge, starting with
   the last plate. It tries to use the entire arrangement to choose the next
   insertion order.
3. **Partial beam.** Start with the best coarse order so far. Try either of
   the next two unplaced pieces at each step. Retain partial layouts with
   fewer plates, then less estimated waste to the left of the occupied
   right edges. The estimate subtracts summed packing area and may be
   negative with overlapping projections. An interrupted beam is discarded.
4. **Overlap repair.** On the fine winner, try to close the last plate.
   Place all its pieces at low-conflict positions on earlier plates, then
   move conflicting pieces up to the trial limit. Border violations are
   forbidden. If any collision remains, keep the original winner.

A positive CLI budget is required for stages 2–4. Jostle and partial beam
share that budget. When either is enabled the ILS settings `patience`,
`min_improvement`, `restarts` and `straggler_moves` do not apply. Single
ejections remain available during consolidation. Both stages can be used alone.
The seed always receives fine refinement. Complete constructive candidates
compete by plate count, then fitness. The existing `beam` limits fine
refinement independently of the partial beam width.

The time limit is checked between Jostle passes and between partial
insertions. Fine refinement, consolidation and overlap repair can extend
elapsed time beyond it. Overlap repair can also follow ordinary ILS.
The initial insertion of all last-plate pieces does not consume repair moves.
For a layout with P plates and L pieces on the last one, each insertion
or repair move can scan every rotation on all P − 1 target plates. With
T trials that means up to (L + T) × (P − 1) plate searches. Each rotation
can require two correlations per height band for fused pieces, plus a
border check. There is no wall-clock cutoff during this pass.
On the 30-piece four-band Tome set, inserting the spill and attempting
eight repairs took 98–99 seconds total (about 12 seconds per move including
setup). Neither tested layout lost a plate. Runtime varies with the job.
Use a small trial limit first. The report separates consolidation drops
from overlap repair drops.
