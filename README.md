# Plate Packer

Packs pre-supported resin (MSLA) models onto build plates using **true irregular footprints** with free rotation, minimizing plate count. Existing slicer auto-layout tools use bounding boxes and waste plate area; resin print time depends only on Z-height, so every extra model packed onto a plate is free throughput.

**Status: early prototype.** The design is documented in [PLATEPACKER_SEED.md](PLATEPACKER_SEED.md).

## Approach

- **Footprints** project the supported mesh onto XY for search. Hybrid verification checks the final triangle geometry.
- **Raster, not vector**: footprints are binary masks; no polygon clipping, so non-manifold meshes are fine.
- **Collision via FFT cross-correlation**: one convolution per rotation evaluates every translation at once; "doesn't fit" is provable, not a timeout.
- **Open formats only**: input is supported STL/OBJ (e.g. Lychee "Export 3D Asset"); output is one merged STL per plate.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync              # create env and install deps
uv run pytest        # run tests
uv run ruff check .  # lint
uv run ruff format . # format

# generate footprint cache docs (shared with stl_curator)
uv run plate-packer footprints example_stls --footprints-dir footprints
```

## Default hybrid packing

Run `uv run plate-packer pack example_stls --out fresh-plates` in a fresh output
directory. Packing uses four shared height bands so shorter parts can fit
under overhangs. All parts stay at their original height.

**Compatibility change.** Each input must now sit at Z=0 within 0.05 mm of the bed and the other inputs. Offset meshes fail before
packing. Seat them or set `z_bands = 1` under `[packing]` for legacy jobs.
See [clearance assumptions](docs/configuration.md#height-aware-nesting).
Installation requires a platform with a python-fcl 0.7.0.11 wheel, even
when running with `--no-hybrid`.

For verified multi-plate jobs with positive spacing, consolidation and a
positive budget, the packer estimates a stopping target from the lowest
height band. It reserves enclosed gaps too small for another connected
body and measures how much must fit inside windows inset by 0, 1.5, 3 and
3.5 mm. We chose these widths empirically from Tome and synthetic discs.
They do not change the printer margin. We divide each demand by its
window area and round the largest ratio up. This practical target can
stop search above the true minimum for continuous mesh placements.

Above the target, the packer tries one fewer plate at a time. It varies the first two
pieces and uses successive halving, starting with six sweeps. The first
layout with at most 1,500 overlapping cells at 0.4 mm goes to coarse-to-fine
FCL translation and rotation. The threshold scales with cell area. If refinement stalls,
the solver tries to move the group blocking the easiest escape. If that
fails, it probes the first blocker and its neighbor for a different group.
Each retry starts from the same stalled poses and keeps the best mesh score.

If an opening fails, the solver resumes promising alternatives that
successive halving had set aside. It first revisits the lowest initial
overlap among orders dropped at the first cut, then ranks the remaining
orders by best overlap. It can resume up to six orders for 96 more sweeps
each and try a fresh random walk from the original opening. A retry
can look up to 12 sweeps beyond its first
threshold crossing to keep the lowest overlap. Duplicate poses are skipped.
The defaults allow two group retries per plate and two additional handoffs
per target. Set `hybrid_group_retries = 1` and `hybrid_opening_retries = 0`
under `[packing]` to limit the search to a single handoff and one group retry.

To try repairing one remaining plate before changing openings, set
`hybrid_plate_retries = 3` under `[packing]` (default 0). Each retry
starts from the original coarse poses of that plate, resets penalties and
changes the random moves. It sends the best distinct pose from up to 48
sweeps to mesh refinement. The other plates stay fixed. All plates must
still pass the combined export checks. This option can add significant
time outside the coarse budget, including refining later plates to find
out whether only one stalled.

Set `hybrid_balance = true` to experiment with balance-aware search.
Rank each opening by its best sum of total overlap and the highest
individual plate overlap at the same sweep. The handoff limit still
uses total overlap. When at least three plates are occupied and one
accounts for more than half the overlap, save the best such candidate
per opening for any slots left after the preferred search. A timeout
can still trigger refinement of these saved layouts.

In this mode the most crowded plate goes first. Resolve each stalled
plate immediately using its configured local retries before proceeding.
Abandon the opening if any plate remains unresolved. Two plates use
peak scoring without deferral. A single plate follows the ordinary search.

Assignment preservation is experimental and disabled by default.
Set `hybrid_preserve_assignments = true` under `[packing]` to keep a competing
grouping during multi-plate halving. At cuts with at least two survivors,
the search can use the last promotion slot for the state just before a
leading opening's first transfer that round. The original path continues.
The alternative can translate and rotate each piece on its assigned plate.
It competes normally at the next cut. With opening retries enabled, a failed
parent tries its preserved alternative first. The handoff report identifies
the saved sweep. Catching up from that sweep takes time from the same coarse
budget. Single-plate search stays unchanged.

The initial ordering search and hybrid halving each get 2,700 seconds by
default. The hybrid clock starts after fine raster packing, includes rotation
preparation and is checked between sweeps. For example, `--budget 900 --hybrid-budget 1800`
allows 15 minutes for ordering and 30 minutes for halving. Use
`--hybrid-budget 0` to keep only the raster search. Fine packing, mesh
refinement and preflight can add minutes, require several GB of RAM and
temporarily write a second set of STLs. The report records the handoff and
any remaining contacts or preflight failures. Accepted reductions share the same
deadline. Search stops at the target, on exhaustion of alternatives, or
on timeout. Mesh retries and preflight can add substantial wall time.
The last accepted layout (or the original raster layout) proceeds to
export verification.

For hybrid reductions, the packer checks a temporary STL export against the
bed limits, shadow prediction and requested FCL clearance. It omits nonfinite
source faces, then compares the remaining input surface to the output.
An opening caused by omitting invalid faces counts as a source warning.
Inspect warnings in your slicer. If the remaining finite source was closed
but the transformed surface opens, acceptance fails. Empty geometry and
invalid transforms also block acceptance. Using `--no-verify` skips hybrid search.

After refinement, component bounds identify possible containment. A 0.2 mm
voxel screen checks those pairs in both directions for vertices in possible surface
cells or enclosed space. Near misses can trigger review at small clearances. When both rafts can fuse, contact at or below the higher
raft cut is allowed. Unresolved hits block acceptance. Open meshes may leak
during this screen and slicer repairs can change geometry. Passing the screen
does not certify printability.

A four-band projection can overlap even when the actual bodies are clear.
Band collisions are diagnostic only for a hybrid reduction passing these
checks. The final STL hashes must match the temporary exports exactly.
Raster fallback and explicit local mesh modes retain their strict checks.

Use `--no-hybrid` for raster packing alone, `--budget 0` for greedy packing,
or `z_bands = 1` in [packing] for the original XY search. See the
[configuration reference](docs/configuration.md#height-aware-nesting).

## Explicit last-plate refinement

`--mesh-refine` or `--mesh-iterative` replaces the default hybrid attempt
with a local last-plate move. Both require verification, positive spacing
and at least two bands. If both are specified, iterative mode takes precedence.

Before publishing, the command reads back temporary STLs and checks finite
triangles, closed and consistently wound edges, build limits, pair spacing,
possible containment, shadows and Z bands. Only pairs with two fusible rafts
use body-only spacing. Component bounding boxes can flag false positives.
If the candidate fails, the original packing must pass the same checks.
If both fail, the command stops before writing plates to the output directory.
These checks do not test self-intersection or replace slicer inspection.

Use `--mesh-iterative` in place of `--mesh-refine` for a wider search.
It allows up to 20° of rotation and uses progressively smaller steps,
scoring positions after grid rounding. It keeps whole mesh trees in memory
and may need several gigabytes per plate. When a receiving plate still
has a measured spacing failure, it automatically chooses up to four
pieces for one reinsertion attempt, then repeats refinement if their
placements changed. This can add several minutes. Both options use the
same preflight.

To replay a saved handoff, pass `--group-handoff 1500` to
`tools/audit_overlap.py` alongside the original layout, config, halving
trace, footprint directory and output path. This selects the first score
at or below 1,500 on the best recorded trajectory. The JSON report includes
the first poses, triggering pair, selected group, retry starting poses,
final poses and clearance violations. Plate numbers in the report start
at one, while placement records and piece IDs start at zero. A clean
surface audit alone does not certify a print. No plates are exported.

For saved experiments, add `--print-check` to a `tools/audit_overlap.py`
run with `--verify-chain`. It records the checks in the output JSON and
exits unsuccessfully on a failed preflight.
