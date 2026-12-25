# Plate Packer

Packs pre-supported resin (MSLA) models onto build plates using **true irregular footprints** with free rotation, minimizing plate count. Existing slicer auto-layout tools use bounding boxes and waste plate area; resin print time depends only on Z-height, so every extra model packed onto a plate is free throughput.

**Status: early prototype.** The design is documented in [PLATEPACKER_SEED.md](PLATEPACKER_SEED.md).

## Approach

- **Footprint = vertical shadow**: every triangle of the supported mesh (model + supports + raft) projected onto XY — provably collision-safe.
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

To try height-aware nesting, add `z_bands = 8` to the `[packing]` section of
`config.toml`. This lets short parts fit beneath overhangs without moving
parts vertically. The default of one band preserves the original behavior.
See [height-aware nesting](docs/configuration.md#height-aware-nesting) for
clearance assumptions and [the configuration reference](docs/configuration.md)
for all settings.
Project knowledge (ADRs, bug log, key facts) lives in [docs/project_notes/](docs/project_notes/).

## Experimental mesh refinement

With positive spacing and at least two Z bands, try removing the final
plate after normal packing. Use a fresh output directory.

```sh
uv run --with python-fcl==0.7.0.11 plate-packer pack example_stls --config config.toml --mesh-refine --out refined
```

The solver seeds moves by band overlap and jointly adjusts XY and rotation
on receiving plates. This optional pass runs outside the packing time budget.
Large meshes can require several minutes, substantial RAM and temporary space
for a second set of STLs. The default packer is unchanged.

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
same preflight. Normal packing has no fixed raster handoff threshold.

To experiment with an earlier handoff, pass `--group-handoff 1500` to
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
