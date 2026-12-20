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
