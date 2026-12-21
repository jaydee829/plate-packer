"""Alternating first-fit repacks inspired by Abeysooriya et al. (2018)."""

from collections.abc import Callable, Iterator
from dataclasses import replace

import numpy as np

from plate_packer.bands import Variants
from plate_packer.packer import Placement, pack


def _mirror(variants: Variants) -> Variants:
    return [{a: m[:, ::-1] for a, m in piece.items()} for piece in variants]


def jostle_pass(
    order: list[int],
    plate_mask: np.ndarray,
    prerotated: Variants,
    *,
    reverse: bool,
    choose: Callable,
    boundary: Variants | None = None,
    bands: Variants | None = None,
    edge_weight: float = 1.0,
    nest_alpha: float = 0.0,
) -> list[Placement]:
    """Replay one order from either end, returning original coordinates by piece.

    Args:
        order: Permutation of piece indices.
        plate_mask: Occupied pixels on an empty plate.
        prerotated: Body masks keyed by angle for each piece.
        reverse: Pack from the right using mirrored views of every raster.
        choose: Placement rule for pack.
        boundary: Optional full masks sharing the body canvases.
        bands: Optional Z fields on the same canvases.
        edge_weight: Plate edge contact weight.
        nest_alpha: Nesting reward weight.
    """
    if sorted(order) != list(range(len(prerotated))):
        raise ValueError("order must be a permutation of all piece indices")
    if reverse:
        plate_mask = plate_mask[:, ::-1]
        prerotated = _mirror(prerotated)
        if boundary is not None:
            boundary = _mirror(boundary)
        if bands is not None:
            bands = _mirror(bands)

    # Explicit order and variants bypass pack's seed ordering and rotation.
    placements = pack(
        [next(iter(v.values())) for v in prerotated],
        plate_mask.shape,
        plate_mask=plate_mask,
        prerotated=prerotated,
        boundary=boundary,
        bands=bands,
        order=order,
        choose=choose,
        edge_weight=edge_weight,
        nest_alpha=nest_alpha,
        validate=False,
    )
    if not reverse:
        return placements
    return [
        replace(p, col=plate_mask.shape[1] - p.col - prerotated[p.piece][p.angle].shape[1])
        for p in placements
    ]


def jostle(
    seed: list[Placement],
    plate_mask: np.ndarray,
    prerotated: Variants,
    *,
    passes: int,
    choose: Callable,
    boundary: Variants | None = None,
    bands: Variants | None = None,
    edge_weight: float = 1.0,
    nest_alpha: float = 0.0,
) -> Iterator[tuple[list[int], list[Placement], bool]]:
    """Reorder a layout by its exposed edges and repack from alternating ends.

    Args:
        seed: Initial placements in the original plate coordinates.
        plate_mask: Occupied pixels on an empty plate.
        prerotated: Body masks keyed by angle for each piece.
        passes: Maximum number of individual repacks, starting from the right.
        choose: Deterministic placement rule for pack.
        boundary: Optional full masks sharing the body canvases.
        bands: Optional Z fields on the same canvases.
        edge_weight: Plate edge contact weight.
        nest_alpha: Nesting reward weight.

    Yields:
        Insertion order, placements sorted by piece, and reverse flag for replay.
        Stops before repeating an order in the same direction.
    """
    layout = seed
    seen: set[tuple[bool, tuple[int, ...]]] = set()
    for step in range(passes):
        reverse = step % 2 == 0

        def priority(p: Placement, reverse: bool = reverse) -> tuple[int, int, int, int]:
            # First fit numbers plates in traversal order, so either change of
            # direction starts with the plate opened last.
            edge = -(p.col + prerotated[p.piece][p.angle].shape[1]) if reverse else p.col
            return -p.plate, edge, p.row, p.piece

        order = [p.piece for p in sorted(layout, key=priority)]
        key = reverse, tuple(order)
        if key in seen:
            break
        seen.add(key)
        layout = jostle_pass(
            order,
            plate_mask,
            prerotated,
            reverse=reverse,
            choose=choose,
            boundary=boundary,
            bands=bands,
            edge_weight=edge_weight,
            nest_alpha=nest_alpha,
        )
        yield order, layout, reverse
