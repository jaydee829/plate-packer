"""Screen potential containment by exterior connectivity on the exported geometry."""

from itertools import product
from math import prod

import numpy as np
from scipy import ndimage

Grid = tuple[np.ndarray, np.ndarray, float]


def exterior(tris: np.ndarray, h: float) -> Grid:
    """Mark all cells touched by triangle boxes and label trapped empty cells."""
    low = np.floor(tris.min((0, 1)).astype(float) / h).astype(int) - 2
    shape = np.floor(tris.max((0, 1)).astype(float) / h).astype(int) - low + 3
    if prod(map(int, shape)) > 500_000_000:
        raise ValueError("Containment grid too large for automatic screening")
    cells = np.zeros(shape, np.uint8)
    for start in range(0, len(tris), 50000):
        stack = [tris[start : start + 50000].astype(float) / h - low]
        while stack:
            t = stack.pop()
            a = np.floor(t.min(1)).astype(np.int32)
            b = np.floor(t.max(1)).astype(np.int32)
            done = (b - a <= 1).all(1)
            if done.any():
                bounds = (a[done], b[done])
                for x, y, z in product(range(2), repeat=3):
                    cells[bounds[x][:, 0], bounds[y][:, 1], bounds[z][:, 2]] = 1
            if done.all():
                continue
            # Bisect the longest edge so thin triangles do not inflate into solid blocks.
            t = t[~done]
            k = np.argmax(((t - np.roll(t, -1, axis=1)) ** 2).sum(2), axis=1)
            r = np.arange(len(t))
            u, v, w = t[r, k], t[r, (k + 1) % 3], t[r, (k + 2) % 3]
            mid = (u + v) * 0.5
            stack.extend((np.stack([u, mid, w], 1), np.stack([mid, v, w], 1)))
            if len(stack) > 12:
                stack = [np.concatenate(stack)]
    labels, _ = ndimage.label(cells == 0)
    cells[(labels != 0) & (labels != labels[0, 0, 0])] = 2
    return cells, low, h


def probe(grid: Grid, points: np.ndarray) -> np.ndarray:
    """Return 0 exterior, 1 possible surface, 2 trapped."""
    cells, low, h = grid
    ix = np.floor(points.astype(float) / h).astype(int) - low
    valid = ((ix >= 0) & (ix < cells.shape)).all(1)
    status = np.zeros(len(ix), np.uint8)
    status[valid] = cells[tuple(ix[valid].T)]
    return status


def screen_pairs(
    parts: dict[int, np.ndarray], cuts: dict[int, float], pairs: list[tuple[int, int]]
) -> list[list[int]]:
    """Check both directions once spacing has cleared, sharing grids across neighbors.

    The target's raft may touch the other body under mutual fusion. Keep
    all faces in the grid so removing a raft cannot open a sealed shell.
    """
    failed = set()
    for i in sorted({k for pair in pairs for k in pair}):
        grid = exterior(parts[i], 0.2)
        for pair in pairs:
            if i not in pair or pair in failed:
                continue
            j = sum(pair) - i
            cutoff = -np.inf
            if cuts[i] and cuts[j]:
                cutoff = max(parts[k][:, :, 2].min() + cuts[k] for k in pair)
            xyz = parts[j].reshape(-1, 3)
            for start in range(0, len(xyz), 250000):
                points = xyz[start : start + 250000]
                if probe(grid, points[points[:, 2] > cutoff]).any():
                    failed.add(pair)
                    break
        del grid
    return [list(pair) for pair in sorted(failed)]
