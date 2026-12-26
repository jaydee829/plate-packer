"""Estimate a hybrid stopping target from mandatory lowest-band raster area."""

from time import monotonic

import cv2
import numpy as np

from plate_packer.bands import Variants


def _core(mask: np.ndarray) -> np.ndarray:
    count, labels = cv2.connectedComponents(mask, connectivity=4)
    if count <= 2:
        return mask
    labels = np.asarray(labels, dtype=np.int32)
    largest = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
    return (labels == largest).astype(np.uint8)


def _reserve(core: np.ndarray, minimum: int) -> np.ndarray:
    # A different connected core cannot cross the wall or fit inside a
    # strictly smaller hole. A diagonal gap cannot connect two pixels of
    # a four-connected core. Ignore detached islands to avoid double counting.
    if not minimum:
        return core
    _, labels = cv2.connectedComponents(1 - core, connectivity=4)
    labels = np.asarray(labels, dtype=np.int32)
    fill = np.bincount(labels.ravel()) < minimum

    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        fill[edge] = False
    fill[0] = True
    return fill[labels].astype(np.uint8)


def _least(s: np.ndarray, height: int, width: int, r: int) -> int:
    # A mask that cannot span opposite strips can slide to one edge
    # without increasing its interior load. Otherwise try every offset.
    h, w = s.shape[0] - 1, s.shape[1] - 1
    # Enumerating requires L-n < 2*r, bounding each axis by twice the rim.
    y, x = [
        np.array([0, L - n]) if n <= L - 2 * r else np.arange(L - n + 1)
        for L, n in ((height, h), (width, w))
    ]
    lo = (r - y).clip(0, h)[:, None]
    hi = (height - r - y).clip(0, h)[:, None]
    left = (r - x).clip(0, w)
    right = (width - r - x).clip(0, w)
    return int((s[hi, right] - s[lo, right] - s[hi, left] + s[lo, left]).min())


def plate_target(
    bodies: Variants,
    fields: Variants,
    border: np.ndarray,
    res_mm: float,
    *,
    deadline: float = float("inf"),
) -> int:
    """Round up the strongest interior demand across measuring windows.

    The outer strips remain usable. Every part independently chooses its
    best legal translation and angle for each window. Mesh refinement
    can escape this raster model, so this is only a practical goal.
    """
    # Any interior keep-outs are treated as usable, weakening the estimate.
    _, _, w, h = cv2.boundingRect((border == 0).astype(np.uint8))
    if not w or not h:
        return 1
    rims = sorted(
        {round(mm / res_mm) for mm in (0, 1.5, 3, 3.5) if 2 * round(mm / res_mm) < min(h, w)}
    )
    caps = [(h - 2 * r) * (w - 2 * r) for r in rims]
    totals = [0] * len(rims)
    minimum = h * w
    pieces = []
    plain = 0
    for variants, z in zip(bodies, fields, strict=True):
        cores = []
        smallest = h * w
        for angle, b in variants.items():
            if monotonic() >= deadline:
                raise TimeoutError("hybrid budget expired during target calculation")
            if b.shape[0] > h or b.shape[1] > w:
                continue
            a = ((z[angle] & 1) & (b != 0)).astype(np.uint8)
            smallest = min(smallest, cv2.countNonZero(a))
            core = _core(a)
            minimum = min(minimum, cv2.countNonZero(core))
            # Fine rotations are already resident during hybrid preparation.
            cores.append((a.shape, np.packbits(core)))
        if not cores:
            return 1
        pieces.append(cores)
        plain += smallest
    for cores in pieces:
        best = caps.copy()
        for (rows, cols), bits in cores:
            if monotonic() >= deadline:
                raise TimeoutError("hybrid budget expired during target calculation")
            core = np.unpackbits(bits, count=rows * cols).reshape(rows, cols)
            s = cv2.integral(_reserve(core, minimum), sdepth=cv2.CV_64F)
            for i, r in enumerate(rims):
                best[i] = min(best[i], _least(s, h, w, r))
        totals = [a + b for a, b in zip(totals, best, strict=True)]
    totals[0] = max(plain, totals[0])
    return max(1, max((t + c - 1) // c for t, c in zip(totals, caps, strict=True)))
