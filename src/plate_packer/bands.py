"""Shared world-Z intervals packed into one unsigned bit field per XY pixel."""

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2

from plate_packer.footprint import _raster
from plate_packer.footprint_io import CANONICAL_RES_MM, RES_RATIO_TOL
from plate_packer.loading import conservative_downsample, dilate, dilation_radius_px

Variants = list[dict[float, np.ndarray]]


def raster_bands(triangles: np.ndarray, cuts: np.ndarray, res: float, spacing: float) -> np.ndarray:
    """Project entire triangles into every touched slab on the full footprint canvas.

    Args:
        triangles: Mesh vertices in the unchanged export frame, in mm.
        cuts: Shared interior Z boundaries in mm, excluding the two outer edges.
        res: Working resolution in mm per pixel.
        spacing: Total requested clearance in mm, split between both pieces.

    Returns:
        One bit per band, including the vertical span between surface hits.
    """
    if len(cuts) > 15 or np.any(np.diff(cuts) < 0):
        raise ValueError("expected up to 15 ordered Z cuts")
    ratio = res / CANONICAL_RES_MM
    if ratio < 1 or abs(ratio - round(ratio)) > RES_RATIO_TOL:
        raise ValueError("working_res_mm must be an integer multiple of the canonical resolution")
    tris = triangles[np.isfinite(triangles).all(axis=(1, 2))].astype(float, copy=False)
    if not len(tris):
        raise ValueError("mesh has no finite triangles")
    xy = tris[:, :, :2]
    origin = xy.min(axis=(0, 1))
    pixels = np.round((xy - origin) / CANONICAL_RES_MM).astype(np.int32)
    w, h = pixels.max(axis=(0, 1)) + 1
    z = tris[:, :, 2]
    first = np.searchsorted(cuts, z.min(axis=1) - spacing / 2, side="left")
    last = np.searchsorted(cuts, z.max(axis=1) + spacing / 2, side="right")
    radius = dilation_radius_px(spacing, res)
    factor = round(ratio)
    dtype = np.uint8 if len(cuts) < 8 else np.uint16
    field = np.zeros(
        ((h + factor - 1) // factor + 2 * radius, (w + factor - 1) // factor + 2 * radius), dtype
    )
    for k in range(len(cuts) + 1):
        selected = (first <= k) & (last >= k)
        if not selected.any():
            continue
        mask = conservative_downsample(_raster(pixels[selected], (int(h), int(w))), factor)
        if radius:
            mask = dilate(mask, radius)
        field[mask != 0] |= 1 << k
    # A triangle soup describes surfaces. The space between upper and lower
    # hits on a vertical ray may be solid even when a slab has no triangles.
    below = np.zeros(field.shape, bool)
    for k in range(len(cuts)):
        below |= (field & (1 << k)) != 0
        field[below & (field > (1 << (k + 1)) - 1)] |= 1 << k
    return field


def band_legal(plate: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Return legal anchors by summing same-band correlations before inversion."""
    h, w = plate.shape
    ph, pw = piece.shape
    shape = (next_fast_len(h), next_fast_len(w, real=True))
    # Only valid anchors are read, so cyclic wrap never enters the result.
    spectrum = None
    for k in range(min(int(plate.max()), int(piece.max())).bit_length()):
        bit = 1 << k
        a = (plate & bit) != 0
        if not a.any():
            continue
        b = (piece & bit) != 0
        if not b.any():
            continue
        product = rfft2(a, shape) * rfft2(b, shape).conj()
        if spectrum is None:
            spectrum = product
        else:
            spectrum += product
    if spectrum is None:
        return np.ones((h - ph + 1, w - pw + 1), bool)
    return irfft2(spectrum, shape)[: h - ph + 1, : w - pw + 1] < 0.5


class BandCollision(ValueError):
    """A placement conflicts with geometry already on the banded plate."""


class BandPlate:
    """Keep full occupancy for strict pairs and body occupancy for raft fusion."""

    def __init__(self, shape: tuple[int, int], dtype: np.dtype) -> None:
        self.all_full = np.zeros(shape, dtype)
        self.strict = np.zeros(shape, dtype)
        self.bodies = np.zeros(shape, dtype)

    def add(self, field: np.ndarray, body: np.ndarray, fused: bool, row: int, col: int) -> None:
        """Commit a placement with an independent bitwise collision check."""
        region = np.s_[row : row + field.shape[0], col : col + field.shape[1]]
        if fused:
            # Treat OpenCV's 255 and NumPy's 1 alike without shifting band bits.
            solid = field * (body != 0)
            if (self.strict[region] & field).any() or (self.bodies[region] & solid).any():
                raise BandCollision("Z band collision with a fused piece")
            self.bodies[region] |= solid
        else:
            if (self.all_full[region] & field).any():
                raise BandCollision("Z band collision with a strict piece")
            self.strict[region] |= field
        self.all_full[region] |= field

    def legal(self, field: np.ndarray, body: np.ndarray, fused: bool) -> np.ndarray:
        """Test full against strict pieces and body against other fused bodies."""
        if fused:
            return band_legal(self.strict, field) & band_legal(self.bodies, field * (body != 0))
        return band_legal(self.all_full, field)
