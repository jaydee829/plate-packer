"""Try removing one plate by minimizing temporary raster overlap."""

from dataclasses import dataclass
from random import Random

import cv2
import numpy as np

from plate_packer.bands import BandPlate, Variants
from plate_packer.packer import Placement, legal_placement_map


def _cost(occupied: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Count coincident occupied bands at each anchor, with rounded FFT scores."""
    h, w = occupied.shape
    ph, pw = field.shape
    cost = np.zeros((h - ph + 1, w - pw + 1), np.float32)
    for k in range(min(int(occupied.max()), int(field.max())).bit_length()):
        bit = 1 << k
        a = (occupied & bit) != 0
        b = (field & bit) != 0
        if a.any() and b.any():
            cost += np.rint(cv2.matchTemplate(a.astype(np.uint8), b.astype(np.uint8), cv2.TM_CCORR))
    return cost


@dataclass
class _Search:
    bodies: Variants
    fulls: Variants
    bands: Variants | None
    fused: list[bool]
    border: np.ndarray
    count: int
    rng: Random

    def _field(self, i: int, angle: float) -> np.ndarray:
        if self.bands is None:
            return (self.fulls[i][angle] != 0).astype(np.uint8)
        return self.bands[i][angle]

    def _neighbors(
        self, i: int, residents: list[Placement], plate: int
    ) -> tuple[np.ndarray, np.ndarray]:
        # Rebuild unions after every move because both legal and temporary
        # overlaps can leave multiple pieces occupying a single bit.
        dtype = np.uint8 if self.bands is None else next(iter(self.bands[i].values())).dtype
        strict = np.zeros(self.border.shape, dtype)
        solid = np.zeros_like(strict)
        for p in residents:
            if p.plate != plate:
                continue
            field = self._field(p.piece, p.angle)
            h, w = field.shape
            region = np.s_[p.row : p.row + h, p.col : p.col + w]
            if self.fused[i] and self.fused[p.piece]:
                solid[region] |= field * (self.bodies[p.piece][p.angle] != 0)
            else:
                strict[region] |= field
        return strict, solid

    def place(self, i: int, residents: list[Placement]) -> Placement | None:
        """Minimize overlap over all plates and rotations, keeping borders hard."""
        best = None
        minimum = float("inf")
        plates = list(range(self.count))
        self.rng.shuffle(plates)
        angles = list(self.fulls[i])
        self.rng.shuffle(angles)
        for plate in plates:
            strict, solid = self._neighbors(i, residents, plate)
            for angle in angles:
                full = self.fulls[i][angle]
                if full.shape[0] > strict.shape[0] or full.shape[1] > strict.shape[1]:
                    continue
                field = self._field(i, angle)
                cost = _cost(strict, field)
                if self.fused[i]:
                    cost += _cost(solid, field * (self.bodies[i][angle] != 0))
                if self.border.any():
                    cost[~legal_placement_map(self.border, full)] = np.inf
                value = float(cost.min())
                if value < minimum:
                    # Vary equal-cost anchors so repairs can traverse plateaus.
                    ties = np.flatnonzero(cost == value)
                    row, col = divmod(int(self.rng.choice(ties)), cost.shape[1])
                    best = Placement(i, plate, row, col, angle)
                    minimum = value
                    if minimum == 0:
                        return best
        return best

    def conflict(self, layout: list[Placement]) -> Placement | None:
        """Return a colliding piece or certify every placement by direct checks."""
        for plate in range(self.count):
            members = [p for p in layout if p.plate == plate]
            if not members:
                continue
            dtype = self._field(members[0].piece, members[0].angle).dtype
            occupied = BandPlate(self.border.shape, dtype)
            for p in members:
                i, a = p.piece, p.angle
                full = self.fulls[i][a]
                h, w = full.shape
                region = self.border[p.row : p.row + h, p.col : p.col + w]
                if region.shape != full.shape or np.logical_and(region, full).any():
                    return p
                try:
                    occupied.add(self._field(i, a), self.bodies[i][a], self.fused[i], p.row, p.col)
                except ValueError:
                    return p
        return None


def minimize_overlap(
    placements: list[Placement],
    prerotated: Variants,
    boundary: Variants | None,
    border: np.ndarray,
    *,
    trials: int,
    seed: int | None = 0,
    bands: Variants | None = None,
) -> tuple[list[Placement], int]:
    """Attempt to remove the last plate of a legal, contiguous layout.

    Insert its pieces at minimum-overlap anchors, then relocate up to
    the trial limit of conflicting pieces. Only a directly verified layout
    can replace the original.

    Args:
        placements: Legal placements with contiguous plate numbers from zero.
        prerotated: Body masks indexed by piece and angle.
        boundary: Full masks on the same canvases, or None for strict bodies.
        border: Nonzero pixels mark excluded regions of every plate.
        trials: Maximum repair moves after insertion. Zero disables the pass.
        seed: Random seed for search order and equal-cost anchors.
        bands: Optional full Z occupancy bit fields on the same canvases.

    Returns:
        Placements and the number of plates removed, either zero or one.
        A failed attempt preserves the original positions and scores.
    """
    if trials < 0:
        raise ValueError("trials must be >= 0")
    count = max((p.plate for p in placements), default=-1)
    if not trials or count < 1:
        return placements, 0
    fulls = prerotated if boundary is None else boundary
    fused = [
        any(not np.array_equal(body, fulls[i][a]) for a, body in variants.items())
        for i, variants in enumerate(prerotated)
    ]
    search = _Search(prerotated, fulls, bands, fused, border, count, Random(seed))
    layout = [p for p in placements if p.plate < count]
    for p in placements:
        if p.plate == count:
            incoming = search.place(p.piece, layout)
            if incoming is None:
                return placements, 0
            layout.append(incoming)
    for attempt in range(trials + 1):
        # Check newcomers first so the first repair moves a blocking resident.
        layout.reverse()
        conflict = search.conflict(layout)
        if conflict is None:
            return sorted(layout, key=lambda p: p.piece), 1
        if attempt == trials:
            break
        layout.remove(conflict)
        moved = search.place(conflict.piece, layout)
        if moved is None:
            break
        search.rng.shuffle(layout)
        layout.append(moved)
    return placements, 0
