"""Fixed-plate feasibility search with movable pieces and soft overlap costs."""

from collections import Counter
from dataclasses import replace
from random import Random

import numpy as np

from plate_packer.diagnostics import Geometry, validate_layout
from plate_packer.feedback import Key, _move, _penalize, _translations, conflicts
from plate_packer.packer import Placement, legal_placement_map


def first_orders(order: list[int]) -> list[list[int]]:
    """Promote each piece once, preserving the relative order of all others."""
    return [[i, *[j for j in order if j != i]] for i in order]


def _sweep(
    g: Geometry, ps: list[Placement], count: int, penalties: Counter[Key]
) -> list[Placement]:
    """Propose translations for every piece against the same snapshot."""
    radius = 12
    dy, dx = np.indices((2 * radius + 1, 2 * radius + 1)) - radius
    proposed = []
    for p in ps:
        full = g.full[p.piece][p.angle]
        h, w = full.shape
        y, x = p.row + dy, p.col + dx
        valid = (y >= 0) & (x >= 0) & (y + h <= len(g.border)) & (x + w <= g.border.shape[1])
        if g.border.any():
            valid[valid] = legal_placement_map(g.border, full)[y[valid], x[valid]]
        scores = _translations(
            g, p, [q for q in ps if q.piece != p.piece], count, penalties, radius
        )
        scores[~valid] = np.inf
        best = scores.min()
        if scores[radius, radius] <= best:
            proposed.append(p)
            continue
        # Prefer small changes and alternate symmetric ties to avoid moving
        # coincident neighbors in lockstep.
        ties = np.flatnonzero(scores == best)
        dist = (dx * dx + dy * dy).ravel()[ties]
        options = ties[dist == dist.min()]
        i = int(options[-1 if p.piece % 2 else 0])
        proposed.append(replace(p, row=int(y.flat[i]), col=int(x.flat[i]), contact=0.0))
    return proposed


def search(
    g: Geometry, order: list[int], plates: int, count: int, sweeps: int, seed: int
) -> tuple[list[Placement] | None, list[int]]:
    """Attempt a fixed count with a simultaneous sweep and global move per round.

    Returns a verified layout or None, plus direct pair-band overlap counts
    starting immediately after initialization. No temporary layout is exportable.
    """
    if plates < 1 or sweeps < 0 or sorted(order) != list(range(len(g.fields))):
        raise ValueError("need positive capacity, nonnegative rounds and a full permutation")
    penalties: Counter[Key] = Counter()
    ps = []
    for i in order:
        p = _move(
            g,
            ps,
            Placement(i, 0, 0, 0, 0.0),
            plates,
            count,
            penalties,
            Random(seed + i),
            True,
            construct=True,
        )
        if p is None:
            raise ValueError(f"piece {i} cannot fit an empty plate")
        ps.append(p)
    ps.sort(key=lambda p: p.piece)
    rng = Random(seed)
    history = []
    errors = conflicts(g, ps, count)

    def score(overlaps: dict[Key, int]) -> int:
        return sum(n * ((8 if key[2] == 1 else 4) + penalties[key]) for key, n in overlaps.items())

    for step in range(sweeps + 1):
        history.append(sum(errors.values()))
        if not errors:
            validate_layout(g, ps, (1 << count) - 1)
            return ps, history
        if step == sweeps:
            break
        proposed = _sweep(g, ps, count, penalties)
        # A joint proposal can introduce new collisions. Compare whole states
        # on each independent plate before committing its moves together.
        after = conflicts(g, proposed, count)
        accepted = set()
        for plate in range(plates):
            before_cost = score({k: n for k, n in errors.items() if ps[k[0]].plate == plate})
            after_cost = score({k: n for k, n in after.items() if ps[k[0]].plate == plate})
            if after_cost < before_cost:
                accepted.add(plate)
        ps = [p if p.plate in accepted else ps[p.piece] for p in proposed]
        errors = conflicts(g, ps, count)
        if not errors:
            continue
        if not accepted:
            _penalize(penalties, errors)
        pair = rng.choices(list(errors), weights=list(errors.values()))[0]
        i = rng.choice(pair[:2])
        candidate = _move(g, ps, ps[i], plates, count, penalties, rng, False)
        if candidate is not None:
            ps[i] = candidate
            errors = conflicts(g, ps, count)
    return None, history
