"""Choose a small reinsertion group by probing raster obstructions."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import product

from plate_packer.diagnostics import Geometry
from plate_packer.feedback import conflicts
from plate_packer.packer import Placement


def select_group(
    g: Geometry, poses: list[Placement], pair: tuple[int, int], count: int
) -> list[int]:
    """Follow the least obstructed axis away from a failing mesh pair.

    Each probe moves a single mask, never the incumbent. The first blocker
    becomes the rotation pivot. Later blockers are reseated to make room.
    """
    starts = {p.piece: p for p in poses}
    if (
        len(starts) != len(poses)
        or len({p.plate for p in poses}) != 1
        or len(set(pair)) != 2
        or not set(pair) <= starts.keys()
    ):
        raise ValueError("Expected two distinct residents of one plate")
    reach = max(1, round(min(g.border.shape) / 10))

    def probe(p: Placement, axis: int, sign: int) -> Placement | None:
        mask = g.full[p.piece][p.angle]
        origin = [p.row, p.col]
        limit = g.border.shape[axis] - mask.shape[axis]
        origin[axis] = max(0, min(limit, origin[axis] + sign * reach))
        y, x = origin
        if (y, x) == (p.row, p.col) or (
            g.border[y : y + len(mask), x : x + mask.shape[1]] & (mask != 0)
        ).any():
            return None
        return replace(p, row=y, col=x)

    def hits(p: Placement, q: Placement) -> int:
        return sum(conflicts(g, [p, q], count).values())

    def blockers(p: Placement, moved: Placement, excluded: set[int]) -> dict[int, int]:
        changes = {}
        for q in poses:
            if q.piece in excluded:
                continue
            growth = hits(moved, q) - hits(p, q)
            if growth > 0:
                changes[q.piece] = growth
        return changes

    options = []
    for i, axis, sign in product(sorted(pair), range(2), (-1, 1)):
        p = starts[i]
        other = starts[pair[1] if pair[0] == i else pair[0]]
        moved = probe(p, axis, sign)
        if moved is None:
            continue
        loss = hits(moved, other)
        if loss >= hits(p, other):
            continue
        growth = blockers(p, moved, set(pair))
        options.append((loss, len(growth), sum(growth.values()), i, axis, sign, growth))
    if not options:
        return sorted(pair)
    _, _, _, i, axis, sign, growth = min(options)
    chain = [i]
    while growth and len(chain) < 4:
        p = starts[chain[-1]]
        # Follow the center line before grazing neighbors at the ends of long masks.
        cross = 1 - axis
        center = (p.row, p.col)[cross] + g.full[p.piece][p.angle].shape[cross] / 2

        choices = []
        for j, change in growth.items():
            q = starts[j]
            low = (q.row, q.col)[cross]
            choices.append((not low <= center < low + g.full[j][q.angle].shape[cross], -change, j))
        next_id = min(choices)[2]
        chain.append(next_id)
        q = starts[next_id]
        shifted = probe(q, axis, sign)
        if shifted is None:
            break
        growth = blockers(q, shifted, set(pair).union(chain))
    if len(chain) == 1:
        return [i, next(j for j in pair if j != i)]
    chain[0], chain[1] = chain[1], chain[0]
    return chain


def group_candidates(
    g: Geometry, poses: list[Placement], pair: tuple[int, int], count: int
) -> Iterator[list[int]]:
    """Follow new blocking pairs without repeatedly rotating the same pivot."""
    seen = set()
    emitted = set()
    while frozenset(pair) not in seen:
        seen.add(frozenset(pair))
        group = select_group(g, poses, pair, count)
        if tuple(group) in emitted:
            break
        emitted.add(tuple(group))
        yield group
        pair = group[0], group[1]
