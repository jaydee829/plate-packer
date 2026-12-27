"""Fixed-plate feasibility search with movable pieces and soft overlap costs."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from random import Random
from time import monotonic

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
    if sweeps < 0:
        raise ValueError("negative sweep budget")
    history = []
    for layout, loss in _trajectory(g, order, plates, count, seed):
        history.append(loss)
        if layout is not None or len(history) > sweeps:
            return layout, history
    raise RuntimeError("trajectory stopped unexpectedly")


def _trajectory(
    g: Geometry,
    order: list[int],
    plates: int,
    count: int,
    seed: int,
    observe: Callable[[list[Placement]], None] | None = None,
) -> Iterator[tuple[list[Placement] | None, int]]:
    if plates < 1 or sorted(order) != list(range(len(g.fields))):
        raise ValueError("need positive capacity and a full permutation")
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
    yield from _relax(g, ps, plates, count, seed, observe)


def _relax(
    g: Geometry,
    ps: list[Placement],
    plates: int,
    count: int,
    seed: int,
    observe: Callable[[list[Placement]], None] | None = None,
) -> Iterator[tuple[list[Placement] | None, int]]:
    penalties: Counter[Key] = Counter()
    rng = Random(seed)
    errors = conflicts(g, ps, count)

    def score(overlaps: dict[Key, int]) -> int:
        return sum(n * ((8 if key[2] == 1 else 4) + penalties[key]) for key, n in overlaps.items())

    while True:
        if not errors:
            validate_layout(g, ps, (1 << count) - 1)
            yield ps, 0
            return
        if observe is not None:
            observe(ps.copy())
        yield None, sum(errors.values())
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


def paired_orders(base: list[int]) -> list[list[int]]:
    """Pair each control with a second piece about half a ranking away."""
    if len(base) < 3:
        raise ValueError("second-piece comparison needs at least three pieces")
    orders = []
    for rank, control in enumerate(first_orders(base)):
        idx = (rank + len(base) // 2) % len(base)
        while base[idx] in control[:2]:
            idx = (idx + 1) % len(base)
        second = base[idx]
        orders.extend([control, [control[0], second, *[p for p in control[1:] if p != second]]])
    return orders


@dataclass
class Trial:
    """Snapshot of an order at one cumulative budget."""

    order: list[int]
    layout: list[Placement] | None
    history: list[int]
    error: str | None = None
    proposal: list[Placement] | None = None
    restarted: bool = False


def _pose_key(poses: list[Placement]) -> tuple:
    # Contact scores and plate labels do not affect refinement.
    plates: dict[int, int] = {}
    return tuple(
        (p.piece, plates.setdefault(p.plate, len(plates)), p.row, p.col, p.angle)
        for p in sorted(poses, key=lambda p: p.piece)
    )


def _reserve_orders(
    orders: list[list[int]], histories: list[list[int]], winner: int, dropped: list[int]
) -> list[int]:
    """Give one slow start a second chance before revisiting the runners-up."""
    ranked = sorted(
        (i for i in range(len(orders)) if i != winner),
        key=lambda i: (min(histories[i], default=float("inf")), i),
    )
    if dropped:
        # Ranking by best loss favors paths that got more sweeps. Use
        # construction quality alone for one path lost at the first cut.
        slow = min(dropped, key=lambda i: (histories[i][0], i))
        ranked.remove(slow)
        ranked.insert(0, slow)
    return ranked[:6]


def _standby(
    orders: list[list[int]],
    histories: list[list[int]],
    paths: list[Iterator[tuple[list[Placement] | None, int]]],
    winner: int,
    primary: list[Placement],
    observed: list[Placement],
    initial: int,
    handoff: int,
    deadline: float | None,
    retries: int,
    dropped: list[int],
    restart: Iterator[tuple[list[Placement] | None, int]],
) -> Iterator[tuple[int, list[Trial]]]:
    """Resume promising discarded openings, then diversify the winner's random moves."""
    emitted = {_pose_key(primary)}
    active = _reserve_orders(orders, histories, winner, dropped)
    paths[winner] = restart
    histories[winner] = []
    active.append(winner)
    # Allow up to 16 initial batches per reserve. Once below the handoff
    # threshold, keep the best snapshot during two more batches.
    for i in active:
        history = histories[i]
        best = None
        end = len(history) + 16 * initial
        while len(history) < end:
            if deadline is not None and monotonic() >= deadline:
                break
            try:
                layout, loss = next(paths[i])
            except StopIteration:
                break
            history.append(loss)
            if loss <= handoff and (best is None or loss < best.history[-1]):
                if best is None:
                    end = len(history) + 2 * initial
                best = Trial(
                    orders[i],
                    None,
                    history.copy(),
                    proposal=layout or observed.copy(),
                    restarted=i == winner,
                )
            if layout is not None:
                break
        if best is not None and best.proposal:
            key = _pose_key(best.proposal)
            if key not in emitted:
                emitted.add(key)
                paused = monotonic()
                yield len(history) - 1, [best]
                retries -= 1
                if not retries:
                    return
                if deadline is not None:
                    deadline += monotonic() - paused
        if deadline is not None and monotonic() >= deadline:
            return


def halving(
    g: Geometry,
    orders: list[list[int]],
    plates: int,
    count: int,
    initial: int,
    seed: int,
    report: Callable[[int, Trial], None] | None = None,
    verify: Callable[[list[Placement]], None] | None = None,
    *,
    handoff: int | None = None,
    retries: int = 0,
    deadline: float | None = None,
) -> Iterator[tuple[int, list[Trial]]]:
    """Double cumulative rounds while retaining the better half, rounded up.

    Each generator preserves the current layout, penalties and RNG. Rank by
    minimum observed overlap, then by current overlap, then original index.
    Rejected layouts are logged and excluded from promotion.
    With handoff set, yield the first proposal immediately. Continuing the
    iterator requests up to retries more proposals. Mesh work between
    handoffs does not consume the coarse search allowance.
    For n starts the maximum budget is initial times the next power of two at least n.
    """
    if initial < 1 or not orders:
        raise ValueError("need orders and a positive initial sweep budget")
    # A single scratch buffer is safe because each path is advanced synchronously.
    observed: list[Placement] = []

    def capture(ps: list[Placement]) -> None:
        observed[:] = ps

    paths = [
        _trajectory(g, o, plates, count, seed, capture if handoff is not None else None)
        for o in orders
    ]
    histories: list[list[int]] = [[] for _ in orders]
    active = list(range(len(orders)))
    dropped: list[int] = []
    budget = initial
    while active:
        rows: list[Trial] = []
        eligible = []
        for i in active:
            history = histories[i]
            layout = None
            try:
                while len(history) <= budget:
                    if deadline is not None and monotonic() >= deadline:
                        return
                    layout, loss = next(paths[i])
                    history.append(loss)
                    if handoff is not None and loss <= handoff:
                        break
                    if layout is not None:
                        if verify is not None:
                            verify(layout)
                        break
            except ValueError as exc:
                row = Trial(orders[i], None, history.copy(), str(exc))
            else:
                if handoff is not None and history[-1] <= handoff:
                    # Even a coarse zero needs independent fine and mesh validation.
                    rows.append(
                        Trial(orders[i], None, history.copy(), proposal=layout or observed.copy())
                    )
                    paused = monotonic()
                    yield budget, rows
                    # Only this target pauses its coarse clock. Later reductions
                    # still use the original deadline held by consolidate_hybrid.
                    if retries > 0:
                        if deadline is not None:
                            deadline += monotonic() - paused
                        yield from _standby(
                            orders,
                            histories,
                            paths,
                            i,
                            layout or observed.copy(),
                            observed,
                            initial,
                            handoff,
                            deadline,
                            retries,
                            dropped,
                            _trajectory(g, orders[i], plates, count, seed + 1, capture),
                        )
                    return
                eligible.append(i)
                row = Trial(orders[i], layout, history.copy())
            rows.append(row)
            if report is not None:
                report(budget, row)
        yield budget, rows
        if len(active) == 1 or any(row.layout is not None for row in rows):
            return
        eligible.sort(key=lambda i: (min(histories[i]), histories[i][-1], i))
        active = eligible[: (len(eligible) + 1) // 2]
        if budget == initial:
            dropped = eligible[len(active) :]
        budget *= 2


def replay_minimum(
    g: Geometry, order: list[int], plates: int, count: int, seed: int, history: list[int]
) -> list[Placement]:
    """Recover a rejected state for diagnostics only after checking every score."""
    if not history or min(history) <= 0:
        raise ValueError("expected a nonempty unresolved trace")
    target = history.index(min(history))
    observed: list[Placement] = []

    def capture(ps: list[Placement]) -> None:
        observed[:] = ps

    for step, (_, loss) in enumerate(_trajectory(g, order, plates, count, seed, capture)):
        if loss != history[step]:
            raise ValueError(f"diverged at sweep {step}: {loss} != {history[step]}")
        if step == target:
            return observed
    raise ValueError("trajectory ended before target")


def plate_retries(
    g: Geometry, poses: list[Placement], count: int, seed: int, retries: int
) -> Iterator[tuple[list[Placement], int]]:
    """Restart penalty search on the residents of one coarse handoff plate."""
    if len({p.plate for p in poses}) != 1 or len({p.piece for p in poses}) != len(poses):
        raise ValueError("expected distinct residents of one plate")
    # The fixed search indexes placements by piece ID. Map just the stalled
    # residents into a dense range so no move can touch a cleared plate.
    ids = sorted(p.piece for p in poses)
    local = Geometry(
        [g.bodies[i] for i in ids], [g.full[i] for i in ids], [g.fields[i] for i in ids], g.border
    )
    start = [
        replace(p, piece=i, plate=0) for i, p in enumerate(sorted(poses, key=lambda p: p.piece))
    ]
    seen = {_pose_key(start)}
    observed: list[Placement] = []

    def capture(ps: list[Placement]) -> None:
        observed[:] = ps

    for attempt in range(retries):
        best = None
        minimum = float("inf")
        for step, (solution, loss) in enumerate(
            _relax(local, start, 1, count, seed + attempt, capture)
        ):
            current = solution or observed
            if loss < minimum and _pose_key(current) not in seen:
                minimum = loss
                best = current.copy()
            # Step zero is the unchanged handoff, before any sweeps.
            if solution is not None or step == 48:
                break
        if best is not None:
            seen.add(_pose_key(best))
            yield [replace(p, piece=ids[p.piece], plate=poses[0].plate) for p in best], int(minimum)
