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
    *,
    fixed: bool = False,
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
        candidate = _move(g, ps, ps[i], plates, count, penalties, rng, False, fixed=fixed)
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
    deferred: bool = False
    preserved_at: int | None = None


def _assignment(poses: list[Placement]) -> tuple[tuple[int, ...], ...]:
    groups: dict[int, list[int]] = {}
    for p in poses:
        groups.setdefault(p.plate, []).append(p.piece)
    return tuple(sorted(tuple(sorted(group)) for group in groups.values()))


class _Assignments:
    """Retain the state preceding the first transfer per opening in a round."""

    def __init__(self) -> None:
        self.latest: dict[int, list[Placement]] = {}
        self.before: dict[int, tuple[int, list[Placement]]] = {}

    def record(self, index: int, sweep: int, poses: list[Placement]) -> None:
        last = self.latest.get(index)
        if last and index not in self.before and _assignment(last) != _assignment(poses):
            self.before[index] = (sweep - 1, last)
        self.latest[index] = poses.copy()

    def alternative(self, active: list[int]) -> tuple[int, int, list[Placement]] | None:
        if len(active) < 2:
            return None
        represented = {_assignment(self.latest[i]) for i in active}
        # Protect the ordinary parent too. Only the last slot can change hands.
        for i in active[:-1]:
            if i in self.before:
                step, ps = self.before[i]
                if _assignment(ps) not in represented:
                    return i, step, ps
        return None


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


def plate_losses(g: Geometry, poses: list[Placement], count: int) -> dict[int, int]:
    """Count shared cells per plate, including clear plates in the result."""
    plates = {p.piece: p.plate for p in poses}
    losses = dict.fromkeys(plates.values(), 0)
    for (i, _, _), n in conflicts(g, poses, count).items():
        losses[plates[i]] += n
    return losses


class _Balance:
    """Keep each opening's best concentrated snapshot for fallback."""

    def __init__(self, g: Geometry, count: int) -> None:
        self.g = g
        self.count = count
        self.deferred: dict[tuple, tuple[int, Trial]] = {}

    def assess(
        self,
        order: list[int],
        history: list[int],
        poses: list[Placement],
        limit: int | None,
        restarted: bool = False,
        preserved_at: int | None = None,
    ) -> tuple[int, bool]:
        total = history[-1]
        # Promotion needs the peak even before a path reaches the handoff limit.
        loads = plate_losses(self.g, poses, self.count)
        peak = max(loads.values(), default=0)
        score = total + peak
        if len(loads) < 3 or 2 * peak <= total or limit is None or total > limit:
            return score, False
        key = (tuple(order), restarted, preserved_at)
        if key not in self.deferred or score < self.deferred[key][0]:
            self.deferred[key] = (
                score,
                Trial(
                    order,
                    None,
                    history.copy(),
                    proposal=poses.copy(),
                    restarted=restarted,
                    deferred=True,
                    preserved_at=preserved_at,
                ),
            )
        return score, True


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
    balance: _Balance | None,
    ranks: list[list[int]],
    preserved: dict[int, int],
) -> Iterator[tuple[int, list[Trial]]]:
    """Resume promising discarded openings, then diversify the winner's random moves."""
    emitted = {_pose_key(primary)}
    # Freeze reserve selection before resuming paths. Only the raw histories
    # continue to grow because standby does not run another promotion round.
    active = _reserve_orders(orders, ranks, winner, dropped)
    # The ordinary parent can cross the threshold before its alternative
    # takes a single sweep. Its empty history would otherwise rank last.
    if winner not in preserved:
        for i in reversed(preserved):
            if orders[i] == orders[winner]:
                active = [i, *(j for j in active if j != i)][:6]
                break
    preserved.pop(winner, None)
    paths[winner] = restart
    histories[winner] = []
    active.append(winner)
    # Allow up to 16 initial batches per reserve. Once below the handoff
    # threshold, keep the best snapshot during two more batches.
    for i in active:
        history = histories[i]
        best = None
        best_score = float("inf")
        end = len(history) + 16 * initial
        while len(history) < end:
            if deadline is not None and monotonic() >= deadline:
                break
            try:
                layout, loss = next(paths[i])
            except StopIteration:
                break
            history.append(loss)
            score, skip = loss, False
            if balance and loss <= handoff:
                score, skip = balance.assess(
                    orders[i], history, layout or observed, handoff, i == winner, preserved.get(i)
                )
            if loss <= handoff and not skip and score < best_score:
                best_score = score
                if best is None:
                    end = len(history) + 2 * initial
                best = Trial(
                    orders[i],
                    None,
                    history.copy(),
                    proposal=layout or observed.copy(),
                    restarted=i == winner,
                    preserved_at=preserved.get(i),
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
    balanced: bool = False,
    preserve_assignments: bool = False,
) -> Iterator[tuple[int, list[Trial]]]:
    """Try balanced handoffs first, then fill unused slots from saved proposals."""
    balance = _Balance(g, count) if balanced and plates > 1 and handoff is not None else None
    rounds = _rounds(
        g,
        orders,
        plates,
        count,
        initial,
        seed,
        report,
        verify,
        handoff=handoff,
        retries=retries,
        deadline=deadline,
        balance=balance,
        preserve_assignments=preserve_assignments and plates > 1 and handoff is not None,
    )
    if balance is None:
        yield from rounds
        return
    emitted = set()
    for budget, rows in rounds:
        if rows and rows[-1].proposal:
            emitted.add(_pose_key(rows[-1].proposal))
        yield budget, rows
        if len(emitted) >= 1 + retries:
            return
    # A timeout prevents new sweeps but cannot invalidate an earlier crossing.
    for _, trial in sorted(balance.deferred.values(), key=lambda item: item[0]):
        if trial.proposal and (key := _pose_key(trial.proposal)) not in emitted:
            emitted.add(key)
            yield len(trial.history) - 1, [trial]
            if len(emitted) >= 1 + retries:
                return


def _rounds(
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
    balance: _Balance | None = None,
    preserve_assignments: bool = False,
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

    assignments = _Assignments() if preserve_assignments else None
    preserved: dict[int, int] = {}
    orders = orders.copy()
    paths = [
        _trajectory(g, o, plates, count, seed, capture if handoff is not None else None)
        for o in orders
    ]
    histories: list[list[int]] = [[] for _ in orders]
    ranks: list[list[int]] = [[] for _ in orders]
    active = list(range(len(orders)))
    dropped: list[int] = []
    budget = initial
    while active:
        rows: list[Trial] = []
        eligible = []
        for i in active:
            history = histories[i]
            layout = None
            skip = False
            try:
                while len(history) <= budget:
                    if deadline is not None and monotonic() >= deadline:
                        return
                    layout, loss = next(paths[i])
                    history.append(loss)
                    if assignments:
                        assignments.record(i, len(history) - 1, layout or observed)
                    score, skip = loss, False
                    if balance:
                        score, skip = balance.assess(
                            orders[i],
                            history,
                            layout or observed,
                            handoff,
                            preserved_at=preserved.get(i),
                        )
                    ranks[i].append(score)
                    if handoff is not None and loss <= handoff and not skip:
                        break
                    if layout is not None:
                        if verify is not None:
                            verify(layout)
                        break
            except ValueError as exc:
                row = Trial(orders[i], None, history.copy(), str(exc))
            else:
                if handoff is not None and history[-1] <= handoff and not skip:
                    # Even a coarse zero needs independent fine and mesh validation.
                    rows.append(
                        Trial(
                            orders[i],
                            None,
                            history.copy(),
                            proposal=layout or observed.copy(),
                            preserved_at=preserved.get(i),
                        )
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
                            balance,
                            ranks,
                            preserved,
                        )
                    return
                eligible.append(i)
                row = Trial(orders[i], layout, history.copy(), preserved_at=preserved.get(i))
            rows.append(row)
            if report is not None:
                report(budget, row)
        yield budget, rows
        if len(active) == 1 or any(row.layout is not None for row in rows):
            return
        eligible.sort(key=lambda i: (min(ranks[i]), ranks[i][-1], i))
        active = eligible[: (len(eligible) + 1) // 2]
        if assignments:
            fork = None if any(i in preserved for i in active) else assignments.alternative(active)
            if fork:
                parent, step, poses = fork
                index = len(paths)
                orders.append(orders[parent])
                # _relax yields the saved state first. Keep only earlier scores so
                # the new trajectory has an unbroken, correctly numbered history.
                histories.append(histories[parent][:step])
                ranks.append(ranks[parent][:step])
                paths.append(_relax(g, poses, plates, count, seed, capture, fixed=True))
                preserved[index] = step
                active[-1] = index
            assignments.before.clear()
        if budget == initial:
            dropped = [i for i in eligible if i not in active]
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
