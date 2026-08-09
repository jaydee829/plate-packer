# Search Diversity — Epoch Restarts + Straggler-First Moves + Config Reference

**Date:** 2026-08-09
**Builds on:** the improve() coarse-to-fine ILS (ADR-012), beam-aware
consolidation (ADR-017), nesting-aware scoring (ADR-016).
**Status:** approved in brainstorm (user: epoch-based restarts; fixed
restart count; two independent knobs; plus a consolidated config-knob
reference doc).

## Problem

The patience-500 diagnostic (491 coarse evaluations, 30-piece Tome set)
produced zero improvement past 4 plates: the ILS is **single-basin**. The
incumbent only ever moves by perturbing or shaking around the best-known
ordering, so the search can never evaluate a genuinely fresh ordering —
the landscape reachable from the difficulty-seed basin simply does not
contain a 3-plate layout. Effort is not the constraint; move structure is.
Feasibility math says 3 plates needs ~63.3% average occupancy and the best
observed single plate is 66.5% — tight but plausible.

Two additions attack this (user-selected bundle), plus one documentation
gap: the config surface has grown to ~24 knobs with no single reference.

## Decision

1. **Epoch-based restarts** (`improve(..., restarts=0)`, config
   `packing.restarts = 3`): the `patience` stall, instead of terminating,
   restarts the incumbent from a fresh seed ordering, up to `restarts`
   times. Each epoch explores its own basin; the beam collects every
   basin's best, finally feeding beam-aware consolidation diverse fine
   candidates.
2. **Straggler-promote move** (`improve(..., straggler_moves=False)`,
   config `packing.straggler_moves = true`): a new perturbation operator
   that moves ALL pieces of the min-fill plate to the ordering front so
   greedy seats them first on empty plates and packs the big pieces around
   them.
3. **Config reference doc**: `docs/configuration.md` — every TOML knob in
   one place, guarded by a test that fails when a `PackConfig` field is
   missing from the doc.

Knobs are independent (A/B attributable), default **on in config, off in
the library** — the `nest_alpha`/`consolidate` layering. Knob-off is
byte-identical to today (pinned).

## Epoch-based restarts

### State split

The loop's state divides into:

- **Global** (semantics unchanged from today): `best`, `best_order`,
  `best_fit`, `beam_list`, `improvements`, `on_improve`. `improvements`
  counts new global bests; `on_improve` fires on them.
- **Epoch**: `epoch_best` (placements), `epoch_order`, `epoch_fit`,
  `incumbent`, `fails`, `marker`, `evals_since_marker`.

Perturbation, acceptance, shake, and the stall marker all work against the
**epoch** state — after a restart the search must climb its new basin, not
get dragged back to the old one. Targeted moves receive the epoch best's
placements and fills (same order/placements pairing convention as today;
the existing best-vs-incumbent divergence after a shake is untouched).

In epoch 1 the epoch state and global state coincide (they start equal and
any epoch improvement in epoch 1 is a global improvement), so a uniform
epoch-state implementation is **automatically byte-identical** when
`restarts=0` — no behavioral branches beyond the stall handler, and no
extra RNG draws.

Update rules per accepted candidate (`fit > epoch_fit`):

- epoch: `epoch_best/epoch_order/epoch_fit = result/candidate/fit`,
  `incumbent = candidate`, `fails = 0`; marker logic as today but against
  epoch fitness (`if epoch_fit - marker >= min_improvement: reset marker`).
- beam: `_update_beam(beam_list, candidate, fit, beam)` on **every epoch
  improvement** — weaker basins still compete for fine-repack slots (beam
  ranks by coarse fitness and dedupes orderings, both unchanged).
- global: if `fit > best_fit`, update `best/best_order/best_fit`,
  `improvements += 1`, fire `on_improve`.

Shake (`fails >= SHAKE_AFTER`) restarts the incumbent from a shaken
`epoch_order`, as today (epoch 1: identical behavior).

### Stall handler

When `evals_since_marker >= patience`:

- if `restarts_used < restarts`: pick the next restart ordering (rotation
  below), evaluate it (counts toward `evaluations`; the wall-clock check
  at the loop top still governs), set the full epoch state from it
  (`marker` = its fitness, `evals_since_marker = 0`, `fails = 0`),
  `restarts_used += 1`, continue. The restart evaluation also goes through
  the beam/global update rules above (a lucky restart can be a new global
  best).
- else: break (exactly today's stall stop).

So `patience` becomes **per-epoch** when restarts are on and is unchanged
when off; total coarse effort is bounded by roughly
`(restarts + 1) × (stall length)` or `budget_s`, whichever bites first.

### Restart seed rotation

A module-level helper (unit-testable):

```text
_restart_order(k, best_order, best_placements, fills, seed_ord, rng) -> list[int]
```

`k` = 0-based restart index; rotation by `k % 3`:

- **0 — straggler-promoted global best**: donor = argmin of the global
  best's coarse fills; movers = donor-plate pieces, shuffled among
  themselves via `rng.permutation`; the rest of `best_order` keeps its
  relative order; result = movers + rest. If the global best has fewer
  than 2 plates, fall through to case 1.
- **1 — pure random permutation** of the piece indices
  (`rng.permutation(len(seed_ord))`).
- **2 — jittered difficulty**: `shake(seed_ord, None, None, rng)` — the
  existing shake uses only the placement-independent random moves, so
  passing None placements/fills is safe.

The straggler-promoted *restart* belongs to the restarts feature and runs
regardless of the `straggler_moves` knob — the knobs attribute the two
features as the user defined them (restart diversity vs. perturbation
operator), not the shared mechanism.

### Reporting

`ImproveResult` gains `restarts_used: int = 0` (restarts actually
performed; < configured when the wall-clock budget expires first). The
field sits after `plates_dropped`.

## Straggler-promote move

```text
_move_straggler_promote(order, placements, fills, rng):
    if len(fills) < 2: fall back to _move_random_reinsert
    donor = argmin(fills)
    movers = pieces placed on donor plate, shuffled via rng.permutation
    rest  = order minus movers, relative order preserved
    return movers + rest
```

Fallback mirrors `_move_targeted_reinsert`'s guard. Note the move consumes
the same placements/fills the other targeted moves receive (the epoch
best's coarse layout).

Gating: `perturb(order, placements, fills, rng, moves=_MOVES)` gains a
move-table parameter. `improve()` selects the table once:

- `straggler_moves=False` → `_MOVES` (the exact current table — same
  object, same RNG draw mapping, byte-identical).
- `straggler_moves=True` → `_MOVES_STRAGGLER`:

| weight | move |
|--------|------|
| 0.40 | `_move_targeted_reinsert` |
| 0.20 | `_move_targeted_swap` |
| 0.15 | `_move_random_swap` |
| 0.10 | `_move_random_reinsert` |
| 0.10 | `_move_straggler_promote` |
| 0.05 | `_move_window_shuffle` |

(Weights shaved from the two targeted moves; promote is a large
destructive move — 10% is enough. Sum = 1.00.)

`shake`'s `_RANDOM_MOVES` is untouched (promote is placement-dependent and
too destructive to stack 4×).

## Config & CLI

- `PackConfig.restarts: int = 3` — TOML `packing.restarts`, `int()`
  coercion, validated `>= 0` ("packing.restarts must be >= 0").
  Library default in `improve()` is 0; `improve()` raises ValueError on
  negative (same guard style as `pack()`'s `nest_alpha`).
- `PackConfig.straggler_moves: bool = True` — TOML
  `packing.straggler_moves`, plain `bool()` coercion, no validation
  (the `consolidate` pattern). Library default False.
- CLI threads both into the `improve()` call. The existing improve summary
  line gains `, restarts {restarts_used}/{cfg.restarts}` (improve path
  only; budget-0 paths untouched). The addition appears in both the echoed
  line and `report.txt` (they share the line today).

## Guarantees — and one honest caveat

- **Knobs off ⇒ byte-identical** to today (pinned by tests).
- With restarts on, epochs only ADD evaluations after the point where
  today's run would stop, and the coarse global best is monotone — the
  **coarse** outcome never regresses vs. knob-off on the same seed.
- The **fine** outcome is expected-better but NOT provably ≥: restarts add
  beam entries, and a new higher-coarse-fitness ordering can displace a
  beam member that would have won at fine resolution. Do not claim a fine
  monotonicity guarantee anywhere (docstring or ADR) — state the coarse
  guarantee and this caveat explicitly.
- Determinism story unchanged: deterministic per seed for a fixed number
  of coarse evaluations; stall-driven runs (budget generous) are fully
  reproducible, budget-driven runs are not. `patience` semantics change
  (per-epoch) ONLY when `restarts > 0` — docstring updated.

## Configuration reference doc

`docs/configuration.md`: one table per TOML section (`[printer]`,
`[packing]`, `[paths]`) covering **every** `PackConfig` field — TOML key,
type, default, valid range, and 1–2 sentence semantics with ADR
references where one exists (nest_alpha→ADR-016, consolidate→ADR-017,
restarts/straggler_moves→this spec's ADR, support_aware→ADR-013,
support_cut_cap_mm→ADR-014/015, safety_grid/angle_cap/min_edge_frac/
coarse_res_mm/beam→ADR-012, spacing_mm→ADR-010, ordering/placement/
patience/min_improvement/improve_budget_s/seed→ADR-012 search surface,
working_res_mm→ADR-009 canonical-multiple rule). Also documents the
loading rules: missing file/keys → defaults, unknown keys ignored, and
the library-vs-config default layering for search knobs.

Enforcement:

- A test (`tests/test_docs.py`) iterates `dataclasses.fields(PackConfig)`
  and asserts each field name appears in `docs/configuration.md` — adding
  a knob without documenting it fails CI.
- A maintenance line in `docs/project_notes/key_facts.md`:
  configuration.md is the single-source knob reference; update it when
  the config surface changes.
- README links the doc from the Development section.

The doc lands in the same PR **including** the two new knobs.

## What deliberately does not change

- `pack()`, `packer.py`, consolidation, legality, scoring: untouched —
  this cycle is entirely `improve.py` + config/CLI/docs.
- Coarse-to-fine structure, beam ranking (coarse fitness, dedup by
  ordering), fine-candidate generation, `_post` consolidation: untouched.
- `SHAKE_AFTER`, `SHAKE_MOVES`, `SAMPLE`, `WINDOW`, `_RANDOM_MOVES`:
  untouched.
- No ejection chains (deferred escalation), no adaptive restart counts,
  no restart-seed learning. YAGNI.

## Testing

Parametrized, atomic cases; probe-verify hand-computed orderings before
asserting (SDD lesson):

- **`_move_straggler_promote` units**: donor-plate pieces land at the
  front (shuffled), non-movers keep relative order, movers set exactly
  matches the donor plate, `len(fills) < 2` falls back to
  random-reinsert.
- **`_restart_order` units**: k=0 straggler-promoted (front block = donor
  pieces, rest preserves best_order's relative order), k=0 with a
  single-plate best falls through to permutation, k=1 permutation is a
  valid reordering of all pieces, k=2 jitter differs from seed_ord (with
  a seed where shake actually changes it) and is a valid permutation,
  k=3 wraps to case 0.
- **Move-table gating**: `perturb` with the straggler table can produce a
  promote move (seeded rng landing in its probability slot);
  `straggler_moves=False` uses `_MOVES` (spy/identity assert).
- **Epoch behavior** (deterministic small fixture, generous budget):
  `restarts=N` run performs more evaluations than the `restarts=0` run on
  the same seed and reports `restarts_used == N`; coarse-driven result
  fitness ≥ the knob-off run's (monotone global best); `restarts=0`
  evaluation count is byte-identical to today's (pinned number).
- **Restart-as-global-best**: a fixture where a restart ordering
  immediately beats the incumbent (verify global best/beam pick it up) is
  timing-fragile to hand-craft; cover via the rotation units + epoch
  integration; add only if a deterministic fixture proves cheap.
- **Validation**: `improve(restarts=-1)` raises; config coercion/defaults
  round-trip; `packing.restarts = 0` and `straggler_moves = false` TOML
  round-trips.
- **CLI**: threading spy (`restarts=cfg.restarts`,
  `straggler_moves=cfg.straggler_moves`); report line contains
  `restarts {used}/{configured}` on the improve path; absent on budget-0.
- **Docs completeness test** as specified above.

## Baseline plan (post-merge)

Re-run the 30-piece Tome set on config defaults (`restarts = 3`,
`straggler_moves = true`, patience 30 per epoch): target **3 plates** from
the 4-plate plateau. A/B each knob off individually to attribute. If the
bundle still cannot reach 3 plates, the recorded escalation is ejection
chains (consolidate() is the ready-made commit mechanism), then 2.5D
Z-banding as the ultimate density unlock.

## Open questions

None blocking. If restarts routinely find their best basin on the
straggler-promoted seed, a future cycle could weight the rotation instead
of cycling uniformly.
