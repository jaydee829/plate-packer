# Last-Plate Consolidation — Beam-Aware Post-Pass to Drop Underfilled Plates

**Date:** 2026-08-08
**Builds on:** ADR-015 (raft-fusion legality), ADR-016 (alpha-blended anchor
scoring, `_best_spot_bounded`), the improve() beam search (ADR-012).
**Status:** approved in brainstorm (user: beam-aware scope; config knob
`packing.consolidate` default on).

## Problem

Greedy assigns pieces to plates first-fit and never revisits the assignment;
the improve() search permutes insertion *order* but every evaluation still
ends with whatever stragglers spilled last. On the 30-piece Tome baseline the
last plate holds 4 pieces at 12.9% occupancy while plates 1–3 carry ~23% of
combined free area — the pieces would fit, but nothing ever tries to move
them. Additionally, improve() returns the highest-*fitness* candidate;
Falkenauer fitness correlates with "last plate nearly empty" but does not
guarantee it, so the beam member that *could* consolidate to fewer plates may
lose the selection to one that cannot.

## Decision

Add a **consolidation post-pass**: `consolidate()` in `packer.py`, applied at
fine resolution to completed placements. Repeatedly try to eliminate the last
plate by re-placing each of its pieces onto earlier plates using the exact
legality and scoring machinery that placed them (`_best_spot_bounded`);
commit a round only if **every** piece relocates (all-or-nothing on a scratch
copy), then loop on the new last plate until a round fails. Run it
**beam-aware** inside improve(): consolidate every fine candidate and select
the winner by **plate count first, fitness second**. Gate everything behind
`packing.consolidate` (default `true`) so benchmarks can A/B its
contribution.

### The algorithm

```
consolidate(placements, prerotated, boundary, border, choose, edge_weight, nest_alpha)
  -> (placements, plates_dropped)
```

1. If fewer than 2 plates, return unchanged.
2. Let L = last plate index. Rebuild the four per-plate grids for plates
   0..L−1 from the non-L placements at their placed angles — identical update
   rules to `_pack_bounded` (fused piece ⇒ `body` into body grid and `full`
   into fused-full grid; non-fused ⇒ `full` into full_nf; everyone ⇒ `full`
   into full_all). Fused-ness is derived the same way: body ≠ full at any
   angle.
3. For each last-plate piece in decreasing full-mask area (hardest first,
   fail fast): scan plates 0..L−1 **first-fit** (consistent with greedy's
   plate order); on each plate call `_best_spot_bounded` with the piece's
   full rotation-variant set, the same `choose`, `edge_weight`, and
   `nest_alpha` — relocated pieces seek concavities like everyone else. On
   success, update that plate's grids before the next piece. On failure
   across all earlier plates, **abort the round**: return the last
   *committed* state — the original input if no round has succeeded yet,
   otherwise the result of the earlier successful rounds (a failed round 2
   must not discard round 1). The failing round's own moves live only in
   scratch grids and are dropped.
4. If every piece relocated: commit the new placements (updated plate, row,
   col, angle, and score in each moved `Placement`), `plates_dropped += 1`,
   and loop back to step 1.

Termination: each successful round strictly decreases plate count; each
failed round exits. Monotonicity: the pass only ever converts an N-plate
solution into an (N−k)-plate solution with identical piece set and legal
placements — never worse.

### Both collision modes, one function

`boundary=None` (support-aware off) degenerates cleanly: treat
`full_variants = prerotated`, so every piece is non-fused (body == full) and
`_best_spot_bounded`'s non-fused branch — full clears `full_all_occ` and
`border` — reproduces single-mask legality exactly (in `_pack`, plate-mask
pixels live inside the occupancy grid; here `border` is a separate AND term
and the attraction field ORs it back in — same anchors, same scores). No
separate single-mask code path.

Rings (contact halos) are built inside `consolidate`, and only for the
last-plate pieces being moved — placed pieces contribute via grids, not
rings. When `choose` does not use contact (`bottom_left`), rings are None,
as in `pack()`.

### Beam-aware integration (improve)

`improve(..., consolidate=False)` gains a boolean (library default off,
config supplies on — same layering as `nest_alpha`). When on, after
`all_cands` is assembled (seed + beam survivors, each contributing a fine
re-pack and a realized-coarse candidate), every candidate's placements run
through the pass; fitness is recomputed on the consolidated placements; the
winner is `max` by `(−plate_count, fitness)`.

- `fitness_initial` remains the seed candidate's value — now its
  post-consolidation value. The anytime guarantee that survives is
  per-candidate, not cross-candidate: consolidation never lowers a given
  candidate's own fitness (a failed pass returns it unchanged; a successful
  round removes a low-fill plate and raises other fills, which strictly
  increases Falkenauer). It does NOT follow that
  `fitness_final ≥ fitness_initial` — selection is plate-count-first, so a
  fewer-plates candidate can win with lower raw Falkenauer than the seed or
  another rival. The guarantee that does hold across the whole call: the
  returned solution's plate count is ≤ the seed's.
- The coarse search loop is untouched — no consolidation inside
  `eval_coarse` (user-rejected: cost and entanglement for coarse-res results
  that may not survive fine re-pack).
- `ImproveResult` gains `plates_dropped: int` (the winner's count) so the
  CLI can report without re-deriving.

### The greedy-tightness theorem (why beam-aware is the mechanism)

A layout built by greedy insertion is **provably consolidation-tight**: a
piece landed on the last plate only because no earlier plate had a legal
anchor for it (at any rotation) at its placement time, and plate grids only
ever gain occupancy afterward, so the legal map on earlier plates can only
shrink. Therefore the pass can never fire on pure greedy output — which
includes both budget-0 CLI paths AND improve's fine re-pack candidates.

Where it CAN fire: improve's **realized-coarse candidates**
(`_scale_placements`). Coarse masks are block-max conservative supersets, so
a coarse-greedy layout scaled to fine resolution carries real slack — a
straggler that could not fit coarsely may fit finely. Beam-aware application
plus plate-count-first selection is what converts that slack into dropped
plates; it is not an optimization of the design, it is the design.

Consequences:
- Budget-0 CLI paths do **not** run the pass (provably inert on greedy
  output; running it would print a permanently-false-hope report line).
  `consolidate()` itself stays layout-agnostic — the theorem is a property
  of greedy inputs, not of the function.
- If a future source of non-greedy layouts appears (manual layouts, ejection
  chains), the pass applies as-is.

### CLI & config

- `PackConfig.consolidate: bool = True`, TOML `packing.consolidate`, plain
  bool coercion like `support_aware` (no range validation).
- Threading: the improve call passes `consolidate=cfg.consolidate`. Budget-0
  paths: no consolidation (see theorem above).
- Report line, improve path only, printed with the search summary:
  `consolidation: dropped N plate(s)` (N ≥ 1) or
  `consolidation: no plates dropped`. Knob off ⇒ no line.

## What deliberately does not change

- Legality expressions, `_best_spot_bounded`'s scoring, `_pack_bounded`,
  the coarse search loop, Falkenauer fitness definition, cache schema,
  export/verify: untouched. The pass is a consumer of existing primitives.
- No piece-swap / ejection escalation (moving earlier-plate pieces to make
  room) — that is the improve loop's job; YAGNI.
- Partial moves (relocating some last-plate pieces without dropping the
  plate) are not committed — they change nothing the user cares about
  (plate count) while churning layout.

## Failure directions

- **Pass never fires** (stragglers genuinely don't fit): costs a handful of
  FFT placements per candidate, result unchanged. Safe.
- **Winner selection changes layouts**: with the knob on, improve may return
  a lower-fitness-but-fewer-plates candidate — that is the point; plate
  count is the objective (settled design decision #4).
- **Regression risk is confined to the knob-on path**: `consolidate=false`
  must be byte-identical to today (pinned by test).

## Testing

Parametrized, atomic cases; probe-verify any hand-computed geometry before
asserting (SDD lesson):

- **Collapse:** two-plate layout whose last-plate singleton fits plate 0 ⇒
  one plate, placement legal, `plates_dropped == 1`.
- **All-or-nothing:** two last-plate pieces, only one fits earlier ⇒
  placements returned byte-identical, `plates_dropped == 0`.
- **Multi-round:** three-plate layout collapsing 3→2→1 ⇒
  `plates_dropped == 2`.
- **Fused relocation:** a fused straggler whose only legal earlier-plate
  spot nests its body over a placed raft ⇒ relocates (legality + nesting
  exercised together); its body stays disjoint from placed bodies.
- **Single-mask mode:** boundary=None collapse case.
- **Never-worse:** a last plate that cannot consolidate returns the exact
  input object state (no partial mutation).
- **Greedy tightness (converse pin):** consolidation applied to a fresh
  `pack()` output on a crafted multi-plate fixture returns it unchanged —
  pins the theorem so a future greedy change that breaks it gets noticed.
- **improve plumbing (via controllable fake):** monkeypatch the consolidate
  function; assert improve calls it once per fine candidate when the knob is
  on (never when off) and that the winner is selected plate-count-first,
  fitness-second when the fake reports different plate counts.
- **improve integration (real):** an end-to-end improve run where a
  realized-coarse candidate consolidates is timing-fragile to construct —
  cover the real path at the unit level (hand-built placements above) plus
  the plumbing test; if a deterministic fixture proves feasible during
  implementation, add it, else document why not.
- **Config/CLI:** default true; TOML off round-trip; knob-off improve run
  byte-identical to today (pinned); report line present/absent per knob and
  absent on budget-0 paths; threading spy on the improve call.

## Baseline plan (post-merge)

Re-run the 30-piece Tome set, knob on (default): target **3 plates** from
the 4-plate / 52.2 / 62.6 / 62.3 / 12.9% ADR-016 baseline. A/B with
`consolidate = false` to attribute the change. Expectation management per
the tightness theorem: success requires a realized-coarse beam candidate
whose fine slack absorbs the stragglers — if no candidate consolidates,
that is a finding about the corpus, not a bug; escalation options are
ejection chains, straggler-first orderings in the perturbation, or the α
sweep, in a future cycle.

## Open questions

None blocking. If consolidation regularly succeeds only from non-winning
beam members, consider surfacing per-candidate consolidation stats in the
improve trace later.
