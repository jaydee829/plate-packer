# Nesting-Aware Contact Scoring — Alpha-Blended Anchor Score for Raft Fusion

**Date:** 2026-08-08
**Builds on:** ADR-015 (raft-fusion packing: fused pieces may nest bodies over
each other's rafts), the contact placement heuristic (`packer.contact_map` /
`contact_first`), `edge_contact_weight` config threading.
**Status:** approved in brainstorm (user: anchor-level blend, Approach A —
shared-area term; tunable alpha).

## Problem

ADR-015 made body-over-raft nesting *legal*, but the placement heuristic never
*seeks* it. The contact attraction field is `body_occ | full_nf_occ | border` —
rafts are absent — so a fused piece gets zero score credit for tucking its body
into another piece's raft-filled concavity. The 30-piece Tome baseline showed
nesting happening only by accident (one piece landed inside a concavity because
contact happened to lead it there); plate 4 sits at 13.8% occupancy, one
consolidation away from a 3-plate solution. Greedy must be rewarded for the
placements that ADR-015 made possible.

A second, related gap found during design: the attraction field is the same for
every candidate, but a **non-fused** candidate's legal boundary is the union of
**all** fulls (`full_all_occ`) — it can never reach a fused piece's body
because the raft blocks it. A non-fused piece hugging a raft edge (a tight,
legal placement) currently scores zero contact there.

## Decision

Blend a **nesting term** into the anchor score inside `_best_spot_bounded`,
weighted by a new config knob `packing.nest_alpha` (α ∈ [0, 1], default 0.5):

```
score(anchor) = (1 − α) · contact_norm(anchor) + α · nest_norm(anchor)
```

The improve loop's Falkenauer fitness is untouched — the beam search benefits
automatically because every re-pack it evaluates uses the smarter placement.
The support-aware-off path (`_pack` / `_best_spot`, `boundary=None`) is
untouched: all changes are confined to raft-fusion mode.

### The nesting term (Approach A: shared area via a fused-full grid)

`_pack_bounded` tracks a **fourth per-plate grid**, `fused_full_occ` = union of
placed **fused fulls** (updated `|= full` only when the placed piece is fused).

For a **fused** candidate at angle θ, one extra FFT correlates its full mask
against that grid:

```
nest_raw = fftconvolve(fused_full_occ, full_rot[::-1, ::-1], "valid")
```

**Why this counts exactly the legal shared area at legal anchors:** decompose
the candidate full into body ∪ raft (disjoint; body ⊆ full by the
`rotate_pair` shared-canvas contract) and the grid into placed-bodies ∪
placed-raft pixels. Of the four overlap classes, body∩placed-body is zero at
every legal anchor (the `legal_placement_map(body_occ, body)` term guarantees
it), and the remaining three — body-over-raft, raft-over-body, raft-over-raft —
are precisely the overlaps ADR-015 permits. So `nest_raw` at a legal anchor =
plate area this placement shares with already-placed material = area saved.

For a **non-fused** candidate the term is identically zero at legal anchors
(its legality forbids overlap with *all* fulls), so the FFT is skipped and
`nest_norm = 0`. The FFT is also skipped when `fused_full_occ` has no set
pixels (first piece on a plate, or no fused pieces placed yet).

Because `fused_full_occ` is a union, doubly-fused raft area counts once — fine
for an attraction signal.

### Normalization (what makes α interpretable)

The two terms live on different scales: contact counts halo-ring pixels
(perimeter-scale), nest counts mask pixels (area-scale). Both are normalized
to ~[0, 1] before blending:

```
contact_norm = contact_raw / ring[θ].sum()     # fraction of halo touched
nest_norm    = nest_raw / full_rot[θ].sum()    # fraction of full over shared area
```

- `contact_raw` keeps its existing 2-decimal rounding (FFT-noise collapse)
  **before** division; `nest_raw` gets the same `np.round(·, 2)` treatment for
  the same reason. No re-rounding after the blend — the divisions and blend of
  already-denoised values are deterministic, and re-rounding a [0,1] blend to 2
  decimals would destroy tie-breaking granularity.
- `contact_norm` can exceed 1 only if `edge_contact_weight > 1` (allowed);
  the blend still works, α just weighs a larger contact term.
- Semantic shift, accepted: normalizing contact per-angle changes *cross-angle*
  comparison from "most halo pixels touched" to "largest fraction of halo
  touched" (ring sums differ slightly per angle from rasterization). Defensible
  either way; documented here so nobody hunts it as a bug.

### α = 0 fast path

When `nest_alpha == 0.0`, `_best_spot_bounded` uses today's raw scoring exactly
(unnormalized rounded contact counts, no nest FFT) so the legacy support-aware
scoring remains reachable and pinnable in tests. This is a *scoring* fast path
only — the attraction-field fix below applies at every α.

### Attraction-field fix (per-candidate-type)

`_best_spot_bounded` picks the contact attraction field by candidate type:

- **fused** candidate → `body_occ | full_nf_occ | border` (unchanged): its body
  can travel over rafts, so bodies and non-fused fulls are its real neighbors.
- **non-fused** candidate → `full_all_occ | border` (the fix): its legal
  boundary is every placed full, so hugging a raft edge now earns contact.

This is a correctness improvement independent of α and is not gated by it.
(Support-aware mode has no cross-version byte-identical promise; the off path
keeps its existing guarantee by being untouched.)

## Config & threading

- `PackConfig.nest_alpha: float = 0.5`, TOML `packing.nest_alpha`, validated
  `0.0 ≤ α ≤ 1.0` (ValueError otherwise), parsed alongside
  `edge_contact_weight`.
- Threaded exactly like `edge_weight`: `cli.py` (both `pack(...)` call sites
  and the `improve(...)` call) → `pack(..., nest_alpha=)` →
  `_pack_bounded` → `_best_spot_bounded`; `improve.py` grows a parallel
  `nest_alpha=` parameter passed through its coarse and fine `pack()` calls.
- `pack()` accepts `nest_alpha` unconditionally but only the bounded path uses
  it (single-mask path has no fused pieces by construction; documented in the
  docstring, not validated away).
- The blended score is what lands in `Placement.contact` (report field) — under
  α > 0 it is a [0,~1] blend rather than a pixel count. Acceptable; the field
  is informational.
- `nest_alpha` only affects `placement = "contact"`; `bottom_left` ignores
  scores entirely (existing behavior, unchanged).

## Performance

One extra FFT per rotation, fused candidates only, skipped while
`fused_full_occ` is empty. Same asymptotic cost as the existing contact FFT;
measured baseline impact expected well under 2× on scoring time, negligible
against extraction.

## What deliberately does not change

- The ADR-015 legality/collision model (4-round-reviewed): untouched. This is
  scoring-only — every placement the new score prefers was already legal.
- `rotate_pair`, cache schema, detector (ADR-014 gate), Falkenauer fitness,
  beam search, support-aware-off packing: untouched.
- Last-plate consolidation: deliberately out of scope (next cycle, informed by
  the post-scoring baseline).

## Failure directions

- **α too high:** greedy chases shared area over perimeter tightness and may
  fragment plates (poor contact → scattered placements → worse spillover).
  Bounded by re-running the Tome baseline; α is a config knob, not a constant.
- **α too low:** behavior approaches today's — nesting under-exploited; no
  correctness risk.
- **Attraction-field fix regressions:** non-fused pieces on mixed plates will
  choose different (better-credited) anchors than before; pack layouts in
  support-aware mode will shift. Expected and intended; plate count and
  occupancy are the comparison metrics, not layout identity.

## Testing

Parametrized, atomic cases (global testing preference); hand-computed
expectations verified by probe script before writing asserts (SDD lesson):

- **Nest term correctness:** hand-built grid + candidate full; FFT `nest_raw`
  at chosen anchors equals manual pixel counts.
- **Nesting is sought:** a fused candidate with a choice between an
  edge-hugging anchor (high contact, zero nest) and a nested anchor over a
  placed raft (lower contact, high nest) picks the nested anchor at α = 1 and
  suitable α = 0.5 geometry; picks the contact anchor at α = 0.
- **α = 0 fast path:** placements byte-identical to current HEAD behavior on a
  **fused-only** fixture (where the attraction field is unchanged, isolating
  the scoring fast path). Mixed fixtures can differ at α = 0 — that's the
  attraction-field fix, pinned by its own test below, not a fast-path bug.
- **Non-fused attraction fix:** a non-fused piece adjacent to a fused piece's
  raft edge earns contact there (anchor choice moves from border-hug to
  raft-hug on a crafted plate).
- **Non-fused nest term vanishes:** legality already forbids overlap; assert
  the chosen scores carry no nest contribution (and the code path skips the
  FFT — observable via placements identical whether or not the grid is empty).
- **Config:** default 0.5; TOML round-trip with a non-default value; ValueError
  on α < 0 and α > 1.
- **Threading:** improve path exercises nest_alpha (smoke: improve on a small
  fused fixture with α = 1 runs and never worsens fitness).
- Existing suite stays green; support-aware-off tests confirm the untouched
  path byte-identical.

## Baseline plan (post-merge)

Re-run the 30-piece Tome set at α = 0.5 (default): compare plate count and
per-plate occupancy against the ADR-015 baseline (4 plates,
54.5 / 66.5 / 55.2 / 13.8%). If plate 4 persists, sweep α ∈ {0.25, 0.5, 0.75, 1.0}
before reaching for consolidation (next cycle) — attribution stays clean.

## Open questions

None blocking. If normalized cross-angle comparison measurably degrades
non-nesting packs, revisit the contact normalization denominator (e.g. max
ring sum across angles) with baseline evidence.
