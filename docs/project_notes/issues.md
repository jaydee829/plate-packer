# Work Log (Issues)

This file tracks work history and ticket references.

## Templates

### YYYY-MM-DD - TICKET-ID: Brief Description
- **Status**: Completed / In Progress / Blocked
- **Description**: 1-2 line summary
- **URL**: Link to ticket or PR
- **Notes**: Any important context

## Log

### 2027-01-02 — [PR #59](https://github.com/jaydee829/plate-packer/pull/59) — Hybrid opening diversity

- Added opt-in pose deduplication and independent fixed-assignment paths from promising constructions. The parent can still transfer parts. This experiment is independent of [PR #53](https://github.com/jaydee829/plate-packer/pull/53).
- Started the six-seed Tome 30 diagnostic on fc0bad3 with four bands, 0.5 mm spacing, balancing on and mesh checkpoints off. Test seeds 8, 9 and 10 first, then check 0, 5 and 6 against the previous runs.

### 2027-01-02 — [PR #58](https://github.com/jaydee829/plate-packer/pull/58) — Two mesh checkpoints

- Added opt-in `mesh_checkpoints` to retain and retry the fewest failing pairs and the smallest summed shortfall. Both favor fewer contacts. Export rules remain unchanged.
- Replayed Tome seed 10 from the saved joint wing adjustment on plate 2. At 0.5 mm spacing, separate 55-pair audits found zero contacts for both layouts. The primary missed by 0.415 mm over two gaps. The alternate missed by 0.251 mm over five. The accepted count stayed at four plates.
- The alternate retry raised its minimum gap from 0.411 to 0.427 mm but improved total shortfall by less than 0.001 mm. Neither checkpoint reached the 0.202 mm total shortfall observed transiently in the earlier standalone fine pass.

### 2027-01-02 — [PR #57](https://github.com/jaydee829/plate-packer/pull/57) — Mesh retry blocker reporting

- Keep the reported blocker aligned with the selected poses and preserve the original pair for group diagnostics. This fixes the stale label seen on Tome seed 10 without changing the search.
- Verified the switch to a different pair, rejection of a worse retry and clearance of a real mesh contact.

### 2026-12-28 — [PR #52](https://github.com/jaydee829/plate-packer/pull/52) — Tome balanced benchmark

- With balancing and three isolated retries, seed 6 reached three verified plates in 132 minutes versus four in 189. Seeds 5, 8, 9 and 10 verified four plates. Seed 5 needed a memory-managed rerun.
- No isolated retry cleared its plate in 18 attempts. Seeds 8–10 had no matched baseline. Keep balancing opt-in.

### 2026-12-27 — [PR #52](https://github.com/jaydee829/plate-packer/pull/52) — Balanced hybrid search

- Added opt-in peak scoring, majority deferral and hardest-first refinement. One-plate searches retain their existing handoff behavior.

### 2026-12-26 — [PR #51](https://github.com/jaydee829/plate-packer/pull/51) — Retry a single stalled plate

- Isolate one unresolved plate, preserving the other mesh placements. The first 48-sweep retry on Tome seed 4 reduced plate 3 from 673 to 413 coarse cells and cleared mesh refinement without group reseating.

### 2026-12-26 — [PR #49](https://github.com/jaydee829/plate-packer/pull/49) — Automatic hybrid retries

- Added bounded group and opening retries on top of #47. Seed 1's second group cleared contact on plate 2. Seed 2's first reserve matched all 30 saved poses at sweep 76 with 1,360 overlap cells.
- These checkpoint comparisons informed the search rule. Test fresh seeds separately before estimating reliability.

### 2026-12-26 — [PR #47](https://github.com/jaydee829/plate-packer/pull/47)

Hybrid reductions now screen possible containment and use the exported mesh
for final clearance. See ADR-027.

### 2026-12-26 — [PR #46](https://github.com/jaydee829/plate-packer/pull/46)

Added a geometry-derived hybrid stopping target and retained the last
checked layout across successive reductions. See ADR-026.

### 2026-12-26 - [#31](https://github.com/jaydee829/plate-packer/issues/31): Accept UTF-8 selection lists with a BOM

- `pack --from-file` reads the same paths with or without a BOM and still
  reports missing entries without flagging valid ones.

### 2026-12-25 — [Independent hybrid budget](https://github.com/jaydee829/plate-packer/tree/feat/independent-hybrid-budget)

Tome seed 0 on 9a051bc verified four plates (10/8/9/3) after 48 evaluations
and 5,380 seconds. Halving never ran. ADR-025 separates the two deadlines.
The original seed comparison stays on 9a051bc.

### 2026-12-25 — [Default hybrid search](https://github.com/jaydee829/plate-packer/pull/43)

Integrated #32–#42, fixed pytest tool imports and enabled live halving,
iterative mesh refinement and automatic groups. See ADR-024. Baseline
and durability measurements remain separate.

### 2026-12-25 - [Automatic mesh group selection](https://github.com/jaydee829/plate-packer/tree/feat/automatic-mesh-groups)

- Both a direct sweep 41 run and a fresh replay of the winning #28
  trajectory reproduced all 30 [#41 poses](tome-iterative-poses.csv)
  at every stage, without supplying a failing pair or group IDs. Same
  seed, order, four bands and 0.5 mm spacing. All 136 finite-surface
  checks passed under raft fusion. No containment check or print export.
- The first pass left one contact on plate 2 (0, 3). Moving 0 left
  encountered 19. Following the same direction selected 21 and 23.
  The group [19, 0, 21, 23] cleared the plate after one retry. Plates
  1 and 3 needed none. The two-worker direct run took 695 s including
  preparation and audit, with other jobs sharing the machine.
- The heuristic was developed on this layout. To test local sensitivity,
  held the pair fixed, permuted IDs and shuffled pose order with NumPy
  default_rng seeds 0–19. Added independent uniform integer offsets to
  both axes of each plate 2 anchor, clipped to fit. The ordered group
  matched in 20/20 trials each at 0, ±1 and ±5 pixels, 16/20 at ±10
  and 15/20 at ±20 (0.1 mm grid). These trials tested selection only.
  Success across new search orders and jobs remains unmeasured.

To repeat the serial diagnostic with the original inputs and a new output path:

```sh
uv run --with python-fcl==0.7.0.11 python tools/audit_overlap.py --layout benchmark-4/layout.json --config benchmark-4/config.toml --trace benchmark-halving.json --footprints-dir footprints --out group-handoff-1500.json --group-handoff 1500
```

The trace supplies the winning order. All 42 scores through sweep 41
matched, ending at 1,475 coarse hits and 14,290 fine hits. The normal
pack command still uses its own initial search and preflight.

### 2026-12-25 - [Iterative mesh refinement](https://github.com/jaydee829/plate-packer/tree/feat/iterative-mesh) from 1,500 hits

Reused the [sweep 41 inputs](tome-handoff-poses.csv) from #40. This is
the first crossing at 1,475 coarse hits (14,290 fine) on one winning
order. Same 30 pieces, 9/11/10 plate split, four bands, 0.1 mm grid and
0.5 mm spacing. The [saved poses](tome-iterative-poses.csv) use zero-based
piece IDs, one-based plates and 0.1 mm row and column units.

| Stage | Plate 1 | Plate 2 | Plate 3 | Clear pairs |
| --- | ---: | ---: | ---: | ---: |
| Previous joint solver | 34/36 | 43/55 | 39/45 | 116/136 |
| Iterative solver | 36/36 | 54/55 | 45/45 | 135/136 |
| Selected group restart and iterative retry | 36/36 | 55/55 | 45/45 | 136/136 |

- Call `refine_plate(..., iterative=True)` in piece order on each plate.
  The first pass took 467 s including audit with two workers. #40 used
  three workers and 356 s. Different parallelism, concurrent tests and
  solver budgets prevent a clean speed comparison.
- The only remaining contact was the Armaros base (0) and left wing (3).
  A two-piece attempt with 0 and 19 gave poor raster scores. We chose
  a four-piece group using prior Tome experiments and tried alternative
  insertion orders. This selection was manual. No final poses were copied.
- To repeat the successful retry, prepare plate 2's automatic poses as
  four-band Geometry, with the current and configured body angles for
  piece 19 and only the current angle for all others. Call
  `reseed_group(g, poses, [19, 0, 21, 23], 4)`. The best of 22 options
  placed 19 at 112.5°. Confirmed the helper reproduced all 11 restart
  poses. Repeat iterative refinement on plate 2 (203 s plus 47 s audit,
  excluding group search). Leave plates 1 and 3 unchanged.
- Build bounds passed. Finite-surface checks use python-fcl 0.7.0.11 and
  the usual raft exception. Nonfinite triangles remain excluded. The new
  layout has not undergone containment screening or print preflight.
  No files were exported and the earlier inspection plates are unchanged.

### 2026-12-25 - [Tome handoff benchmark](https://github.com/jaydee829/plate-packer/tree/experiment/tome-handoff)

No direct handoff to the #39 joint solver reached 136/136 pairs clear.
The [measurements](tome-handoff-results.csv), [poses](tome-handoff-poses.csv)
and [failed gaps](tome-handoff-gaps.csv) cover all 30 pieces in every run.
Plate numbers start at one and piece IDs at zero. Rows and columns are
0.1 mm anchors. A zero gap denotes surface contact or intersection.

| Threshold | Sweep | Coarse hits | Fine hits | Pairs clear | Contacts | Raster seconds | Mesh and audit seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 11 | 3,667 | 40,529 | 111 | 22 | 37.8 | 410.2 |
| 2,000 | 29 | 1,981 | 19,642 | 116 | 8 | 84.3 | 361.2 |
| 1,500 | 41 | 1,475 | 14,290 | 116 | 2 | 107.2 | 355.6 |
| 1,300 | 116 | 1,299 | 11,620 | 118 | 2 | 246.3 | 320.2 |
| 1,200 | 156 | 1,200 | 10,497 | 117 | 2 | 331.5 | 345.6 |
| 1,199 | 157 | 1,199 | 10,523 | 117 | 3 | 334.6 | 395.1 |

Replayed the winning #28 order on 93d875b with seed 0, four bands,
0.5 mm spacing, support awareness and three fixed plates (9/11/10).
All scores from initialization through sweep 157 matched. Selected the
first score at or below each threshold. Both overlap counts are before
handoff, summed over pairs and bands on 0.4 and 0.1 mm grids respectively.

To repeat the mesh stage, group the saved starting poses by sweep and
plate in piece order. Use the job's full masks, origins and accepted
raft cuts with mesh_optimize.refine_plate once per group and python-fcl
0.7.0.11. Each call allows 28 iterations, ±3 mm per axis and ±5°.
Rebuild finite surfaces from the rounded poses and audit all 136 pairs
with raft fusion and the 0.5 mm target. All build bounds passed.
No moves from #38 were used. No export or containment test was needed
because every run failed spacing.

One run per threshold. Raster times exclude 100.7 s shared preparation,
order selection and checkpoint logging. Mesh wall times include parallel
plate processing and final audit. Replay overlapped the first trial and
part of the second. These timings are indicative, not isolated speed tests.

Sweep 41 merits a wider search alongside 116. It eliminated all but two
contacts 139 s earlier in raster time. At 116, plate 2 accounts for both
contacts (0–3 and 3–27) and 11 of 18 failed gaps. At 157, piece 19 still
needs 16.33° to match the #38 reference. The original solution involved
separate mesh translations, reinsertion and fine adjustments beyond a
single local solve. No production threshold was changed.

### 2026-12-25 - [#39](https://github.com/jaydee829/plate-packer/pull/39) Tome containment follow-up

Screened 10, 15 and 13 flagged pairs on plates 1–3 in both directions.
A local script recursively split triangles until each bounding box spanned
at most two cells per axis on a 0.2 mm grid. It marked those boxes and
labeled empty space using six-connected exterior reachability. We tested
every finite opposing vertex and counted hits at or below the smaller
accepted raft cut separately. Non-fusing pairs used no exemption.
A test detected an enclosed fragment and cleared space between supports.

74 of 76 directions had no surface-cell or trapped hits above that cutoff.
Only piece 16 against pieces 1 and 2 on plate 2 needed follow-up. All hits
were below 1.19 mm on support feet and stems. The main wing starts at 5 mm.
FCL confirmed contact with the neighboring raft regions (1.25 mm cuts)
and cleared body spacing. No evidence of model containment surfaced.
Open meshes can leak during flood fill, and slicer repairs may change them.

Exported three local slicer inspection copies with 9, 11 and 10 pieces.
Omitted 0, 576 and 768 nonfinite triangles. Readback matched every finite
transformed triangle exactly. Four-band verification still rejects these
layouts. Production checks remain unchanged.

### 2026-12-25 - [Temporary STL preflight and joint refinement](https://github.com/jaydee829/plate-packer/tree/feat/mesh-preflight)

The generalized solver started from #37 on plate 1 and reproduced all nine
#38 poses exactly. A separate audit cleared all 36 pairs. This tests local
repair given the earlier allocation. Automatic consolidation from scratch
on the full Tome job remains unproven.

Round-tripped [the saved 30-piece candidate](tome-three-plate-layout.csv)
through the production STL writer one plate at a time, using global band
cuts, 0.1 mm cells, four bands and 0.5 mm spacing. [Results](tome-print-preflight.json)
use zero-based job IDs and one-based plate numbers. All finite geometry
passed build bounds and all shadows passed. No print files were retained.

| Plate | Surface pairs passing | Failed edge checks | Nonfinite triangles | Possible containment pairs | First failed band |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 36/36 | 6 | 0 | 10 | 1 |
| 2 | 55/55 | 7 | 576 | 15 | 2 |
| 3 | 45/45 | 7 | 768 | 13 | 1 |

The six plate 1 edge failures also occur in the source meshes. The writer
preserved nonfinite triangles from pieces 9, 13 and 27. Surface distances
exclude those triangles. Component bounds flag 38 pairs for investigation
without proving enclosure. Each band check stops at its first failure.
The candidate fails preflight. No source repairs or slicer tests were performed.

To repeat on the saved job, add `--print-check` to the #38 replay below.

### 2026-12-25 - [Plate 1 fine adjustments](https://github.com/jaydee829/plate-packer/tree/experiment/tome-plate-one) complete the Tome mesh-spacing experiment

Replayed the [combined moves](tome-three-plate-moves.json) from the #32
diagnostic poses. The [complete layout](tome-three-plate-layout.csv)
lists all 30 pieces by zero-based job ID, one-based plate, and absolute
grid anchor. Plates 2 and 3 match #37 exactly. All 136 same-plate pairs
met the 0.5 mm surface-spacing target under the existing raft fusion rules.

| Plate | Pieces | Pairs passing | Four-band pair-pixel hits | Nearest XY edge (mm) | Highest Z (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 36/36 | 1,543 | 0.300 | 143.499 |
| 2 | 11 | 55/55 | 748 | 0.345 | 147.336 |
| 3 | 10 | 45/45 | 2,540 | 0.371 | 96.333 |

Plate 1 started with 7,753 hits and contacts 10–22 and 18–26.
The local solver adjusted all nine poses together using #37's nearest
surface constraints and successive linear programs. The search allowed
±3 mm per axis and ±5° per piece. Iteration 24 reached a predicted
minimum gap of 0.556 mm. After rounding motion to the 0.1 mm grid and
angular changes to 0.01°, no further one-pixel repair was needed.
Eight pieces moved. The Armaros right wing reached the +5° limit.

Verified each grid footprint and independently checked finite transformed
vertices against the 197 × 122 × 245 mm build volume. The CSV rounds
sub-micrometre negative Z noise to zero. The audit excluded 1,344
nonfinite triangles from pieces 9, 13 and 27. Surface checks cannot
exclude full containment. The four-band validator still sees 4,831
hits, so this remains a diagnostic result. No print files were exported.

To repeat the audit with the saved Tome job, append
`--verify-chain docs/project_notes/tome-three-plate-moves.json --allow-fine-angles`
to the #32 command after `--mesh-step-px 10 5 2`. The solver ran locally.
Production packing and validation are unchanged.

### 2026-12-25 - [Fine angular adjustments](https://github.com/jaydee829/plate-packer/tree/experiment/tome-fine-angles) on Tome plate 3

Started from #36 with the 30-piece Tome job, 0.1 mm grid, 0.5 mm spacing
and four bands. The search ran locally. The [saved moves](tome-fine-moves.json)
include plate 2 from #34 and nine plate 3 placements. To replay, append
`--verify-chain docs/project_notes/tome-fine-moves.json --allow-fine-angles`
to the #32 audit after mesh steps. The opt-in flag rebuilds extra rotations
from the original footprint and mesh. Default angle validation is unchanged.

| Measure | After #36 | Fine adjustments |
| --- | ---: | ---: |
| Plate 3 pairs meeting surface spacing | 44/45 | 45/45 |
| Plate 3 fine pair-band hits | 4,558 | 2,540 |
| All plates' fine pair-band hits | 13,059 | 11,041 |
| Known mesh contacts | 3 | 2 |

Replayed from the #32 poses and checked all 100 pairs on plates 2 and 3
against source surfaces. Plate 1 was unchanged and still has contacts
10–22 and 18–26. These diagnostics skip nonfinite faces, apply existing
raft fusion rules and cannot exclude full containment. No export.

#### Does pixel count identify promising angles?

The [441 measured combinations](tome-fine-grid.csv) vary the angles of
24 and 29 independently by ±5° in 0.5° steps around #36. Kept the other
eight residents fixed. Adjusted each anchor to preserve its bounding-box
center as closely as the grid and borders allow. Scored shared pixels
for each pair in each band and summed them across plate 3. Used FCL
for the affected pairs and carried forward unchanged pairs from #36.

- No combination cleared 24 and 29. Only five avoided adding a violation.
  Their ranks by ascending pixel count were 3, 4, 7, 8 and 220. The best
  pixel count (4,468) left just 0.212 mm between 8 and 29. Spearman rank
  correlation with violation count was 0.187.
- In a retrospective comparison, rank the 121 combinations spaced 1°
  apart by pixels, retain three, then include the 0.5° neighbors along
  either or both axes. The union had 21 poses and recovered four of the
  five. A simple ±1° window around the initial pose recovered the same
  four in 25 poses. These are candidate counts, not runtime measurements.
  Keep diverse angle regions and use mesh clearance to choose among them.

#### Coordinated search

Used nearest surface points to estimate how translation and rotation
change each gap. For an intersection, temporarily separated the pair
along its center line to get a direction. Solved successive linear
programs with SciPy HiGHS to minimize the worst predicted shortfall from
0.555 mm, retaining the last five sets of constraints. Limited changes
to ±3 mm per axis and ±5° per piece around the starting poses. The extra
0.055 mm was a search buffer for rounding.

Rounded angular changes to 0.01° and positions to 0.1 mm. A one-pixel
joint refinement restored three of four shortfalls on iteration 8.
Finally searched the Armaros tail (6) in 0.05° steps and Decataurs base
(8) in 0.1° steps with local translations. Their selected angles were
76.754809° and 69.8°. The largest change on plate 3 was +3.71° on
Decataurs' right wing (11). The final audit used the rounded placements.

### 2026-12-25 - [Joint pose experiment](https://github.com/jaydee829/plate-packer/tree/experiment/tome-joint-poses) on Tome plate 3

Starting with #34 and #35, kept plates 1 and 2 fixed. On the 0.1 mm grid
at 0.5 mm spacing, moving Muzulk's pose 2 base (24) by +1.9 mm X and
+0.2 mm Y and Vanguard (29) by −0.3 mm Y improved the remaining contact.
Both retained their initial angles. Add
`--verify-chain docs/project_notes/tome-joint-moves.json` to the #32
audit after mesh steps to replay both plates' moves.

| Measure | After #34 | Joint poses |
| --- | ---: | ---: |
| Plate 3 pairs passing surface spacing | 44/45 | 44/45 |
| Minimum relative motion to separate 24 and 29 | 3.158 mm | 1.803 mm |
| Minimum relative motion to reach 0.5 mm | 3.650 mm | 2.506 mm |
| Plate 3 fine pair-band hits | 5,782 | 4,558 |
| All three plates' fine pair-band hits | 14,283 | 13,059 |

Relative motion ignores other residents. Rechecked all 45 pairs from
the STLs and scanned a 3.5 mm disk around the new contact. The shortest
escape moves Vanguard by −1.2 mm X and −2.2 mm Y into pieces 11 and 12.
Appending `--reinsert-pair 12 11 29 -22 -12` tried 23,842,944 base
anchors across the three plates with the wing absent. FCL rejected
all 218 survivors for Tamareth's base (12).

The local search used two passes. The [section results](tome-joint-rotations.csv)
and [replay](tome-joint-moves.json) capture the experiment. Production
packing is unchanged.

- Ranked all 12 × 12 configured rotation pairs by coordinate descent
  over ten pieces with three starts. Sampled 23 horizontal mesh sections
  between 0.33 and 75.5 mm, omitting low sections for fused pairs.
  The section score sums pixels of one contour inside a five-pixel
  dilation of the other, across pairs and sections. Lower is better.
  Searched ±112 pixels per axis around center-adjusted endpoint anchors
  and ±45 for neighbors, clipped to legal anchors. The two leading
  layouts cleared 24 against 29 but failed five and nine spacing checks
  respectively in FCL. For 12 promising angle pairs also varied rotations
  of 8, 11, 12 (upper neighbors, up to 100 pixels for 11), then separately
  6, 9, 14, 25 (right neighbors, up to 75 pixels). Neither lowered the
  leading score. Section scores are heuristic and cannot certify spacing.
- Fixed the eight neighbors and screened poses against them without the
  other endpoint. Tested base rows 754–762 and columns 397–570 at
  90°, 101.381463°, 112.5° and 119.25796°. Tested Vanguard rows 0–75
  and columns 310–445 at 62.611541°, 67.5° and 79.746787°. FCL retained
  1,379 base poses and 23 Vanguard poses, the latter all at 67.5°.
  For each angle pair, used a Euclidean distance transform to query
  relative translations in order of increasing distance from the
  reachable set until FCL reported the requested gap. This ranks
  near misses without treating them as seats.

Three contacts remain. Surface checks use the existing raft fusion rules,
exclude nonfinite faces and cannot detect full containment. No export.

### 2026-12-25 - [Paired mesh reinsertion](https://github.com/jaydee829/plate-packer/tree/feat/mesh-pair-search) on Tome plate 3

Replayed the plate 2 solution from #34. On plate 3, moving the Vanguard
body (29) by −36 rows and −6 columns clears Muzulk's pose 2 base (24).
That requires removing Decataurs' right wing (11) and Tamareth's pose 2
base (12). To reproduce, append these flags to the #32 audit command
after the mesh steps.

```
--verify-chain docs/project_notes/tome-plate-2-moves.json --reinsert-pair 12 11 29 -36 -6
```

The first two IDs are ordered by the caller. Try the tighter piece first.
The search removes both blockers while testing seats against fixed residents.
It stops at an empty seat list. Otherwise it returns the first compatible
pair, checking relative motion on a shared plate. The CLI audits all pairs
on the affected plates. A successful local match can leave unrelated conflicts.

At 0.5 mm spacing and 0.1 mm resolution, the eight configured angles for
piece 12 gave 23,842,944 in-bounds anchors across three plates. The vertex
screen retained 209, all on plate 3. FCL rejected all 209 even without
piece 11. This avoided a full wing search.

Two additional local experiments used the same layout and spacing.

- Moving either endpoint alone on plate 3 over its 12 configured angles
  yielded no seat. FCL rejected 1,158 screened survivors for piece 24 and
  3,088 for piece 29.
- At the original rotation, 760 in-bounds shifts of 29 within 5 mm cleared
  24. Of these, 400 also cleared the fixed residents after removing 11
  and 12. The other 360 hit Decataurs' pose 1 base (8). For the 400 shifts,
  screened all eight rotations of 12 against fixed residents and 29.
  No base seats were possible on plates 1 or 2, whose residents were
  unchanged. Plate 3 yielded 15,302 candidate combinations representing
  298 distinct relative translations grouped by angle. FCL rejected all
  298 against 29 alone (4 at 67.5°, 282 at 22.5°, 12 at 45°).

Three surface contacts remain overall. The sweep leaves open moving 8,
rotating 29 while ejecting neighbors, and moving both contact endpoints.
As in #34, surface checks skip nonfinite faces, apply the existing raft
fusion rules and cannot detect full containment. No plates were exported.

### 2026-12-25 - [PR #34](https://github.com/jaydee829/plate-packer/pull/34) Armaros base reinsertion

Started from the saved #32 final diagnostic poses. Moved the Armaros
left wing (3) by −20 rows as checked in #33. Held all other residents
fixed, removed the Armaros base (0), and tried its ten configured angles
on each plate at 0.1 mm resolution with 0.5 mm spacing.

| Plate | In-bounds anchors | Sent to FCL | Direct seats | Single additional blocker found by FCL |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7,016,954 | 0 | 0 | 0 |
| 2 | 7,016,954 | 6,115 | 0 | 52 |
| 3 | 7,016,954 | 0 | 0 | 0 |

Screened for surface vertices closer than spacing. The sampled slabs
start at 0, 0.5, 1, 10, 20 and 30 mm. For this job a match implies at
most 0.3 mm on each horizontal axis including rounding and less than
0.25 mm vertically. That bounds the 3D distance below 0.493 mm.
A missed match leaves the anchor for native mesh tests. The Armaros
base uses full surfaces, including rafts, against every resident.

Of the anchors that survived, 51 at 49.023352° and one at 45° conflicted
only with Vulduk's left wing (19). These are a shortlist for a second
ejection. The screen can exclude additional single-blocker poses because
it assumes fixed residents.

The local follow-up removed 19 temporarily and searched its ten
rotations. It screened 18,817,614 wing anchors using surface vertices.
No anchor survived on plate 3. FCL ruled out all 39 survivors on plate 1.
For plate 2, screened the wing against the 52 base poses using relative
translations and against fixed neighbors using additional points sampled
on seven horizontal mesh sections. FCL then evaluated surviving wing
anchors against fixed residents and compatible translations of the base.
The second-hop search was a local experiment. The committed audit
replays the selected moves and checks every pair on the affected plate.

At 112.5°, 33 wing positions passed with all 52 base poses, giving
1,716 combinations at that angle. Rebuilt the following interior choice
from source STLs. Anchors are absolute row and column in 0.1 mm pixels.

| Piece | Part | Row | Column | Angle |
| --- | --- | ---: | ---: | ---: |
| 3 | Armaros left wing | 376 | 1124 | 0° |
| 0 | Armaros base | 5 | 947 | 49.023352° |
| 19 | Vulduk left wing | 143 | 656 | 112.5° |

All 55 plate-2 pairs exceeded 0.5 mm surface spacing under the existing
raft rules. As in #32, nonfinite faces were excluded. These checks
cannot exclude full containment. Plate 2 still has 748 fine pair-band
hits, down from 2,982. Across three plates, 14,283 fine hits and
three surface contacts remain (10 with 22, 18 with 26, 24 with 29).
The layout is still invalid.

To verify the [chain](tome-plate-2-moves.json), append
`--verify-chain docs/project_notes/tome-plate-2-moves.json` to the
#32 command. Use the original inputs and a fresh report path.
Repeat the direct test by adding `--reinsert 0 3 -20 0` to the #32
command. Native tests use temporary python-fcl 0.7.0.11 locally.
No plates were exported.

### 2026-12-25 - [PR #33](https://github.com/jaydee829/plate-packer/pull/33) Contact separation and ejection candidates

Starting at the final #32 poses, enumerated all 2,821 relative XY offsets
on the 0.1 mm grid within 3 mm. Extended the two pairs still below
spacing to 5 mm (7,845 offsets). Angles and plate assignments stayed
fixed. The first two distances below ignore borders and other pieces.
They measure the shortest shifts on this grid for a positive surface
gap and for the required 0.5 mm gap, respectively. They give no
continuous 3D penetration depth or guarantee against containment.

| Plate | Piece IDs | Break contact | Meet spacing | Radius | Shortest move among those with fewest blockers |
| --- | --- | ---: | ---: | ---: | --- |
| 2 | 3, 27 | 1.50 mm | 2.00 mm | 3 mm | 3 moves by (0, −2.0) mm, blocked by 0 |
| 2 | 0, 19 | 1.63 mm | 2.12 mm | 3 mm | 0 moves by (+2.1, +0.3) mm, blocked by 3 and 23 |
| 1 | 10, 22 | 2.43 mm | 2.96 mm | 3 mm | 22 moves by (−2.9, −0.6) mm, blocked by 4, 5 and 15 |
| 1 | 18, 26 | 2.69 mm | 3.24 mm | 5 mm | Neither piece can clear alone inside the margins |
| 3 | 24, 29 | 3.16 mm | 3.65 mm | 5 mm | 29 moves by (−0.6, −3.6) mm, blocked by 11 and 12 |

Vectors are (X, Y) in the export frame. For the closest pair, a fresh
mesh audit placed the Armaros left wing (3) 20 rows lower in index.
It cleared nine of its ten neighbors by more than 0.5 mm. Only the
Armaros base (0) touched it. Removing the base also removes the
contact with Vulduk's left wing (19). This identifies an ejection
candidate. A new seat for the base remains unproven.

For a follow-up check, retained every border-feasible offset that
cleared 3 from 27 (181 choices) and 0 from 19 (156 choices) within
3 mm each. Subtracted the wing offset from the base offset for all
28,236 combinations and queried the 846 distinct relative translations
with FCL. Every combination left 0 touching 3. Every base move also
violated spacing with the stationary Kabeiroth tail (23). The alternative
of shifting 19 by (−2.2, 0) mm would require moving 1 and 20.

To reproduce the scan, append `--escape-radius-px 30` to the #32 command.
Use 50 for the larger disk. The local run reused the last saved poses
and scanned only pairs (18, 26) and (24, 29) at radius 50. The CLI
reports the shortest suggestion per blocker set. The cross-product
check used all offsets before that reduction. No plates were exported.

### 2026-12-24 - [PR #32](https://github.com/jaydee829/plate-packer/pull/32) FCL-guided refinement

Started from the saved #29 sweep-157 poses before #30 displacement.
The 30-piece Tome job used four height bands, 0.1 mm fine pixels and
0.5 mm requested spacing. Screened all 136 same-plate pairs per step,
including pairs with no initial raster overlap. Held plate membership
and angles fixed. The three plates still fail both mesh and raster checks.

| Step per axis | Moved this pass | Contacting pairs | Pairs below 0.5 mm including contacts | Fine pair-band hits | Solver time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 13 | 17 | 10,523 | — |
| 1.0 mm | 10 | 5 | 13 | 14,972 | 106 s |
| 0.5 mm | 9 | 5 | 6 | 16,551 | 89 s |
| 0.2 mm | 1 | 5 | 5 | 16,517 | 76 s |

Times include reading meshes and constructing FCL tables, excluding
trace replay. Rebuilt transforms at the start of each smaller pass and
checked the preceding pass's violating pairs and distances within 0.0001 mm.
The nonfinite face filter also excluded 576 faces on the Tamareth pose 2
body in addition to the exclusions in #30.

A fresh #30 mesh audit of the 17 original violations plus all final
fine-grid conflicts (29 distinct pairs) confirmed the same five contacts.
Five pairs still touch or intersect. Their zero distances give no
information about penetration depth.

| Plate | Piece IDs | Parts |
| --- | --- | --- |
| 1 | 10, 22 | Decataurs left wing and Kabeiroth body |
| 1 | 18, 26 | Vulduk body and Muzulk pose 3 base |
| 2 | 0, 19 | Armaros base and Vulduk left wing |
| 2 | 3, 27 | Armaros left wing and Muzulk pose 3 body |
| 3 | 24, 29 | Muzulk pose 2 base and Outworld Vanguard body |

To repeat from the #29 trace, use the local inputs and choose a new output file.

```text
uv run --with python-fcl==0.7.0.11 python tools/audit_overlap.py --config benchmark-4/config.toml --layout benchmark-4/layout.json --footprints-dir footprints --trace benchmark-halving.json --out benchmark-guided.json --mesh-step-px 10 5 2
```

### 2026-12-22 - [PR #30](https://github.com/jaydee829/plate-packer/pull/30) Joint displacement and mesh bounds

The local Tome replay matched all 158 scores from #29 through sweep 157
(1,199 coarse hits). We kept the same three plates, angles, four bands
and 0.5 mm requested spacing. Each round allowed up to 3 mm of translation
per axis. We checked the rounded poses on the 0.1 mm grid.

| Plate | Initial fine hits | Final fine hits | Initial pairs | Final pairs |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4,423 | 4,423 | 7 | 7 |
| 2 | 2,347 | 2,325 | 11 | 12 |
| 3 | 3,753 | 3,578 | 7 | 8 |
| Total | 10,523 | 10,326 | 25 | 27 |

Round one moved 19 pieces and reduced the summed pair-band overlap by
1.87%. Rounds 2 through 12 found no further improvement. The three-plate
state still fails validation. We exported no plates.

At the initial poses, triangle bounds alone established a gap greater
than 0.5 mm between Armaros base and Kabeiroth pose 2 tail (IDs 0 and 23,
two fine hits). The other 24 pairs and all 27 final pairs were inconclusive.
The audit excluded 576 nonfinite faces from the Muzulk pose 3 body and
192 from the Decataurs pose 1 body, matching the raster input filter.

We then measured surface separation with python-fcl 0.7.0.11 through
trimesh. All 10 mesh tests passed with the native backend. We checked
the same 28 pairs before and after displacement, taking the union of
the two fine-grid conflict lists. This also covers every initial coarse
hit, including seven hits for pair 8 and 29 with no initial fine overlap.

| Minimum surface gap | Initial pairs | Final pairs | Initial coarse hits | Initial fine hits | Final fine hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contact or intersection | 13 | 8 | 877 | 8,513 | 6,293 |
| Positive but below 0.5 mm | 4 | 10 | 94 | 579 | 2,677 |
| Greater than 0.5 mm | 11 | 10 | 228 | 1,431 | 1,356 |

Each hit is assigned by its pair's minimum gap, which can occur elsewhere
on the mesh. Individual pixels do not measure penetration. Five contacts
opened gaps of 0.119 to 0.332 mm. All 17 initial spacing violations
remained, and the Armaros base and left wing fell to 0.087 mm separation.
All three plates still had contact. A lower raster score alone did not
predict fewer spacing violations in this trial.

[Pair measurements](tome-mesh-gaps.csv) use the zero-based IDs from #29.
Gaps above 0.5 mm are reported as a lower bound. Fused pairs exclude
raft faces per the cached body cut. The audit checks retained surfaces,
cannot rule out full containment and does not certify untested pairs.

To repeat the flagged-pair measurements, run the #29 audit command with
`uv run --with python-fcl==0.7.0.11 python` in place of `uv run python`
and append `--displace-rounds 12 --mesh-audit` with a separate output
path. The CLI measures each state's flagged pairs. For this comparison
we also called `audit_pairs` for IDs (2, 16), (8, 9) and (8, 29) before
movement and (14, 29) afterward. Each extra check cleared 0.5 mm.

### 2026-12-22 - [PR #29](https://github.com/jaydee829/plate-packer/pull/29) Residual overlap at sweep 157

Replayed #28 with 0.5 mm requested spacing. All 158 scalar scores from
initial construction through sweep 157 matched. The historical trace
lacks poses and resolution fields, so the check establishes repeatability
of the scores. The original config supplies the grid sizes.

| Plate | Pieces | Coarse hits | Coarse hits with fine overlap | Fine hits | Conflicting pairs on fine grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 494 | 458 | 4,423 | 7 |
| 2 | 11 | 313 | 264 | 2,347 | 11 |
| 3 | 10 | 392 | 353 | 3,753 | 7 |
| Total | 30 | 1,199 | 1,075 | 10,523 | 25 |

Each hit is a pixel counted separately for a pair and height band.
At 0.4 mm the summed projected overlap is 191.84 mm². At 0.1 mm
it is 105.23 mm², including 76.69 mm² below 36.83 mm and 28.54 mm²
in the next band. The upper two bands are clear. These totals can count
the same XY area repeatedly. They do not measure intersection volume.

![Four-band residuals by plate and piece pair](tome-overlap-audit.svg)

The 12 marked edges share no endpoints, so at least 12 pieces must
change pose to resolve this four-band layout. A matching upper bound
on the minimum vertex cover is given by piece IDs 17, 18, 22 on plate 1,
0, 1, 3, 19, 21 on plate 2 and 6, 9, 11, 29 on plate 3.
Covering all current conflicts does not guarantee a feasible relocation.
Of the 25 affected pieces only Kabeiroth pose 2 tail could clear all
its own conflicts with an independent shift (0.1 mm) in a ±3 mm
window on both axes at fixed angle.

On identical fine-grid poses, 16 bands left 23 conflicting pairs.
At 16 bands with XY and Z clearance removed for diagnosis, 17 pairs
still overlapped. The largest contributions were Decataurs right wing
against Outworld Vanguard body and Vulduk body against Muzulk pose 3
base. Slab projections remain conservative. This is not a mesh
intersection test or a recommendation to print without clearance.

Reproduce from the local Tome inputs and #28 trace. Only aggregate
diagnostics are saved, with one-based plate and band numbers and
zero-based piece IDs. At 16 bands, groups of four map to the original
bands from lowest to highest.

```text
uv run python tools/audit_overlap.py --config benchmark-4/config.toml --layout benchmark-4/layout.json --footprints-dir footprints --trace benchmark-halving.json --out benchmark-overlap-clearance.json
```

### 2026-12-22 - Open investigation: Does halving prune promising orders too early?

Compare the [#28](https://github.com/jaydee829/plate-packer/pull/28)
best-overlap rule with recent improvement rate and geometric diversity,
alone and together. Test whether reversed starters with matching traces
actually reach equivalent layouts before deduplicating. At equal compute
across multiple seeds, continue a sample of discarded orders to measure
late improvements, missed fits and redundant work. Track verified fits,
best overlap and elapsed time. This is pending the residual overlap audit.

### 2026-12-22 - [PR #28](https://github.com/jaydee829/plate-packer/pull/28) Successive halving on Tome

On three plates at requested 0.5 mm, four height bands and seed 0,
the Vulduk pose 2 base followed by Tamareth pose 2 wing 1 reached
1,199 overlapping pixels at sweep 157. No improvement through 384.
No start was feasible. The verified four-plate layout remains 11/8/9/2.

| Cumulative sweeps | Orders | Alternative second pieces | Best overlap |
| ---: | ---: | ---: | ---: |
| 6 | 60 | 30 | 3,016 |
| 12 | 30 | 16 | 2,758 |
| 24 | 15 | 11 | 2,500 |
| 48 | 8 | 7 | 1,398 |
| 96 | 4 | 4 | 1,345 |
| 192 | 2 | 2 | 1,199 |
| 384 | 1 | 1 | 1,199 |

All 30 original six-sweep histories matched #27. Changing the second
piece improved 17 of 30 starts at that budget. By sweep 120, the winning
order reached 1,299 versus 2,660 for the best of four extended #27
orders. The candidate sets and total budgets differ. One seed cannot
separate the effect of halving from that of second-piece diversity.
Outworld Vanguard body then Armaros sword and the reverse order gave
identical overlap histories through 96 sweeps. Both used search budget.

![Tome comparison of second-piece choices](tome-second-piece.svg)

Add `--plates 3 --spacing-mm 0.5 --halving 6` to the #22 probe command.
The local `benchmark-halving.json` took 1,631 seconds and recorded
1,488 sweeps across the 60 starts. Overlap sums pairwise intersections
in 0.4 mm pixels across all four bands. Only zero followed by replay
on both grids qualifies as a solution.

### 2026-12-22 - [PR #27](https://github.com/jaydee829/plate-packer/pull/27) Starting piece on three fixed plates

Moved each of the 30 Tome pieces to the front, preserving the relative
difficulty order of the rest. Used four bands, 0.5 mm requested spacing,
a 0.4 mm search grid, seed 0 and no inherited poses. The best overlap
through 12 rounds ranged from 3,177 to 7,839 (median 5,361.5). No
starter fit. Totals count pixel intersections per pair and band for
all 30 pieces. Earlier repairs attempted only one overflow piece at a time.

![All 30 starting pieces, initial and best overlap](tome-first-piece.svg)

Extended the default, the lowest initial overlap and the two extremes
at round 12. All four reproduced their first 12 rounds exactly.

| First piece | Initial | Best through 12 | Best through 120 |
| --- | ---: | ---: | ---: |
| Kabeiroth pose 2 body (default) | 8,796 | 5,772 | 4,633 |
| Armaros base | 11,168 | 7,839 | 4,341 |
| Muzulk pose 3 body with rock | 6,397 | 4,570 | 2,660 |
| Muzulk pose 2 body | 8,837 | 3,177 | 2,837 |

Append `--spacing-mm 0.5 --plates 3 --fixed-sweeps 12` to the #22
command. For the extension replace `--fixed-sweeps 12` with
`--fixed-sweeps 120 --first 25 --first 22 --first 0 --first 27`.
Local outputs were `benchmark-fixed-starters.json` (579 s) and
`benchmark-fixed-long.json` (435 s). This single seed establishes
neither a universal starter rule nor three-plate infeasibility.

### 2026-12-21 - [PR #26](https://github.com/jaydee829/plate-packer/pull/26) Half-millimeter spacing on Tome

Using the 30 pieces and four bands from #22, added `--spacing-mm 0.5`
to the #24 and #25 commands. At 0.1 mm per cell this pads each XY mask
by three cells (0.6 mm combined nominal padding). Band assignment pads
Z by 0.25 mm per side. Permitted raft fusion still applies. Kept the
original 1 mm candidate angles and top-left raster anchors for repair.
Changing the mask padding can shift the physical pose slightly.

The minimum mandatory material used 61.7%, 50.0%, 13.8% and 1.8% of
three plates by band, lowest first. The lowest band used 78.8% even
when summing its full shadows at the saved angles. These are area
checks only. Neither the right wing nor the tail had any legal pose in
either lower band with 28 fixed residents on the first three plates.

| First insertion | Penalties | Translation 1 mm | Translation 0.5 mm | With rotation 1 mm | With rotation 0.5 mm |
| --- | --- | ---: | ---: | ---: | ---: |
| Right wing | Adaptive | 414 | 734 | 481 | 731 |
| Right wing | Fixed | 1,788 | 1,245 | 1,831 | 1,245 |
| Tail | Adaptive | 1,793 | 1,475 | 1,793 | 1,205 |
| Tail | Fixed | 1,783 | 1,112 | 1,783 | 1,112 |

Values are minimum summed pair and band pixel overlap on the 0.4 mm
grid. Zero is required for a fit. All eight repairs kept 11/8/9/2
on fine replay. Each used seed 0 and 360 moves. Smaller masks changed
the search trajectory, so one seed cannot establish a general effect.

For eight independent greedy starts use the #22 command with
`--spacing-mm 0.5 --fresh`. Recompute angle candidates and try area
and difficulty order, contact and bottom-left placement, each with
and without promoting the two overflow pieces. All eight used four
plates with five or six pieces on plate 4. These starts exclude the
iterated order search. No production setting changed.

Local traces are `benchmark-half-joint.json` (648 s),
`benchmark-half-rotation.json` (664 s) and `benchmark-half-fresh.json`
(288 s). The replay checks apply only at the tested spacing.

### 2026-12-21 - [PR #25](https://github.com/jaydee829/plate-packer/pull/25) Rotation during pair relocation

Repeated the #24 Tome comparison with `--feedback-steps 360 --joint --joint-rotate`.
Used the same 30 pieces, four bands, seed 0 and 0.4 mm search grid.
All four runs retained 11/8/9/2 on 0.1 mm replay. None moved the first
overflow piece off the last plate. The local `benchmark-band-rotation.json`
contains all four traces (614 s total).

| First piece | Penalties | Best overlap, translation only (#24) | Best overlap with rotation | Accepted / attempted pair moves | Accepted moves with rotation |
| --- | --- | ---: | ---: | ---: | ---: |
| Right wing | Adaptive | 414 | 481 | 11 / 21 | 3 |
| Right wing | Fixed | 1,788 | 1,831 | 2 / 25 | 1 |
| Tail | Adaptive | 1,793 | 1,793 | 4 / 30 | 1 |
| Tail | Fixed | 1,783 | 1,783 | 0 / 28 | 0 |

Overlap counts unweighted pixel intersections summed over pairs and bands.
All five accepted moves involving rotation turned one piece while translating
the other. No accepted move turned both. A synthetic two-band case required
both to turn and passed replay. This single seed gave no evidence for
enabling rotation by default.

### 2026-12-21 - [PR #24](https://github.com/jaydee829/plate-packer/pull/24) Simultaneous pair relocation

Repeated the #23 comparison with `--feedback-steps 360 --joint` on the
same 30-piece Tome job. Compared with the saved #23 single-piece runs.
All four retained 11/8/9/2 after four-band replay at 0.1 mm. No run
cleared even the first overflow piece. The local
`benchmark-band-joint.json` contains the four traces (775 s total).

| First piece | Penalties | Best single overlap | Best joint overlap | Accepted / attempted pair moves |
| --- | --- | ---: | ---: | ---: |
| Right wing | Adaptive | 723 | 414 | 10 / 19 |
| Right wing | Fixed | 2,026 | 1,788 | 9 / 26 |
| Tail | Adaptive | 1,793 | 1,793 | 3 / 30 |
| Tail | Fixed | 1,800 | 1,783 | 0 / 28 |

Overlap uses the unweighted pixel count defined below. The best wing
state still had 22 pair and band conflicts, with 312, 42, 60 and 0
overlapping pixels from lowest to highest band. A pair move can improve
the weighted score while leaving an invalid intermediate layout. Seed
0 alone cannot establish a general effect. Attempts consume budget and
random draws even if rejected, explaining how the fixed tail run could
change without accepting a pair.

### 2026-12-21 - [PR #23](https://github.com/jaydee829/plate-packer/pull/23) Iterative band feedback

Ran the #22 Tome command below with `--feedback-steps 360` and a fresh
output file. All four runs retained the original 11/8/9/2 layout on
0.1 mm replay. Each exhausted the move budget on its first insertion.
No candidate cleared the first three plates of collisions.

| First insertion | Weights | Best overlap by band, low to high | Total | Move | Pair and band conflicts |
| --- | --- | --- | ---: | ---: | ---: |
| Right wing | Fixed | 723, 534, 662, 107 | 2,026 | 285 | 26 |
| Right wing | Adaptive | 416, 93, 214, 0 | 723 | 316 | 19 |
| Tail | Fixed | 849, 951, 0, 0 | 1,800 | 140 | 19 |
| Tail | Adaptive | 874, 919, 0, 0 | 1,793 | 128 | 21 |

Best means the minimum unweighted sum of 0.4 mm pixel intersections
over piece pairs and bands, counting coincident conflicts separately.
These temporary states are invalid. Each began with seed 0, but moves
can change subsequent random draws. One seed cannot establish a general
advantage. In a 180-move wing-first pilot at b8c3303, increasing every
penalty without a cap gave 7,541 versus 2,171 fixed.

The full comparison took 814 seconds including preparation. The local
`benchmark-band-feedback-solo.json` stores all four traces. Its adaptive
wing trace exactly matched the checkpoint from an earlier interrupted run.
Running the full suite and Tome probe together exhausted available
memory during FFT allocation. Both completed separately. The feedback
tests use synthetic plates of at most three pixels and no Tome meshes.

### 2026-12-24 - [PR #23](https://github.com/jaydee829/plate-packer/pull/23) Feedback review

Reproduced a false tie above 2²⁴ and widened band cost accumulation.
Tested a fused move against a hard plate margin and documented how
the shuffled plate order affects single-seed comparisons.

### 2026-12-21 - [PR #22](https://github.com/jaydee829/plate-packer/pull/22) Independent height bands on the 30-piece Tome set

Replayed the four-band baseline from #18 on 0abd19c with 28 fixed
residents on plates 1–3. Each overflow piece had zero legal poses
with all four bands enforced together. Neither the Armaros right wing nor its tail
had a legal pose even when checking only the bottom band. Checking
only the second band also blocked both. A repair must open space in
both bands at the same pose for each new piece.

| Height (mm) | Active pieces | Mandatory area / three plates | Area lower bound (plates) | Best independent plate loads | Legal wing poses | Legal tail poses |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 0–36.83 | 30 | 65.42% | 2 | 7, 8, 11, 4 | 0 | 0 |
| 36.83–73.67 | 30 | 52.87% | 2 | 10, 11, 9 | 0 | 0 |
| 73.67–110.50 | 15 | 14.95% | 1 | 15 | 4,123,464 | 10,371,629 |
| Above 110.50 | 5 | 2.00% | 1 | 5 | 16,264,792 | 21,407,484 |

Pose counts enumerate plate, candidate angle and 0.1 mm anchor with
full boundary checks, inserting each piece separately. The tail has
no material in the top band. Area sums the minimum over angles for
each piece after excluding fusible raft pixels. Each plate has
2,403,400 usable pixels. The largest mandatory footprints at zero
degrees in the lowest band were the Vulduk pose 2 base, Armaros base
and Kabeiroth pose 2 body. In band 2 the largest were Kabeiroth and
Vulduk pose 2 bodies, the two residents whose removal allowed wing
insertion in #19.

Each row used 12 greedy trials at 0.4 mm with alternating bottom-left
and contact scoring, then a 0.1 mm replay. Orders used solid area,
full band area and eight seeded perturbations of full band area.
Ties on plate count favor fewer pieces and then less area on the
last plate. Only active pieces enter each search. The bottom-band
search left four pieces on plate 4. The existing joint solution already
leaves just two. Three plates remain an open question.

Rechecking the band 2 winner in band 1 found 32 colliding pairs.
The reverse yielded five. Both include all 30 pieces. The band 3
winner produced 37 and 36 conflicts in bands 1 and 2. The band 4
winner produced ten in each lower band. Those last two layouts
concentrate a subset on one plate, so raw counts across rows are
not directly comparable. Independent layouts are diagnostic only.

The local `benchmark-4/` directory comes from the four-band run in
[#18](https://github.com/jaydee829/plate-packer/pull/18), described below.
Its config, layout, footprint cache and licensed Tome STLs are outside Git.
Reproduction requires those artifacts, with the original files accessible
at the paths in the layout. Use a fresh output path. The run took 562 s
including input preparation and the insertion scans.

```text
uv run python tools/probe_bands.py --config benchmark-4/config.toml --layout benchmark-4/layout.json --footprints-dir footprints --out benchmark-band-analysis.json
```

### 2026-12-21 - [PR #19](https://github.com/jaydee829/plate-packer/pull/19) Tome with four Z bands and single-resident ejections

At 120122e after [#17](https://github.com/jaydee829/plate-packer/pull/17)
and [#18](https://github.com/jaydee829/plate-packer/pull/18), the same
30 pieces still needed four plates. Used the four-band settings below with
`ejection_trials = 30`, enough to try every earlier resident once per layout.
Restarts stayed off. Each search considered 12 fine layouts.

| Run | Coarse evaluations | Ejection attempts | Plates | Pieces on plate 4 | Fitness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior four-band baseline | 90 | 0 | 4 | 2 | 0.3220 |
| Timed search | 53 | 291 | 4 | 5 | 0.3141 |
| Replay through patience | 90 | 296 | 4 | 2 | 0.3220 |

Plate count comes first. At equal counts, higher Falkenauer fitness (mean
squared fill) wins. The timed layout ranked lower and left five pieces on
plate 4 instead of two. Only the replay matched the baseline search depth.
Local benchmark folders `benchmark-4-eject` and `benchmark-4-eject-matched`
contain `run.log`, `check.log` and JSON checkpoints outside the repository.

Memory pressure limited the timed search to 53 evaluations in the 2700 s
coarse budget. Packing and reporting took 5h 14m 41s including memory waits,
excluding two aborted runs. Streamed export and verification took another
2m 07s. The baseline's best order first appeared at evaluation 60.

The replay reused saved pack results by order and resolution and consolidation
results by exact placement list. Ten layouts were common to both runs, so the
attempt counts overlap. Replay time is unsuitable for a speed comparison.
Both outputs passed XY and independent Z-band checks. The replay matched all
four baseline STL SHA-256 hashes and every placement.

Of 296 replay attempts, 195 moved no pieces and 101 moved one. None reached
resident reinsertion. On the winning layout only two of 28 ejections seated
the Armaros right wing, displacing either the Vulduk or Kabeiroth pose 2
body. Neither seated the tail as well. Keep ejections opt-in on this evidence.

### 2026-12-20 - [PR #18](https://github.com/jaydee829/plate-packer/pull/18) Tome Z-band benchmark

Review follow-up on 2026-12-20 added independent per-piece band checks.
Replayed the saved transforms for all 12 plates. Each regenerated binary
STL stream matched its recorded SHA-256 and passed the new export check.
This replay did not rerun the search. Timings below predate that check.

At 93342d6, all three layouts matched the same 30 input paths in order.
Used seed 0, 1 mm spacing, support-aware packing, 0.1/0.4 mm fine/coarse
resolution, beam 5, patience 30, 2700 s coarse limit, straggler moves on,
restarts and ejections off. Consolidation removed no plates. All runs stopped
on patience. The one-band comparison is the earlier straggler-only run.

| Bands | Plates | Coarse evaluations | Fine repacks | Fitness | Last plate pieces | Last plate projected area | Elapsed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (prior) | 4 | 82 | — | 0.3134 | 4 | 16.4% | 1h 22m 32s |
| 4 | 4 | 90 | 6 | 0.3220 | 2 | 13.6% | 1h 35m 59s |
| 8 | 4 | 55 | 6 | 0.3162 | 5 | 14.9% | 1h 50m 07s |
| 16 | 4 | 33 | 3 | 0.3113 | 5 | 16.7% | 1h 58m 56s |

The four-band layout left the Armaros right wing and tail on the last plate.
Projected area sums can include overlap. Different search trajectories and
evaluation counts limit conclusions about band count from this single seed.

Disk limits interrupted export. Times for 4–16 bands include one successful
packing and reporting pass plus streamed STL record generation and verification,
excluding retries. All 12 plates passed the XY shadow check. Four-band streamed
hashes matched the four binary files generated separately. The older baseline
includes normal disk export. The check does not certify 3D clearance.

### 2026-12-20 - Height-aware nesting (ADR-020)
- Four bands packed a short block under a canopy on one plate versus two
  with one band, using both greedy and search paths. Eight bands passed
  a two-wing Tome export smoke test at 0.2 mm per pixel.
- See the 30-piece comparison above. Keep ejections and restarts off.
- Branch https://github.com/jaydee829/plate-packer/tree/feat/z-band-nesting

### 2026-12-20 - [PR #17](https://github.com/jaydee829/plate-packer/pull/17) Tome ejection benchmark

Review follow-up on 2026-12-20 amended ADR-018, clarified retry cost and
inactive settings, and added coverage for fused residents and search spillover.
- Tested 8cf3d0d on the same 30 pieces and settings as the straggler-only run
  below, adding `ejection_trials = 30`. Both runs completed 82 evaluations.
- All four exported plates verified and matched the baseline SHA-256 hashes.
  Fitness stayed at 0.3134 with four pieces on plate four (16.4% occupied).
  Elapsed time rose from 1h 22m 32s to 4h 05m 21s.
- Observed returns from each consolidation attempt across 12 fine candidates.
  All 301 single-resident retries failed. 200 placed zero incoming pieces,
  98 placed one and 3 placed two. Each last plate held 4–6 pieces, so none
  reached reinsertion. Every eligible resident was tried, so increasing
  the limit would leave these results unchanged. Keep retries off by default.

### 2026-12-19 - Bounded ejection trials (ADR-019)
- Implemented opt-in single-resident retries with rollback. A synthetic case
  dropped from three plates to two. See the Tome results above.
- https://github.com/jaydee829/plate-packer/pull/17

### 2026-12-19 - [PR #14](https://github.com/jaydee829/plate-packer/pull/14) Tome ablation

All runs at 2a2ae9e used the same 30 pieces, seed 0, support-aware packing,
1 mm spacing, beam 5, patience 30 and a 2700 s coarse budget. All 16 exports
passed verification. Each run used four plates and consolidation dropped none.

| Straggler moves | Restarts used / allowed | Evaluations | Final fitness | Last plate | Elapsed |
| --- | --- | --- | --- | --- | --- |
| On | 1 / 3 | 105 | 0.3134 | 4 pieces, 16.4% | 1h 38m 39s |
| On | 0 / 0 | 82 | 0.3134 | 4 pieces, 16.4% | 1h 22m 32s |
| Off | 3 / 3 | 128 | 0.3076 | 3 pieces, 19.4% | 1h 44m 21s |
| Off | 0 / 0 | 44 | 0.3041 | 5 pieces, 20.7% | 1h 19m 07s |

With straggler moves enabled, both runs reported identical placements.
Keep those moves on and make restarts opt-in pending evidence across more seeds.

### 2026-12-19 - #15 - Keep generated plates out of recursive packing inputs
- **Status**: Merged in [PR #16](https://github.com/jaydee829/plate-packer/pull/16).
- **Description**: Exclude the active nested output tree during pack discovery. Reject a scan root equal to the output directory.
- **URL**: https://github.com/jaydee829/plate-packer/issues/15

### 2026-08-09 - SEARCH-DIVERSITY: Epoch-based restarts + straggler-first perturbation (ADR-018)
- **Status**: Merged and benchmarked on 2026-12-19. See results above.
- **Description**: `packing.restarts` (now opt-in, default 0) turns the ILS's `patience`
  stall into an epoch-restart trigger — the incumbent restarts from a fresh
  ordering (rotating straggler-promoted global best, pure random permutation,
  jittered difficulty), up to `restarts` times, patience becoming per-epoch;
  global best/beam/improvements semantics unchanged. `packing.straggler_moves`
  (default true) adds a `_move_straggler_promote` operator (all min-fill-plate
  pieces to the ordering front, shuffled) in a second move table. Both knobs
  off/0 by library default; knob-off byte-identical (pinned). `improve.py`'s
  ILS in `plate_packer`; `ImproveResult.restarts_used`; CLI report line gains
  `restarts used/configured`. `docs/configuration.md` added as the
  single-source config-knob reference (all 26 knobs), enforced by
  `tests/test_docs.py`.
- **URL**: https://github.com/jaydee829/plate-packer/pull/14

### 2026-08-08 - CONSOLIDATION: Beam-aware last-plate consolidation pass (ADR-017)
- **Status**: Completed, awaiting baseline + merge
- **Description**: `packer.consolidate()` re-places each last-plate piece onto earlier plates (largest-full-area first, first-fit plates, same `_best_spot_bounded` legality + ADR-016 scoring), all-or-nothing per round on scratch state (failed round keeps last committed state), looping until failure. improve() (`consolidate=False` lib / `packing.consolidate=true` config) consolidates EVERY fine candidate and selects plate-count-first, fitness-second (gated: knob-off = pure-fitness, byte-identical). `ImproveResult.plates_dropped`; CLI report line (echo + report.txt), improve path only. **Greedy-tightness theorem**: pure greedy output provably cannot consolidate (spilled ⇒ no legal earlier anchor then, plates only fill after), so budget-0 paths skip the pass; the exploitable slack lives in realized-coarse candidates (block-max-conservative masks scale to fine with room). Fitness caveat: fitness_final MAY drop below fitness_initial when a fewer-plates candidate wins — plate count is the primary objective; per-candidate fitness never lowered. Spec: `docs/superpowers/specs/2026-08-08-last-plate-consolidation-design.md`.
- **URL**: (PR opens with this commit)
- **Notes**: 5-task SDD + final-review fix wave. Review catches: chooser-default path untested (rings mis-sourcing would be silent); plan's selection test vacuous (fake's "rival" had lower fitness — de-vacuoused with probe-verified falkenauer literals, mutation-verified); docs fitness-guarantee claim false (corrected to per-candidate + plate-count guarantees). **Baseline (30-piece Tome, knob on)**: NO CHANGE — still 4 plates, consolidation never fired. Consistent with the tightness theorem plus a slack-shape analysis: realized-coarse fine slack is thin ribbons (≤3 fine px per side at factor 4) hugging placed pieces — never the contiguous area a 30-60mm straggler needs. 4→3 requires a different plates-1-3 ARRANGEMENT (contiguous hole), i.e. the ordering search's job; 31-40 coarse evals explores a vanishing fraction of orderings. Bottleneck has moved to search effort/strategy. Post-merge idea: deterministic budget-0 realized-coarse integration fixture (coarse spill absorbed at fine res). If no beam candidate consolidates: escalations are ejection chains / straggler-first orderings / α sweep.

### 2026-08-08 - NEST-SCORING: Alpha-blended nesting-aware contact scoring (ADR-016, PR #12)
- **Status**: Completed, awaiting baseline + merge
- **Description**: Greedy now *seeks* ADR-015 nesting: anchor score on the raft-fusion path = `(1−α)·contact/ring_sum + α·nest/full_sum`, α = `packing.nest_alpha` (config default 0.5, library default 0.0, validated [0,1] in config AND `pack()` — guard protects `contact_first`'s −1.0 illegal-anchor sentinel). Nest term = `nest_map` FFT of candidate FULL vs fourth per-plate grid (union of placed fused fulls) = legal shared area at legal anchors. α=0 fast-paths to raw contact scoring. Attraction-field fix: non-fused candidates attract to `full_all | border` (their real legal boundary — raft-edge hugging now earns contact; applies at every α, so mixed-plate layouts can shift even at α=0). Threaded through improve() (both internal packs) + CLI. Legality expressions untouched (verified byte-identical in final review). Spec: `docs/superpowers/specs/2026-08-08-nesting-aware-contact-scoring-design.md`.
- **URL**: https://github.com/jaydee829/plate-packer/pull/12
- **Notes**: 7-task SDD; per-task review catches: stale nest_map test ids + missing partial-overlap coverage; plan's attraction fixture non-discriminating (body touched full edge — moved mid-raft); α-domain guard; weak improve threading test (replaced with mutation-verified kwarg-capture + behavioral col assert); Task-7 docs commit clobbered ADR-015 (restored verbatim, additions-only verified). Auto-review: no correctness findings. **Baseline (30-piece Tome, α=0.5)**: still 4 plates, occupancies **52.2 / 62.6 / 62.3 / 12.9%** vs ADR-015's 54.5/66.5/55.2/13.8 — fitness 0.2986 → **0.3008** (same scoring mode, comparable), plate 3 notably tighter, last plate lighter (4 pieces, 12.9%). Improve: 31 evals / 2 improvements (vs 40/3 — wall-clock budget nondeterminism, not a regression). Verdict: modest within-plate gain as expected; the 4→3 win is a plate-assignment problem — proceed to last-plate consolidation; α sweep deferred unless consolidation stalls. Next: last-plate consolidation pass.

### 2026-08-08 - RAFT-FUSION: Gated body-over-raft nesting (ADR-015, PR #10)
- **Status**: Completed, merged
- **Description**: Fused pieces (gate-accepted cut) may nest bodies over each other's rafts; non-fused stay strict full-shadow. Fused ⇔ body ≠ full, derived in `_pack_bounded` (three grids, no API changes). `support_cut_cap_mm` default 3.0, enforced against legacy caches at pack time (`cut_z_mm > cap` ⇒ stale). Spec: `docs/superpowers/specs/2026-08-08-raft-fusion-packing-design.md`.
- **URL**: https://github.com/jaydee829/plate-packer/pull/10 (stacked on PR #9 / ADR-014)
- **Notes**: **Baseline (30-piece Tome set, support_aware=true)**: still 4 plates BUT plate 4 holds only 4 pieces at 13.8% (others 54.5/66.5/55.2%) — one consolidation away from 3; nesting confirmed in the wild (a whole piece packed inside another's concavity). Improve run: 40 evals / 3 improvements, still climbing — search not exhausted. Fitness (0.2986) NOT comparable to pre-support-aware runs (body-mask fills read lower); compare plate count + occupancy only. 4 auto-review rounds: real catches = legacy-cache ceiling enforcement + `body ⊆ full` pin test; round-3 "Critical" (per-angle collapse) rejected with subset-monotonicity proof + probe + pin test (see PR thread). **Next: (1) nesting-aware contact scoring** (rafts excluded from attraction, so greedy never *seeks* concavities — add candidate-body-over-placed-raft term to anchor score, one extra FFT per rotation); **(2) last-plate consolidation pass** (re-place each last-plate piece into earlier plates, drop plate if all succeed).

### 2026-08-08 - RAFT-GATE: Band-dominance acceptance gate (ADR-014, PR #9)
- Band-dominance acceptance gate in `detect_base_cut`; `DETECTOR_VERSION` 2; `tools/probe_raft_gate.py`; corpus-calibrated 0.35 (101/13 exact split). Spec: `docs/superpowers/specs/2026-08-08-raft-signature-gate-design.md`.

### 2026-08-07 - SUPPORT-AWARE: Base-layer-excluded footprints (ADR-013)
- **Status**: Completed (branch feat/support-aware-footprints, off main; 12 SDD tasks)
- **Description**: Opt-in `support_aware` packs pre-supported models on a base-excluded `model_body` footprint (full shadow minus the auto-detected raft/support base), recovering interior concavity for denser plates. Footprint-area-knee detector (`detect_base_cut`); two-mask extractor (`extract_footprints`); cache schema v2 (`model_body` band + cut metadata, v1 read fallback); `prepare_mask(kind=)`; two-mask packing (`rotate_pair` + `pack(boundary=)` / `improve(boundary_pieces=)`): body-vs-pieces (rafts overlap) + full-vs-plate-boundary (raft on-plate); verify ORs the full shadow. Off path byte-identical. 323 tests, final review MERGE.
- **URL**: https://github.com/jaydee829/plate-packer (branch feat/support-aware-footprints)
- **Notes**: Measured **−14% to −32%** footprint reduction on real Tome-of-Demons `*_supported.stl` (wings/tails/bodies); real rafts hug the outline (flare 0.0mm) so the gain is interior concavity. Detector went through two wrong approaches first (area-cliff, horizontal-cap) before the area-knee — shells have no solid cross-section; see bugs.md for the float32/offset precision bug the gated real-STL integration test caught. Plate-edge raft overhang closed by the two-mask boundary safeguard. TBDs: tune `MIN_REDUCTION` up from 0.05 on real plates; stl_curator to emit the `model_body` band; empty-body guard is defensive (unreachable for real models).

### 2026-08-07 - PACK-FROM-FILE: `--from-file` selection list for the pack CLI (PR #7)
- **Status**: Completed (branch feat/pack-from-file, off main)
- **Description**: `plate-packer pack --from-file PATH` reads newline-separated input paths (# comments + blanks ignored), resolved vs CWD and unioned with positional PATHS (which became optional). Missing listed paths raise a clear `typer.BadParameter`. Motivated by packing `pack_selection.txt` (the 30-piece §8 subset) without a PowerShell `@(Get-Content ...)` splat. 5 new CLI tests.
- **URL**: https://github.com/jaydee829/plate-packer/pull/7
- **Notes**: Independent of ADR-012; branched off main. Trivial `pack_command` option-list merge with PR #6 resolved at merge time.

### 2026-08-06 - ROTRES: shape-aware angles + coarse-to-fine beam search (ADR-012)
- **Status**: Completed — benchmark-validated, review rounds addressed, MERGED (PR #6)
- **Description**: 7-task SDD of ADR-012. New `angles.py::angle_candidates` (hull-edge-parallel angles, circle→[0.0], 0.0 pinned through cap, analytic-hull-AABB compactness sort). `improve()` restructured to coarse-to-fine beam search: coarse ILS on block-max-superset masks → top-K distinct orderings (`_update_beam`) → fine-pack survivors (`_prerotate_multi_res`) → return best FINE; `ImproveResult.beam` observability. `seed_order` difficulty ordering (area×elongation); `contact_map` `edge_weight`; 7 config knobs; CLI shape-aware fit-check + greedy path + `--coarse-res`/`--beam`. 263 tests.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: **VALIDATED on the 30-piece set: 4 plates / fine fitness 0.4801**, beating bottom-left (0.4765) and 16-rot contact (0.4785) — §8 cleared. Getting there took three post-SDD fixes (all on-branch, see bugs.md): (1) realize-coarse — the fine stage re-packed instead of realizing the coarse layout, spilling a plate (coarse 4→fine 5); now keeps the better of {re-pack, scaled-coarse}. (2) streaming STL export — `export_plates` OOMed on ~3.9M-tri plates. (3) `safety_grid` default 0→16 — shape-aware angles alone under-delivered. GitHub auto-review (3 rounds) then caught: fractional `edge_contact_weight` truncated by uint8 pad AND by `np.rint`; `angle_candidates` per-edge angle used the MIRROR sign (generic edges un-aligned — this confounded the "shape-aware under-delivers" read, see decisions.md caveat); unvalidated `--coarse-res`→ZeroDivisionError; seed fine-packed twice; 0.0 cap tie-break. All fixed. `spacing_mm` default 2.0→1.0 (user-approved, denser). **TBD follow-up: re-benchmark with the corrected angles to see if `safety_grid` can drop / whether shape-aware angles earn their keep vs a pure uniform grid.**

### 2026-08-06 - BENCH+ROT: benchmark findings + rotation/resolution milestone spec'd
- **Status**: Spec complete (branch feat/rotation-resolution), plan+SDD next
- **Description**: Benchmarked ADR-011 on the 30-piece set (no STL export, direct improve() probes). Found: (a) contact-scored greedy REGRESSED to 5 plates vs bottom-left's 4 at 8 rotations; (b) at 16 rotations contact greedy recovers to 4 plates / fitness 0.4785, beating bottom-left (0.4765); (c) each repack costs ~105-196s so the ILS is starved (5 evals → 0 improvements). Concluded: raise rotations but make them affordable (coarse-res search) and targeted (shape-aware angles). Spec: ADR-012 / docs/superpowers/specs/2026-08-06-rotation-resolution-design.md.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: The 60-min background pack could not run — this machine kills detached heavy compute (confirmed; see [[background-heavy-compute-killed]] memory). Ran foreground probes ≤10min instead. plates/ (original 4-plate greedy output) preserved for eyeball. Full-length runs must go via the user's own terminal (`!` prefix).

### 2026-08-05 - IMPROVE: contact-scored placement + targeted-move ILS (ADR-011)
- **Status**: Completed (branch feat/packing-improvement, awaiting merge)
- **Description**: Full cycle: deep-research survey (docs/research/) → spec → 6-task SDD. Contact-scoring kernel (ring + FFT contact map), scored default chooser, `pack()` prerotated/order/validate params, Falkenauer fitness, targeted/random ILS moves, `improve()` with budget+stall stops, config knobs + CLI `--budget`/`--seed` + report line. 206 tests.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: Local fable whole-branch review READY TO MERGE (0 Critical/Important). GitHub PR #5 review then caught two real items, both fixed on-branch: an Important claim-accuracy bug (`improve()` "deterministic per seed" overclaimed the wall-clock-budget path; scoped to fixed eval counts + reproducible-mode note + `_FakeClock` tests) and a contract gap (`pack(validate=False)` raised a raw `TypeError` instead of the documented `ValueError`; guarded). Two plan-literal errors caught by implementers during SDD (corner-contact arithmetic; `res` shadowing in cli.py) — both independently verified. Next: re-run the 30-piece benchmark with a high budget (so the deterministic stall stop decides it) to measure occupancy gain vs the 54-62% baseline.

### 2026-08-01 - SHAKEDOWN: first real-world pack (30 Tome of Demons pieces)
- **Status**: Completed (branch fix/verify-oom, awaiting merge)
- **Description**: Packed 8 Armaros parts + Decataur P1 + Tamareth P2 + Vulduk P2 + Kabeiroth P2 + Muzulk P2/P3 + Vanguard P1 (all supported, bases included). 30 pieces → 4 plates at 54–62% occupancy, all plates verify ok, mixed 45°-family rotations used. Timing on user's machine: extraction 204s (29 meshes), pack+export+verify+report 477s.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: Found + fixed verify-stage OOM (see bugs.md). Plates in ./plates/ for user eyeball; selection list in pack_selection.txt.

### 2026-08-01 - EXPORT: v1 loop complete — pack CLI + exact transforms + runtime self-check
- **Status**: Completed (merged, PR #3)
- **Description**: SDD execution of the export milestone: `config.py` (TOML, Photon Mono X 6K defaults), `prepare_mask` returns origin (ADR-010 spacing/2 dilation), `rotate_mask` returns its px→px affine incl. crop, `export.py` (placement_transform 4×4 composition, merged plate STLs, verify_plate subset self-check), `plate-packer pack` command. 141 tests.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: Final review (fable): coordinate chain verified analytically + adversarial probe at 6 angles — READY TO MERGE. Known self-check blind spots documented in key_facts.md. `--copies` will break transforms-per-piece indexing (see key_facts TODO).

### 2026-08-01 - FOOTPRINT-IO: Content-addressed cache + CLI (PR #1)
- **Status**: Completed (PR open, CI green)
- **Description**: Implemented ADR-009 via subagent-driven development: package extraction (undilated), footprint_io contract docs (schema v1, 0.05mm/px, atomic writes), dilate-on-load, `plate-packer footprints` CLI. 53 tests.
- **URL**: https://github.com/jaydee829/plate-packer/pull/1
- **Notes**: Two instructive bugs caught by review/CI: cached-array aliasing on the no-op path, and typer's single-command collapse (see bugs.md). Export-milestone TODO recorded in key_facts.md (prepare_mask origin offset).

### 2026-08-01 - PACKER: Greedy packing engine (v1 core)
- **Status**: Completed
- **Description**: TDD-built src/plate_packer/packer.py — FFT legality map, bottom-left heuristic (pluggable), lossless right-angle + conservative arbitrary-angle mask rotation, largest-first greedy with spillover, pre-pack validation. Repo flipped to src/ package layout (hatchling).
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: End-to-end on real Archvillain footprints: 8 pieces -> 1 plate (200x130mm), 56% occupied, pack=14s at 8 rotations. Rotation must never LOSE pixels (false free space) — right angles use np.rot90, arbitrary angles use linear-interp + any-touched threshold. Next: export (transform + merged STL) and the merged-shadow self-check.

### 2026-08-01 - SETUP: Tooling, prototype, and GitHub publish
- **Status**: Completed
- **Description**: uv-managed pyproject + ruff + pytest; footprint-extraction prototype with tests (2 rasterization bugs found/fixed, see bugs.md); published public repo with MIT license and GitHub Actions CI.
- **URL**: https://github.com/jaydee829/plate-packer
- **Notes**: CI matrix is Python 3.11/3.14 with opencv-python-headless (avoids libGL on Linux runners). Awaiting real STLs in example_stls/ (gitignored — copyrighted content).

### 2026-08-01 - INIT: Project bootstrap
- **Status**: Completed
- **Description**: Created CLAUDE.md from the seed design doc and initialized the project memory system (docs/project_notes/ + memory protocols in CLAUDE.md, GEMINI.md, AGENTS.md).
- **URL**: N/A
- **Notes**: Repo is pre-code. Next planned step per PLATEPACKER_SEED.md: prototype footprint extraction against real supported STLs in `example_stls/` (currently empty — needs files).

## Usage Tips

- Log completed work with a ticket/PR id, date, and link so history stays traceable.
- Keep descriptions to 1-2 lines; put longer context in the **Notes** field.
- Archive entries older than ~3 months by manual cleanup; this log is not automated.
