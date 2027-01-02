# Bug Log

This file tracks project bugs, their root causes, solutions, and prevention strategies.

## Templates

### YYYY-MM-DD - Brief Bug Description
- **Issue**: What went wrong (the observable symptom)
- **Root Cause**: Why it happened (the underlying cause, not the symptom)
- **Solution**: How it was fixed (specific change, file, or approach)
- **Prevention**: How to avoid it in the future

## Log

### 2027-01-02 — Stale mesh blocker after group reseating

- On Tome seed 10, plate 2 reported pieces 19 and 20 after a better retry moved the only contact to pieces 3 and 27. Even a clear retry could report the original contact.
- Group selection kept the first pair when it replaced the poses. The winning trial now supplies `pair` alongside its poses and clearance flags. `first_pair` preserves the initial blocker for audits.
- Regression tests cover a changed blocker, a later losing retry and a clear FCL result. Use `clear` to check spacing because an incomplete scan can also lack a pair.

### 2026-12-28 — Tome seed 5 memory pressure on deferred plate 3

- With balanced hybrid search and three isolated retries, the first local retry on the second opening hit a NumPy allocation failure. The four-plate fallback verified. Another run exited with Windows code 3221226505 at the same stage.
- The cause is unconfirmed. Fresh-process retries completed, as did an end-to-end benchmark with explicit garbage collection between plate refinements in the harness. Neither observation establishes a production fix.
- Inspect the hybrid report for errors even after a verified fallback. Track peak committed memory across repeated solves before changing solver memory management. See [PR #52](https://github.com/jaydee829/plate-packer/pull/52).

### 2026-12-26 — Tome openings stall above a reachable target

- Seed 1 left a mesh contact after the first group. Probing the blocker again found a different group that cleared the same stall.
- Seed 2 discarded a viable opening in 31st place out of 60 after six sweeps. Reserve one early elimination by initial loss and compare its best pose after crossing the threshold.
- Retain the checked incumbent through every failure. See [PR #49](https://github.com/jaydee829/plate-packer/pull/49).

### 2026-12-26 - [#31](https://github.com/jaydee829/plate-packer/issues/31): False missing paths in UTF-8 selection lists

- `strip()` left a leading BOM attached to the first path or `#` comment.
- Decode with `utf-8-sig` to skip only an initial BOM. Test both first-line
  forms and preserve U+FEFF inside a filename.

### 2026-12-25 - pytest console entry point could not import repository tools

Running pytest as a module hid a missing repository root on the console
entry point's import path. Set pytest's pythonpath explicitly and exercise
the same `uv run pytest` command locally and in CI.

### 2026-12-20 - Banded export could hide collisions in the merged XY shadow
- Two exported boxes occupying the same coordinates passed the XY subset
  check. Rebuild each part's bands directly from the exported vertices,
  including solid interiors, and check against earlier parts per plate.
- Reject offset inputs before packing and test a deliberately corrupted
  transform alongside valid overhangs and gated raft overlap.
- Two rounded half-spacing kernels falsely flagged 16-band plates 1 and 3.
  Finer raster checks at 0.025 mm/pixel measured 1.11 and 1.17 mm gaps.
  Apply the Euclidean spacing threshold once on the export grid. Tests
  distinguish gaps above and below the requested 1 mm.

### 2026-12-20 - Z band edges disagreed with the rotated full shadow
- OpenCV sampled different edge pixels when given a crop-adjusted transform.
- Rotate on the original expanded canvas and align crops afterward, as for the
  body mask. Regression coverage checks 30 seeded arbitrary-angle rotations.

<!-- Add new entries below in reverse-chronological order (newest first). -->

### 2026-12-19 - [#15](https://github.com/jaydee829/plate-packer/issues/15) - Repacking included previous plate exports
- **Root cause**: Recursive discovery had no information about the active output directory.
- **Solution**: Filter resolved paths under nested output directories during pack scans. Reject identical input and output directories before packing. Explicit file inputs remain supported.
- **Prevention**: CLI tests check which meshes reach hashing with both configured and command-line output paths.

### 2026-08-07 - detector reach map lost a band to float32 + offset
- **Issue**: Support-aware footprints detected the cut depth wrong, landing too shallow. Real `*_supported.stl` tests showed 0% reduction; synthetic slab unit tests still passed (uncaught by the unit suite).
- **Root Cause**: The single-pass top-reach map computed `reach[px] = max_Z - z0 + 1.0` stored in a float32 canvas. Near ~1.5 mm (the reach value), float32 ULP (unit in last place) of ~1e-6 mm lost the sub-millimeter fraction; `area(d) = sum(reach > d)` then dropped raft-top pixels one `BAND_MM` (0.25 mm) early, cutting the body mask shallower than intended. The 0.25 mm error cascaded: the area-knee detector then found its knee at the wrong height, excluding too much of the raft.
- **Solution**: Store `max_Z - z0` (no +1.0 offset) in a **float64** canvas instead; `area(d) = reach > d` then preserves sub-mm precision and matches the float-compared body mask exactly. Regression: `test_detector_preserves_reach_precision` (reach map at different Z levels, area(d) matches expectations within floating-point epsilon). `footprint.py`, `tests/test_support_aware.py`.
- **Prevention**: Caught by the gated real-STL integration test (`example_stls` pytest marker, runs only when the junction to copyrighted STLs exists), not the unit tests. Lesson: synthetic unit tests (slab stacks) can hide floating-point precision issues; integration on real heterogeneous meshes is essential for numerics. Also: when you add a small constant to a float for "offset" reasons, validate it doesn't undermine precision for the actual computation.

### 2026-08-07 - angle_candidates emitted the MIRROR angle; contact_map np.rint crushed fractional edge_weight (PR #6 review round 2)
- **Issue**: Two quality bugs the GitHub auto-review caught after the first round. (a) `angle_candidates` did not axis-align *generic* hull edges — its per-edge angle had an inverted sign, so for e.g. an organic footprint the "shape-aware" angles were wrong; only axis-aligned/45° shapes (self-dual under θ↔180−θ) came out right. This is why the milestone's shape-aware angles under-delivered and `safety_grid=16` carried the win. (b) `contact_map`'s `np.rint(raw)` quantized fractional `edge_contact_weight` to whole numbers (e.g. 0.1 → `rint(0.5)` → 0), silently defeating the knob — a second instance of the same "test numeric knobs with fractions" lesson.
- **Root Cause**: (a) `base = (-degrees(atan2(dy,dx))) % 180` — the negation is wrong under `rotate_mask`'s convention `(x'=cos·x+sin·y, y'=-sin·x+cos·y)`, where zeroing the rotated edge's y-component gives `θ = +atan2(dy,dx)`. Verified: edge (2,1) → current 153.43° rotates it to (−1.34,−1.79) (not axis-aligned); fixed 26.57° → (2.24, 0.0). The sort-key fix in the prior round (`_analytic_aabb_area`) touched the ranking function but missed the sibling formula in candidate *generation*. (b) `np.rint` was chosen to collapse FFT noise for integer scores; it also erases fractional signal.
- **Solution**: (a) `base = degrees(atan2(dy,dx)) % 180` + a generic-tilted-edge regression test (rotate_mask bbox at the best candidate < 0.75× the 0° bbox) + a `cap < 1` guard. (b) `np.round(raw, 2)` (FFT noise measured <3e-4 on full-size plates → 2-decimal rounding is ~18×-safe) + a small-fraction regression test (0.1/0.2/0.3). `angles.py`, `packer.py`.
- **Prevention**: when TWO functions encode the same convention (candidate generation + its sort key), fix/verify BOTH — the first review pass fixed only the sort key. And (again) exercise numeric knobs with fractional, boundary values, not just integers/ordering.

### 2026-08-07 - Coarse-to-fine LOST a plate: the fine stage re-packed instead of realizing the coarse layout
- **Issue**: 30-piece pack — the coarse search fit all pieces on **4** plates (fitness 0.4962) but the fine stage returned **5** plates (0.3497), with a near-empty 5th plate holding 2 pieces. `fitness_initial == fitness_final` (the search added nothing at fine resolution). User: "went up a plate when we went fine???"
- **Root Cause**: the fine stage *discarded* the coarse placements and RE-PACKED the winning order with the fine contact-greedy packer. Greedy placement is not resolution-monotonic: the coarse 0.4 mm grid regularizes placement into 4 tidy plates, but at 0.1 mm the contact scorer has millions of positions and chases local shared-edge maxima, and with few shape-aware rotations (mean 4.7/piece; 5 circular bases got only 1) it spills the last pieces to a 5th plate — the same mechanism as the 8-rotation contact regression. coarse-legal⇒fine-legal guarantees the coarse layout is *realizable* at fine, but re-packing doesn't realize it.
- **Solution**: the fine stage now ALSO realizes the coarse layout — `_scale_placements` multiplies each coarse anchor by the resolution factor (collision-free & in-bounds by the block-max superset property plus a coarse-plate padding guard that marks partial edge cells occupied) — and keeps the better of {fine re-pack, realized-coarse} per ordering (`improve.py`). The realized layout can't lose plates to greedy myopia; density still improves with more rotations (e.g. `safety_grid`).
- **Prevention**: a multi-resolution search must be able to REALIZE the coarse solution, not merely rank orderings and re-solve — re-solving at a different resolution is a different problem and can regress. When an invariant (coarse-legal⇒fine-legal) says the coarse answer is realizable, realize it rather than recomputing.

### 2026-08-07 - MemoryError exporting a large merged plate (trimesh float64 caches)
- **Issue**: `pack` of the 30-piece selection at `--budget 3600` searched fine (4 plates, stall-stopped at eval 21) but crashed in `export_plates` → `merged.export()` with `MemoryError: Unable to allocate 89.7 MiB for (3918332, 3) float64`. A cousin of the 2026-08-01 verify OOM, but on the export path (untouched since v1).
- **Root Cause**: `export_plates` loaded every piece of a plate as a `trimesh.Trimesh`, `trimesh.util.concatenate`d them into one ~3.9M-face mesh, then `.export()`. Binary-STL export lazily builds several full-size **float64** caches (`self.triangles` (n,3,3)=282 MiB, `triangles_cross`, `face_normals`) on top of holding every piece mesh — ~1 GB peak for one plate. The 89.7 MiB was just the allocation that tipped an already-exhausted process.
- **Solution**: rewrote `export_plates` to stream the binary STL with numpy — for each piece, `read_stl_triangles` (lean, no mesh object) → `_transform_triangles` (float32 4×4) → `_stl_records` (float32 unit normals) → write records to the open file, backfilling the count. Peak memory is bounded to a **single piece** (~150 MB), never a whole plate, and never trimesh's float64 caches (commit on feat/rotation-resolution). Also echo the improvement summary before export so the fitness result survives a downstream failure.
- **Prevention**: never round-trip our own plate geometry through a full mesh loader/exporter when a triangle soup suffices — the same lesson as read_stl_triangles for verify. Peak memory must scale with one piece, not one plate. Production-scale plates (millions of triangles) are the only place this shows; unit-test boxes never will, so reason about the allocation, not just correctness.

### 2026-08-06 - Fractional edge_contact_weight silently truncated (uint8 pad before float cast)
- **Issue**: `contact_map`'s `edge_weight` knob (ADR-012) silently truncated any fractional value — `edge_contact_weight=0.5` disabled border attraction entirely (→ 0), `1.7`→`1`, `>255` wrapped mod 256. Only integer weights ≤255 worked. Found by the PR #6 GitHub review.
- **Root Cause**: `np.pad(plate, 1, constant_values=edge_weight)` runs on a `uint8` `plate`; `np.pad` preserves the input dtype, so `constant_values` is cast to uint8 BEFORE the later `.astype(np.float32)` — pure order-of-operations. Every plate/occupancy array in the codebase is uint8.
- **Solution**: cast to float first — `np.pad(plate.astype(np.float32), 1, constant_values=edge_weight)` (commit 59ed8dc). Regression: `test_contact_map_fractional_edge_weight_not_truncated` (0 < weight-0.5 border < weight-1.0 border).
- **Prevention**: when a float constant meets an integer array, cast the array first. Tests for a numeric knob must include a FRACTIONAL value — the existing edge_weight tests used only whole numbers (0/1/2/3), which round-trip losslessly through uint8 and hid the bug. Same lesson caught two sibling PR #6 findings: an angle-sort key that used the mirror rotation sign vs `rotate_mask` (invisible to symmetric-shape tests) and an unvalidated CLI `--coarse-res` override that could `round()` the coarse factor to 0 → raw `ZeroDivisionError`.

### 2026-08-06 - Coarse-to-fine search crashed on a fine-fitting piece with edge_margin_mm > 0
- **Issue**: With `edge_margin_mm > 0`, `improve()` could raise an uncaught, MISLEADING `ValueError("piece i does not fit an empty plate at any rotation")` for a piece that provably fits the fine plate — a hard crash, violating ADR-004 ("doesn't fit is provable, not an artifact"). Found by the ADR-012 final whole-branch review; default config (`edge_margin_mm=0.0`) is immune.
- **Root Cause**: Validation (CLI fit-check + improve's up-front check) runs at FINE resolution, but the coarse ILS packs against block-max-downsampled masks. Block-max grows BOTH the piece and the plate's margin frame, so a near-plate-spanning piece that fits the fine empty plate can fail to seat the coarse empty plate; `pack()` then hits its `target is None` contract-raise even under `validate=False`, and it propagates out of the coarse search.
- **Solution**: In `improve()`, after building coarse artifacts, check `all(any(_fits(coarse_plate_mask, m) for m in variants.values()) for variants in coarse_prerot)`; if any piece can't seat the coarse empty plate, fall back to fine resolution for the coarse phase (reassign the five `coarse_*` names to their fine equivalents). No crash, correct result, only the coarse speedup is lost for that run. No-op on the all-zero default coarse plate (commit c5554c2). Regression: `test_improve_survives_coarse_growth_of_margin_frame`.
- **Prevention**: Any lossy/conservative coarsening that grows masks can make a fine-legal piece coarse-illegal — validate at the SAME resolution you pack at, or degrade gracefully; never let a resolution artifact surface as a "doesn't fit" (ADR-004). When two code paths use different resolutions, test the seam with a piece sized to the boundary.

### 2026-08-01 - MemoryError in verify stage on first real-world pack
- **Issue**: `pack` of 30 Tome of Demons pieces crashed with `MemoryError: Unable to allocate 382 MiB` while verifying plate_01.stl (16.7M vertices, 266MB file); plates were written but report/verify never ran.
- **Root Cause**: verify reloaded merged plates via `trimesh.load_mesh`, which builds a Scene then deep-copies the mesh in `to_mesh()` (~3-4x the mesh in RAM), on top of all pack-stage arrays still alive in the process.
- **Solution**: `export.read_stl_triangles` reads binary STL triangle records directly with numpy (no mesh object, no copy, float32); CLI builds/writes the report before verification and frees mask arrays first (commit bd56cef).
- **Prevention**: never round-trip our own exported plates through a full mesh loader when only the triangle soup is needed; test with production-scale inputs early — the unit-test boxes could never surface allocation-order issues.
- **Issue**: `ruff format --check .` (the CI gate) failed on `docs/superpowers/plans/2026-08-01-export.md` — a docs-only file.
- **Root Cause**: ruff formats fenced python code blocks in .md files; the plan's hand-written snippets weren't format-clean.
- **Solution**: `uv run ruff format <file>` on the plan doc (commit 68b6cc7).
- **Prevention**: Run the format check before committing ANY file containing python fences, including docs/ markdown; or format plan docs at write time.

### 2026-08-08 - corpus labels and band-area dead end (raft-signature gate)
- Filename-derived labels lied: 7 publisher supported exports lack "supported" in the name (`STL_Pose1_Body.stl` etc.). Population splits by filename need signature-level verification.
- Band *area fraction* failed as a raft discriminator (hollow shells: wall rings as sparse as pillar forests); component *dominance* separates 2.7×. Lesson: calibrate on the real corpus before trusting a physically-plausible metric.
- `trimesh.creation.cone` can't test taper false-knees: every side triangle reaches the apex so the reach map never drops. Use stacked shrinking boxes.

### 2026-08-01 - Typer single-command app made tests pass locally, fail on CI
- **Issue**: All 5 CLI tests exited 2 (usage error) on CI while passing locally; e2e had "verified" the CLI.
- **Root Cause**: `typer.Typer()` with exactly one registered command collapses it into the root command, so the token `footprints` was parsed as the first `paths` argument. Locally it passed by accident: the gitignored `./footprints/` output dir existed in cwd, satisfying `exists=True`.
- **Solution**: Added a no-op `@app.callback()` to preserve subcommand structure, plus a regression test that chdirs to a clean tmp cwd (commit 8f378e9).
- **Prevention**: Tests that touch CLI parsing must run from a cwd without repo artifacts (monkeypatch.chdir(tmp_path)). Distrust green tests whose inputs coincide with gitignored local state — CI's clean checkout is the arbiter.

### 2026-08-01 - NaN vertices in real pre-supported STLs crash extraction
- **Issue**: `ValueError: negative dimensions are not allowed` sizing the mask canvas for a real Archvillain STL (Decataur Pose 1 body).
- **Root Cause**: 192 of 1.27M triangles (0.015%) had all-NaN vertices; NaN propagated through bounds → canvas size cast to a garbage negative int. `mesh.bounds` was poisoned the same way.
- **Solution**: Filter non-finite triangles before computing bounds/z-height in `extract_footprint`; report a dropped-triangle count in stats and a WARNING in output.
- **Prevention**: `test_nonfinite_triangles_are_dropped` (NaN + inf cases). Assume every field of a Kickstarter mesh can be garbage — validate at load, never trust `mesh.bounds` on unprocessed meshes.

### 2026-08-01 - fillPoly multi-polygon call cancels overlapping triangles
- **Issue**: Footprint mask of a simple box had 37% coverage instead of ~100%; overlapping projected triangles produced holes.
- **Root Cause**: `cv2.fillPoly(mask, list_of_polys, 1)` applies the even-odd fill rule across the whole batch — overlapping polygons XOR out instead of unioning.
- **Solution**: Fill one triangle per call (`cv2.fillConvexPoly` in a loop) in `scripts/extract_footprint.py` so each fill ORs onto the mask.
- **Prevention**: Never batch overlapping polygons into one fillPoly call. The merged-shadow self-check (seed doc) would catch regressions; keep a known-shape rasterization test (box → ~100% coverage) in the pytest suite.

### 2026-08-01 - Spacing dilation clipped at mask borders
- **Issue**: Dilated margin couldn't extend past the canvas, silently truncating the minimum-spacing zone at footprint edges.
- **Root Cause**: Mask canvas was sized to the undilated footprint bounds; `cv2.dilate` keeps image size.
- **Solution**: Pad the canvas by the dilation radius on all sides before rasterizing (origin shifts by -r·res).
- **Prevention**: Test that a dilated mask's bounding box equals footprint + 2×spacing in both axes.

## Usage Tips

- Log bugs that are **recurring or instructive**, not every trivial typo.
- Keep each field to 1-3 lines. Link to the PR or commit that fixed it when useful.
- Search this file before debugging a familiar-feeling error
  (`Grep(pattern="connection refused", path="docs/project_notes/bugs.md", -i=true)`).
- Always lead with a date so entries stay temporally ordered.
- Likely future entry categories for this project: coordinate/offset bugs at export
  (pixel vs. mm, plate-center origin), rasterization artifacts on non-manifold meshes,
  fftconvolve numerical-tolerance issues (near-zero vs. zero pixels).
