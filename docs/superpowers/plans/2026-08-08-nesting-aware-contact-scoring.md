# Nesting-Aware Contact Scoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the greedy packer actively seek ADR-015 body-over-raft nesting by blending a shared-area "nest" term into the anchor contact score, weighted by a new `packing.nest_alpha` knob (default 0.5), and fix the attraction field so non-fused candidates earn contact for hugging raft edges.

**Architecture:** All scoring changes live in `packer._best_spot_bounded` (raft-fusion path only; the `boundary=None` single-mask path is untouched). `_pack_bounded` tracks a fourth per-plate grid — the union of placed *fused fulls* — and one extra FFT per rotation correlates a fused candidate's full against it; at legal anchors that correlation counts exactly the ADR-015-permitted overlap (body-over-body is zero there by legality). Contact and nest are normalized to ~[0,1] and blended `(1−α)·contact_norm + α·nest_norm`; `α == 0` short-circuits to today's raw contact scoring. The knob threads `config → cli → pack/improve → _pack_bounded → _best_spot_bounded` exactly like `edge_contact_weight`.

**Tech Stack:** Python 3.11+, numpy, scipy `fftconvolve`, pytest. Spec: `docs/superpowers/specs/2026-08-08-nesting-aware-contact-scoring-design.md`.

## Global Constraints

- `packing.nest_alpha` default **0.5** in `PackConfig`; validated `0.0 <= α <= 1.0`. Library-level defaults in `pack()` / `improve()` are **0.0** (neutral; config supplies 0.5) — mirrors how `validate` defaults differ between layers.
- The ADR-015 legality/collision model must not change — scoring only. Never touch the `legal = ...` expressions.
- The support-aware-off path (`_pack`, `_best_spot`) must remain byte-identical (existing tests enforce).
- Rounding discipline: raw FFT outputs get `np.round(·, 2)` (noise collapse) BEFORE normalization; no re-rounding after the blend.
- Case-driven tests are parametrized (`pytest.mark.parametrize`), one atomic case per id — never loops inside a test body.
- Hand-computed test expectations MUST be verified with a throwaway probe script before writing asserts (project SDD lesson; probe snippets are included in the tasks).
- Run tests with `uv run pytest tests/<file> -q`; full suite `uv run pytest -q` before each commit.
- Work on branch `feat/nesting-aware-scoring` (already created; spec committed).

---

### Task 1: Config knob `nest_alpha`

**Files:**
- Modify: `src/plate_packer/config.py` (dataclass field ~line 30, loader ~line 63, validator ~line 114)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `PackConfig.nest_alpha: float = 0.5`; TOML key `packing.nest_alpha`; `ValueError("packing.nest_alpha must be in [0, 1]")` outside range. Later tasks consume `cfg.nest_alpha`.

- [ ] **Step 1: Write the failing tests**

Open `tests/test_config.py`, find how existing knobs are tested (default assert + TOML round-trip + validation error; `support_cut_cap_mm` and `edge_contact_weight` are the models to mimic). Add:

```python
def test_nest_alpha_default():
    assert PackConfig().nest_alpha == 0.5


def test_nest_alpha_from_toml(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[packing]\nnest_alpha = 0.25\n", encoding="utf-8")
    assert load_config(cfg_file).nest_alpha == 0.25


@pytest.mark.parametrize(
    "bad", [pytest.param(-0.1, id="below-zero"), pytest.param(1.1, id="above-one")]
)
def test_nest_alpha_out_of_range_rejected(tmp_path, bad):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f"[packing]\nnest_alpha = {bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nest_alpha"):
        load_config(cfg_file)
```

(Adapt imports/fixture style to what the file already uses — it already imports `PackConfig`, `load_config`, `pytest`.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -q -k nest_alpha`
Expected: FAIL — `AttributeError: ... no attribute 'nest_alpha'` / TypeError.

- [ ] **Step 3: Implement**

In `src/plate_packer/config.py`, after the `edge_contact_weight` field (line 30):

```python
    nest_alpha: float = 0.5  # anchor-score blend: (1-a)*contact + a*nesting (ADR-015 raft fusion)
```

In `load_config`, after the `edge_contact_weight=` entry:

```python
        nest_alpha=float(packing.get("nest_alpha", PackConfig.nest_alpha)),
```

In `_validate`, after the `edge_contact_weight` check:

```python
    if not (0.0 <= cfg.nest_alpha <= 1.0):
        raise ValueError("packing.nest_alpha must be in [0, 1]")
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_config.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/config.py tests/test_config.py
git commit -m "feat: nest_alpha config knob (anchor-score nesting blend, default 0.5)"
```

---

### Task 2: `nest_map` helper

**Files:**
- Modify: `src/plate_packer/packer.py` (add function next to `contact_map`, ~line 296)
- Test: `tests/test_packer.py`

**Interfaces:**
- Produces: `nest_map(fused_full_occ: np.ndarray, full: np.ndarray) -> np.ndarray` — same anchor coordinates/shape as `legal_placement_map(fused_full_occ, full)`; value at an anchor = pixel overlap between the candidate full placed there and the fused-full grid, rounded to 2 decimals. Task 4 consumes it.

- [ ] **Step 1: Write the failing test**

In `tests/test_packer.py` (imports already include `numpy as np`; add `nest_map` to the `from plate_packer.packer import ...` line):

```python
@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        pytest.param((0, 0), 4.0, id="fully-over-block"),
        pytest.param((0, 2), 2.0, id="half-off-block-right"),
        pytest.param((2, 0), 2.0, id="half-off-block-down"),
        pytest.param((4, 4), 0.0, id="clear-of-block"),
    ],
)
def test_nest_map_counts_overlap_pixels(anchor, expected):
    """nest_map at an anchor = pixels the candidate full would share with the
    fused-full grid: a 2x2 candidate over a 4x4 occupied block, checked at
    hand-computed anchors."""
    grid = np.zeros((8, 8), np.uint8)
    grid[0:4, 0:4] = 1
    full = np.ones((2, 2), np.uint8)
    scores = nest_map(grid, full)
    assert scores.shape == (7, 7)
    assert scores[anchor] == pytest.approx(expected)
```

Probe first (SDD lesson) to confirm the hand-computed values:

```bash
uv run python -c "
import numpy as np
from scipy.signal import fftconvolve
g = np.zeros((8,8), np.float32); g[0:4,0:4]=1
f = np.ones((2,2), np.float32)
s = np.round(fftconvolve(g, f[::-1,::-1], 'valid'), 2)
print(s.shape); print(s[0,0], s[0,2], s[2,0], s[4,4])"
```

Expected probe output: `(7, 7)` then `4.0 2.0 2.0 0.0`. If it differs, fix the test literals to the probe's truth.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_packer.py -q -k nest_map`
Expected: FAIL — ImportError (`nest_map` not defined).

- [ ] **Step 3: Implement**

In `src/plate_packer/packer.py`, directly after `contact_map`:

```python
def nest_map(fused_full_occ: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Shared-area score at every anchor: overlap between the candidate FULL
    and the union of placed fused fulls. At a fused candidate's LEGAL anchors
    this counts exactly the ADR-015-permitted overlap (body-over-raft,
    raft-over-body, raft-raft): body-over-body is zero there by legality.
    Same anchor coordinates/shape as legal_placement_map; rounded to 2
    decimals like contact_map (FFT noise collapse)."""
    raw = fftconvolve(
        fused_full_occ.astype(np.float32), full[::-1, ::-1].astype(np.float32), "valid"
    )
    return np.round(raw, 2)
```

- [ ] **Step 4: Run test**

Run: `uv run pytest tests/test_packer.py -q -k nest_map`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/packer.py tests/test_packer.py
git commit -m "feat: nest_map shared-area FFT scorer"
```

---

### Task 3: Per-candidate-type attraction field

**Files:**
- Modify: `src/plate_packer/packer.py` (`_best_spot_bounded`, ~lines 152–203)
- Test: `tests/test_packer.py`

**Interfaces:**
- Consumes: existing `_best_spot_bounded(body_occ, full_nf_occ, full_all_occ, is_fused, border, variants, fullvars, rings, choose, edge_weight)`.
- Produces: same signature (Task 4 extends it); attraction field is now `body_occ | full_nf_occ | border` for fused candidates and `full_all_occ | border` for non-fused candidates.

- [ ] **Step 1: Write the failing test**

Uses the existing `_paired_variants` helper (tests/test_packer.py:478). A fused piece occupies the right side of the plate; a non-fused 4×4 block packs after it with `edge_weight=0` (kills border attraction). Today the non-fused candidate sees only `body_occ | full_nf_occ` — zero contact anywhere legal — so tie-break drops it bottom-left at `(0, 0)`. With the fix its ring earns contact against the fused FULL (its real legal boundary), so it hugs the raft edge.

Probe the expected anchor before asserting (run AFTER Step 3's implementation to get the fixed behavior; for Step 2 the test asserts the fixed anchor and fails against current code):

```bash
uv run python -c "
import numpy as np
from plate_packer.packer import pack, rotate_pair
def paired(full, body):
    fr, br, _ = rotate_pair(full, body, 0.0)
    return {0.0: br}, {0.0: fr}
full = np.ones((20, 20), np.uint8)
a_body = np.zeros((20, 20), np.uint8); a_body[:, 16:] = 1
av, af = paired(full, a_body)
blk = np.ones((4, 4), np.uint8)
bv, bf = paired(blk, blk)  # body == full -> non-fused
# A packs first: zero contact everywhere (edge_weight=0, empty plate) so the
# tie-break drops it at (0, 0), full spanning cols 0-19. The block's legal
# anchors are then cols 20-36.
p = pack([a_body, blk], (20, 40), prerotated=[av, bv], boundary=[af, bf],
         order=[0, 1], validate=False, edge_weight=0.0)
print([(pl.piece, pl.row, pl.col, pl.contact) for pl in p])"
```

With `edge_weight=0` A itself has zero contact everywhere and lands at `(0, 0)` (tie-break), occupying full cols 0–19 (raft cols 0–15, body cols 16–19). The block's legal anchors are cols 20–36 (its full must clear A's full). Fixed behavior: best contact anchor is the column hugging A's full right edge (`col == 20`); the exact row comes from the probe (ring-over-full pixel counts peak away from the plate edge — expect row 1, but trust the probe). Then write:

```python
def test_nonfused_candidate_attracted_to_fused_full_edge():
    """Attraction-field fix: a NON-fused candidate's legal boundary is every
    placed full, so hugging a fused piece's raft edge must earn contact.
    edge_weight=0 kills border attraction; before the fix the block scored 0
    everywhere legal and fell to the tie-break anchor (0, 20) with contact 0."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1  # fused: raft cols 0-15, body cols 16-19
    av, af = _paired_variants(full, a_body, [0.0])
    blk = np.ones((4, 4), np.uint8)
    bv, bf = _paired_variants(blk, blk, [0.0])  # body == full -> non-fused
    placements = pack(
        [a_body, blk],
        (20, 40),
        prerotated=[av, bv],
        boundary=[af, bf],
        order=[0, 1],
        validate=False,
        edge_weight=0.0,
    )
    block = next(pl for pl in placements if pl.piece == 1)
    assert block.col == 20  # hugging the fused full's right edge, not floating
    assert block.contact > 0  # PROBE: replace with exact probed value
    # PROBE: assert block.row == <probed row>
```

Replace the `PROBE` lines with exact values after Step 3's probe run.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_packer.py -q -k attracted_to_fused_full_edge`
Expected: FAIL — `block.contact == 0` (and possibly a different col) under current code.

- [ ] **Step 3: Implement**

In `_best_spot_bounded`, replace the contact computation (currently
`contact_map(body_occ | full_nf_occ | border, rings[angle], edge_weight)`) with a per-type field hoisted above the loop:

```python
    # Attraction mirrors each candidate's LEGAL boundary: a fused body travels
    # over rafts, so bodies + non-fused fulls attract it; a non-fused full
    # stops at every placed full, so all fulls attract it.
    attraction = (body_occ | full_nf_occ | border) if is_fused else (full_all_occ | border)
    best = None
    for angle, body in variants.items():
        ...
        contact = (
            contact_map(attraction, rings[angle], edge_weight)
            if rings is not None
            else np.zeros(legal.shape)
        )
```

(The `legal = ...` branches are untouched.)

- [ ] **Step 4: Probe, pin exact values, run tests**

Run the probe from Step 1; replace the `PROBE` placeholders with the printed row/contact. Then:
Run: `uv run pytest tests/test_packer.py -q`
Expected: all PASS (existing fusion tests must stay green — the fix only adds attraction, never legality).

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/packer.py tests/test_packer.py
git commit -m "fix: non-fused candidates are attracted to their real legal boundary (all fulls)"
```

---

### Task 4: Fused-full grid + alpha-blended score in the packer

**Files:**
- Modify: `src/plate_packer/packer.py` (`pack` signature/docstring ~lines 24–66, `_best_spot_bounded` ~152–203, `_pack_bounded` ~206–277)
- Test: `tests/test_packer.py`

**Interfaces:**
- Consumes: `nest_map` (Task 2), per-type attraction (Task 3).
- Produces: `pack(..., edge_weight=1.0, nest_alpha=0.0, boundary=None)`; `_pack_bounded(pieces, border, prerotated, boundary, rings, choose, order, validate, edge_weight, nest_alpha)`; `_best_spot_bounded(body_occ, full_nf_occ, full_all_occ, fused_full_occ, is_fused, border, variants, fullvars, rings, choose, edge_weight=1.0, nest_alpha=0.0)`. Tasks 5–6 pass `nest_alpha` through `improve`/CLI.

- [ ] **Step 1: Write the failing tests**

The geometry reuses `test_fusion_body_may_nest_over_fused_raft`'s pieces on a wider plate so contact and nesting disagree. A (full 20×20, body cols 16–19) lands at `(0, 0)` (empty plate: nest = 0 everywhere, `edge_weight=0` kills border ties → bottom-left). Candidate B (full 20×20, body cols 0–3):

- α = 0 (raw contact, attraction = A's body): B's body edge hugs A's body edge → anchor col 12 (body cols 12–15 against A's body cols 16–19; overlap of fulls cols 12–19 is legal, bodies disjoint).
- α = 1 (pure nest): maximum full-overlap → anchor col 0 (fulls fully stacked, bodies still disjoint: B body 0–3 vs A body 16–19).
- α = 0.5: nest_norm at col 0 is 1.0 vs 0.4 at col 12; contact_norm is a small fraction — nested anchor still wins → col 0.

Probe to verify the α = 0 column and the α = 0 contact value before asserting:

```bash
uv run python -c "
import numpy as np
from plate_packer.packer import pack, rotate_pair
def paired(full, body):
    fr, br, _ = rotate_pair(full, body, 0.0)
    return {0.0: br}, {0.0: fr}
full = np.ones((20, 20), np.uint8)
a_body = np.zeros((20, 20), np.uint8); a_body[:, 16:] = 1
b_body = np.zeros((20, 20), np.uint8); b_body[:, :4] = 1
av, af = paired(full, a_body); bv, bf = paired(full, b_body)
p = pack([a_body, b_body], (20, 60), prerotated=[av, bv], boundary=[af, bf],
         order=[0, 1], validate=False, edge_weight=0.0)
print('alpha=0 (current):', [(pl.piece, pl.row, pl.col, pl.contact) for pl in p])"
```

Then write (parametrized — each α case atomic):

```python
def _nest_fixture():
    """A: fused, raft cols 0-15 / body cols 16-19. B: fused, body cols 0-3.
    On a (20, 60) plate with edge_weight=0, contact pulls B's body against A's
    body (col 12); nesting pulls B fully over A's raft (col 0)."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    b_body = np.zeros((20, 20), np.uint8)
    b_body[:, :4] = 1
    av, af = _paired_variants(full, a_body, [0.0])
    bv, bf = _paired_variants(full, b_body, [0.0])
    return [a_body, b_body], [av, bv], [af, bf]


@pytest.mark.parametrize(
    ("alpha", "expected_col"),
    [
        pytest.param(0.0, 12, id="alpha0-contact-hugs-body"),
        pytest.param(0.5, 0, id="alpha0.5-nests"),
        pytest.param(1.0, 0, id="alpha1-pure-nest-stacks-fulls"),
    ],
)
def test_nest_alpha_steers_fused_placement(alpha, expected_col):
    pieces, prerot, bound = _nest_fixture()
    placements = pack(
        pieces,
        (20, 60),
        prerotated=prerot,
        boundary=bound,
        order=[0, 1],
        validate=False,
        edge_weight=0.0,
        nest_alpha=alpha,
    )
    b = next(pl for pl in placements if pl.piece == 1)
    assert (b.row, b.col) == (0, expected_col)


def test_nest_alpha_zero_keeps_raw_contact_scores():
    """alpha=0 fast path: scores are today's raw (unnormalized) rounded halo
    counts -- integer-valued and > 1 -- proving the normalization/blend path
    was not entered. (Fused-only fixture: Task-3's field fix does not apply.)"""
    pieces, prerot, bound = _nest_fixture()
    placements = pack(
        pieces,
        (20, 60),
        prerotated=prerot,
        boundary=bound,
        order=[0, 1],
        validate=False,
        edge_weight=0.0,
        nest_alpha=0.0,
    )
    b = next(pl for pl in placements if pl.piece == 1)
    assert b.contact > 1.0  # raw pixel count, not a [0,1] blend
    assert b.contact == pytest.approx(round(b.contact))  # integer-valued


def test_nest_alpha_ignores_nonfused_candidates():
    """A non-fused candidate's nest term is identically zero at legal anchors
    (its legality forbids overlap with ALL fulls): with alpha=1 and border
    attraction killed, every legal anchor scores 0 and the tie-break lands it
    bottom-left of its legal region -- exactly where alpha=0... lands it when
    contact is also zero. Placements must match across alpha."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    av, af = _paired_variants(full, a_body, [0.0])
    blk = np.ones((4, 4), np.uint8)
    bv, bf = _paired_variants(blk, blk, [0.0])  # non-fused
    results = []
    for alpha in (0.0, 1.0):
        placements = pack(
            [a_body, blk],
            (20, 40),
            prerotated=[av, bv],
            boundary=[af, bf],
            order=[0, 1],
            validate=False,
            edge_weight=0.0,
            nest_alpha=alpha,
        )
        b = next(pl for pl in placements if pl.piece == 1)
        results.append((b.row, b.col))
    assert results[0] == results[1]
```

NOTE on the last test: after Task 3 the non-fused candidate has REAL contact
against A's full, so at α=0 it hugs col 20 with contact > 0 and at α=1 the
score is `(1−1)·contact_norm + 0 = 0` everywhere → tie-break `(0, 20)`. Row
may legitimately differ between the two (contact picks the probed row, α=1
picks row 0). If the probe confirms that, assert cols equal instead:
`assert results[0][1] == results[1][1] == 20`. Trust the probe, adjust the
test to the true behavior, and keep the docstring honest.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_packer.py -q -k nest_alpha`
Expected: FAIL — `pack() got an unexpected keyword argument 'nest_alpha'`.

- [ ] **Step 3: Implement**

`pack` signature (line 24 area): add `nest_alpha=0.0` after `edge_weight=1.0`; docstring line after the edge_weight sentence:

```python
    nest_alpha blends a nesting reward into the contact score on the raft-
    fusion path: score = (1-a)*contact_norm + a*nest_norm, where nest counts
    a fused candidate's full-mask overlap with placed fused fulls (the legal
    shared area, ADR-015). 0.0 (default) keeps raw contact scoring; ignored
    on the single-mask path and under bottom_left.
```

Pass it through: `_pack_bounded(pieces, empty, prerotated, boundary, rings, choose, order, validate, edge_weight, nest_alpha)`.

`_pack_bounded`: add `nest_alpha` parameter (last); track the fourth grid:

```python
    body_plates: list[np.ndarray] = []  # fused bodies
    full_nf_plates: list[np.ndarray] = []  # non-fused fulls
    full_all_plates: list[np.ndarray] = []  # every full
    fused_full_plates: list[np.ndarray] = []  # fused fulls (nest attraction, ADR-015)
```

Append `fused_full_plates.append(np.zeros(plate_shape, np.uint8))` alongside the other three on new-plate creation; pass `fused_full_plates[idx]` / `fused_full_plates[plate_idx]` as the new 4th argument of both `_best_spot_bounded` calls, and `nest_alpha` as the last; update on placement:

```python
        if fused[i]:
            body_plates[plate_idx][row : row + body.shape[0], col : col + body.shape[1]] |= body
            fused_full_plates[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
        else:
            full_nf_plates[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
```

`_best_spot_bounded`: new signature

```python
def _best_spot_bounded(
    body_occ,
    full_nf_occ,
    full_all_occ,
    fused_full_occ,
    is_fused,
    border,
    variants,
    fullvars,
    rings,
    choose,
    edge_weight=1.0,
    nest_alpha=0.0,
):
```

and the scoring block inside the loop becomes (legal branches untouched; `attraction` hoisted per Task 3; `use_nest = is_fused and nest_alpha > 0.0 and fused_full_occ.any()` hoisted next to it):

```python
        if rings is None:
            score_map = np.zeros(legal.shape)
        elif nest_alpha == 0.0:
            # Fast path: today's raw rounded halo counts, unnormalized.
            score_map = contact_map(attraction, rings[angle], edge_weight)
        else:
            contact = contact_map(attraction, rings[angle], edge_weight)
            score_map = (1.0 - nest_alpha) * (contact / rings[angle].sum())
            if use_nest:
                score_map = score_map + nest_alpha * (nest_map(fused_full_occ, full) / full.sum())
        anchor = choose(legal, score_map)
        if anchor is None:
            continue
        score = float(score_map[anchor])
```

Update `_best_spot_bounded`'s docstring with one sentence:

```python
    With nest_alpha > 0 the anchor score is (1-a)*contact/ring_area +
    a*shared_area/full_area (see nest_map); a == 0 keeps raw contact counts.
```

- [ ] **Step 4: Probe, pin, run the full file**

Re-run the Step-1 probe (now also with `nest_alpha=0.5` and `1.0`) to confirm cols 12/0/0 and the non-fused α-invariance shape; fix any literal the probe contradicts. Then:
Run: `uv run pytest tests/test_packer.py -q`
Expected: all PASS, including every pre-existing fusion/boundary test (scoring must not change legality).

- [ ] **Step 5: Run the whole suite**

Run: `uv run pytest -q`
Expected: all PASS (CLI/improve untouched so far — defaults keep α = 0 behavior everywhere).

- [ ] **Step 6: Commit**

```bash
git add src/plate_packer/packer.py tests/test_packer.py
git commit -m "feat: alpha-blended nesting score steers fused placements into rafts (ADR-015 follow-on)"
```

---

### Task 5: Thread `nest_alpha` through `improve`

**Files:**
- Modify: `src/plate_packer/improve.py` (signature ~line 196, `eval_coarse` ~line 331, `fine_pack` ~line 379)
- Test: `tests/test_improve.py` (or wherever improve's boundary tests live — check `grep -l boundary_pieces tests/`)

**Interfaces:**
- Consumes: `pack(..., nest_alpha=)` from Task 4.
- Produces: `improve(..., edge_contact_weight=1.0, nest_alpha=0.0, ...)` — passes the value into BOTH internal `pack()` calls. Task 6 consumes.

- [ ] **Step 1: Write the failing test**

Find the existing boundary-mode improve test for fixture style (`grep -n "boundary_pieces" tests/test_improve.py`). Add a smoke test that the knob is accepted and the anytime guarantee holds under pure nesting:

```python
def test_improve_threads_nest_alpha_smoke():
    """nest_alpha reaches both internal pack() calls: a fused pair improves
    (or at minimum never worsens) under pure nesting score. Guards against
    the knob being accepted but dropped before pack()."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    b_body = np.zeros((20, 20), np.uint8)
    b_body[:, :4] = 1
    res = improve(
        [a_body, b_body],
        (20, 60),
        budget_s=0.0,  # seed order only: deterministic, fast
        boundary_pieces=[full, full],
        nest_alpha=1.0,
    )
    assert res.fitness_final >= res.fitness_initial
    # pure nest stacks the fused pair onto one plate
    assert max(p.plate for p in res.placements) == 0
```

(`budget_s=0` runs the seed fine pack only — exercises `fine_pack`'s threading; `eval_coarse` threading is exercised by inspection + the same code path pattern. If the file's existing fixtures differ, adapt shapes but keep the one-plate assert.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_improve.py -q -k nest_alpha`
Expected: FAIL — `improve() got an unexpected keyword argument 'nest_alpha'`.

- [ ] **Step 3: Implement**

`improve` signature: add `nest_alpha=0.0` directly after `edge_contact_weight=1.0`. Docstring, after the boundary_pieces paragraph:

```python
    nest_alpha is forwarded to every internal pack() call (coarse and fine):
    the raft-fusion nesting blend, see pack().
```

Both internal callers gain one line each, after `edge_weight=edge_contact_weight,`:

```python
            nest_alpha=nest_alpha,
```

(in `eval_coarse`'s `pack(...)` AND `fine_pack`'s `pack(...)`).

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_improve.py -q && uv run pytest -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/improve.py tests/test_improve.py
git commit -m "feat: improve() threads nest_alpha to coarse and fine packs"
```

---

### Task 6: CLI wiring

**Files:**
- Modify: `src/plate_packer/cli.py` (improve call ~line 280–302; support-aware pack call ~line 324–334)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `cfg.nest_alpha` (Task 1), `improve(..., nest_alpha=)` (Task 5), `pack(..., nest_alpha=)` (Task 4).
- Produces: the `pack` command passes `nest_alpha=cfg.nest_alpha` wherever raft fusion can run (the improve path and the budget-0 support-aware pack path). The plain single-mask pack call is left alone (the knob is meaningless there).

- [ ] **Step 1: Write the failing test**

`tests/test_cli.py` already has the fixtures these tests need: `_write_pieces(stl_dir, n)` builds gate-accepted fused STLs (line ~294), `CliRunner()` + `app` drive the command, and `test_pack_support_aware_stale_detector_version_falls_back_to_full_shadow` (line ~333) shows the `import plate_packer.cli as cli_mod` + `monkeypatch.setattr(cli_mod, ...)` pattern. cli.py imports `improve` and `pack` directly into its namespace (`from plate_packer.improve import improve`, `from plate_packer.packer import ... pack ...`), so `cli_mod.improve` / `cli_mod.pack` are the patch targets (the Typer *command* is a different function registered on `app`; patching module attributes does not touch it). Add both tests:

```python
def test_pack_threads_nest_alpha_to_improve(tmp_path, monkeypatch):
    """config packing.nest_alpha must reach improve() -- guards the CLI wiring."""
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nsupport_aware = true\nnest_alpha = 0.75\n", encoding="utf-8")
    seen = {}
    real_improve = cli_mod.improve

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_improve(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "improve", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["nest_alpha"] == 0.75


def test_pack_budget0_support_aware_threads_nest_alpha(tmp_path, monkeypatch):
    """budget-0 support-aware path calls pack() directly -- same wiring guard."""
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nsupport_aware = true\nnest_alpha = 0.75\n", encoding="utf-8")
    seen = {}
    real_pack = cli_mod.pack

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "pack", spy)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--config",
            str(cfg),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["nest_alpha"] == 0.75
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -q -k nest_alpha`
Expected: FAIL — `KeyError: 'nest_alpha'` (kwarg never passed).

- [ ] **Step 3: Implement**

In the `improve(...)` call (after `edge_contact_weight=cfg.edge_contact_weight,`):

```python
            nest_alpha=cfg.nest_alpha,
```

In the budget-0 support-aware `pack(...)` call (after `edge_weight=cfg.edge_contact_weight,`):

```python
            nest_alpha=cfg.nest_alpha,
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_cli.py -q && uv run pytest -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/cli.py tests/test_cli.py
git commit -m "feat: CLI threads packing.nest_alpha into pack/improve"
```

---

### Task 7: Project docs (ADR + key facts)

**Files:**
- Modify: `docs/project_notes/decisions.md`, `docs/project_notes/key_facts.md`

**Interfaces:** none (docs only). `issues.md` is deliberately deferred to the pre-merge checklist turn.

- [ ] **Step 1: Write ADR-016 in `decisions.md`** (follow the file's existing entry format — dated, concise bullets, newest entries wherever the file's convention puts them):

```markdown
## ADR-016: Nesting-aware contact scoring (alpha blend) — 2026-08-08

- **Decision:** blend a nesting reward into the anchor score on the raft-fusion
  path: `score = (1−α)·contact/ring_area + α·shared_area/full_area`, α =
  `packing.nest_alpha` (default 0.5, validated [0,1]). Nest term = one extra
  FFT of the fused candidate's FULL vs a fourth per-plate grid (union of
  placed fused fulls); at legal anchors it counts exactly the ADR-015-permitted
  overlap (body-body is zero there by legality). α=0 fast-paths to raw contact
  scoring. Falkenauer fitness untouched (beam search benefits transitively).
- **Also fixed:** attraction field is per-candidate-type — non-fused candidates
  attract to `full_all | border` (their real legal boundary; raft-edge hugging
  now earns contact), fused candidates to `body | full_nf | border` (unchanged).
- **Why:** ADR-015 made nesting legal but greedy never sought it (rafts were
  absent from the attraction field); Tome baseline nested only by accident.
- **Rejected:** body-over-raft-only term (less signal, same cost); rafts as
  weighted attraction pixels (perimeter-over-raft, no depth gradient, no clean
  α semantics); blending nesting into the improve-loop fitness (placement
  stays raft-blind).
```

- [ ] **Step 2: Add to `key_facts.md`** (match the file's bullet style, in the config-surface section):

```markdown
- `packing.nest_alpha` (default 0.5, range [0,1]): raft-fusion anchor-score
  blend, (1−α)·contact + α·nesting (ADR-016). α=0 = legacy raw contact
  scoring; only affects `placement = "contact"` in support-aware mode.
  Library defaults in pack()/improve() are 0.0 (neutral); the config default
  carries the 0.5.
```

- [ ] **Step 3: Commit**

```bash
git add docs/project_notes/decisions.md docs/project_notes/key_facts.md
git commit -m "docs: ADR-016 nesting-aware contact scoring + nest_alpha key facts"
```

---

### Task 8: PR

- [ ] **Step 1:** `uv run pytest -q` (full suite green) and `uv run ruff check . && uv run ruff format --check .`
- [ ] **Step 2:** Push branch, open PR against `main` titled "Nesting-aware contact scoring: alpha-blended anchor score (ADR-016)". Body: link the spec, summarize the blend formula, the fourth grid, the attraction-field fix, the α=0 fast path, and state explicitly that the ADR-015 legality expressions are untouched (reviewers will look there first).
- [ ] **Step 3:** Wait for the auto-review; address rounds as they come (fix real findings TDD-style, rebut false positives with evidence, as on PR #10).
