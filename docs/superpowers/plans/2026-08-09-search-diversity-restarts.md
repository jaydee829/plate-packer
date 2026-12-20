# Search Diversity (Epoch Restarts + Straggler Moves + Config Reference) Implementation Plan

Historical plan. The 2026-12-20 amendment to ADR-018 changed the restart default to zero.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Break the 4-plate search plateau by adding epoch-based restarts and a straggler-first perturbation operator to `improve()`, plus a single-source config-knob reference doc.

**Architecture:** The ILS loop in `improve.py` splits its state into global (best/beam/improvements — semantics unchanged) and epoch (the basin being explored); the `patience` stall becomes a restart trigger that reseeds the epoch from a rotation of diverse orderings, up to `restarts` times. A new `_move_straggler_promote` operator joins a second move table selected by `straggler_moves`. `docs/configuration.md` documents every `PackConfig` field, enforced by a completeness test.

**Tech Stack:** Python 3.11+, numpy, pytest; uv + ruff (CI runs `ruff format --check .` which ALSO formats Python fences inside Markdown).

**Spec:** `docs/superpowers/specs/2026-08-09-search-diversity-restarts-design.md` (authoritative where this plan drifts).

## Global Constraints

- **Knob-off byte-identical:** with `restarts=0` and `straggler_moves=False` (library defaults), `improve()` must consume the identical RNG draw sequence and produce identical results to today. All existing tests must pass UNMODIFIED, except the single test this plan explicitly extends (Task 5, budget-0 absence assert). Do not edit `_MOVES`, `_RANDOM_MOVES`, `SHAKE_AFTER`, `SHAKE_MOVES`, `SAMPLE`, `WINDOW`, or any function in `packer.py`.
- **Defaults, exact:** `PackConfig.restarts = 3`, `PackConfig.straggler_moves = True` (config layer); `improve(..., restarts=0, straggler_moves=False)` (library layer). Validation: `restarts >= 0` in both config ("packing.restarts must be >= 0") and `improve()` (ValueError mentioning "restarts").
- **Move table `_MOVES_STRAGGLER`, exact weights:** 0.40 targeted_reinsert, 0.20 targeted_swap, 0.15 random_swap, 0.10 random_reinsert, 0.10 straggler_promote, 0.05 window_shuffle (sum 1.00).
- **This cycle's ADR number is ADR-018.**
- **Tests:** parametrized/atomic (each case its own named test — no loops over cases inside one test body, except seed-sweep loops that assert one property). Probe-verify any hand-computed ordering/count with a quick script BEFORE asserting it (SDD lesson: plan literals have been wrong twice).
- **Docs claims:** never claim a fine-fitness monotonicity guarantee for restarts; state the coarse guarantee + the beam-displacement caveat (spec "Guarantees" section).
- Run `uv run ruff format .` and `uv run ruff check .` before every commit (Markdown Python fences included).

---

## File Structure

- `src/plate_packer/improve.py` — all search changes (Tasks 1–3).
- `src/plate_packer/config.py` — two knobs (Task 4).
- `src/plate_packer/cli.py` — threading + report line (Task 5).
- `docs/configuration.md` (new) + `tests/test_docs.py` (new) + `README.md` link (Task 6).
- `docs/project_notes/` — ADR-018, work log, key facts (Task 7).
- Tests extend `tests/test_improve.py`, `tests/test_config.py`, `tests/test_cli.py`.

---

### Task 1: `_move_straggler_promote` + move tables + `perturb(moves=)`

**Files:**
- Modify: `src/plate_packer/improve.py` (moves section, lines ~113–195)
- Test: `tests/test_improve.py`

**Interfaces:**
- Consumes: existing `_move_random_reinsert`, `Placement` fixtures in test file (`ORDER = [0, 1, 2]`, `FILLS = [0.9, 0.1]`, `_fixture_placements()` where piece 2 is alone on min-fill plate 1).
- Produces: `_move_straggler_promote(order, placements, fills, rng) -> list[int]`; module constant `_MOVES_STRAGGLER` (list of `(weight, move)`); `perturb(order, placements, fills, rng, moves=_MOVES)` — later tasks pass the table positionally.

- [ ] **Step 1: Write the failing tests** (append to the moves section of `tests/test_improve.py`; also add `_move_straggler_promote` to the imports from `plate_packer.improve`, and add it to the `test_moves_return_valid_permutations` parametrize list with id `"s-promote"`):

```python
def _two_straggler_placements():
    # plate 0 (fill 0.9): piece 0; plate 1 (fill 0.1): pieces 1, 2
    return [
        Placement(0, 0, 0, 0, 0.0, contact=8.0),
        Placement(1, 1, 0, 0, 0.0, contact=2.0),
        Placement(2, 1, 0, 5, 0.0, contact=1.0),
    ]


def test_straggler_promote_single_mover_exact():
    # movers = [2] (plate 1 is min-fill); a one-element shuffle is itself, so
    # the result is fully determined: [2] + rest [0, 1] in relative order.
    rng = np.random.default_rng(0)
    result = _move_straggler_promote(ORDER, _fixture_placements(), FILLS, rng)
    assert result == [2, 0, 1]


def test_straggler_promote_front_block_is_donor_plate():
    rng = np.random.default_rng(0)
    result = _move_straggler_promote(ORDER, _two_straggler_placements(), FILLS, rng)
    assert set(result[:2]) == {1, 2}
    assert result[2] == 0


def test_straggler_promote_single_plate_falls_back():
    placements = [Placement(0, 0, 0, 0, 0.0), Placement(1, 0, 0, 5, 0.0)]
    rng = np.random.default_rng(1)
    result = _move_straggler_promote([0, 1], placements, [0.5], rng)
    assert sorted(result) == [0, 1]


@pytest.mark.parametrize(
    "table",
    [improve_mod._MOVES, improve_mod._MOVES_STRAGGLER],
    ids=["default", "straggler"],
)
def test_move_table_weights_sum_to_one(table):
    assert sum(w for w, _ in table) == pytest.approx(1.0)


def test_default_table_excludes_straggler_promote():
    # Guards knob-off byte-identity: the legacy table must not gain the move.
    assert all(m is not _move_straggler_promote for _, m in improve_mod._MOVES)
    assert any(m is _move_straggler_promote for _, m in improve_mod._MOVES_STRAGGLER)


def test_perturb_default_equals_explicit_default_table():
    a = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7))
    b = perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(7), improve_mod._MOVES)
    assert a == b


def test_perturb_straggler_table_reaches_promote():
    # Table entries are direct function references, so monkeypatching the
    # module attribute cannot intercept -- rebuild the table with a spy in the
    # promote slot and sweep seeds until its 10% probability slot is hit.
    calls = []

    def spy(order, placements, fills, rng):
        calls.append(True)
        return _move_straggler_promote(order, placements, fills, rng)

    table = [
        (w, spy if m is _move_straggler_promote else m) for w, m in improve_mod._MOVES_STRAGGLER
    ]
    for s in range(200):
        perturb(ORDER, _fixture_placements(), FILLS, np.random.default_rng(s), table)
    assert calls
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_improve.py -k "straggler or move_table or perturb" -v`
Expected: FAIL / ERROR with ImportError on `_move_straggler_promote` (collection error is acceptable as the failing state).

- [ ] **Step 3: Implement.** In `improve.py`, after `_move_targeted_swap` and before the `_MOVES` table:

```python
def _move_straggler_promote(order, placements, fills, rng):
    """All pieces of the min-fill plate to the ordering front (shuffled), so
    greedy seats them first on empty plates and packs the rest around them;
    non-movers keep their relative order."""
    if len(fills) < 2:
        return _move_random_reinsert(order, placements, fills, rng)
    donor = int(np.argmin(fills))
    movers = [p.piece for p in placements if p.plate == donor]
    mover_set = set(movers)
    shuffled = [movers[int(k)] for k in rng.permutation(len(movers))]
    return shuffled + [x for x in order if x not in mover_set]
```

Immediately after the existing `_MOVES` table (which must stay byte-identical), add:

```python
# Weight shaved from the two targeted moves; promote is a large destructive
# move, 10% is enough (ADR-018).
_MOVES_STRAGGLER = [
    (0.40, _move_targeted_reinsert),
    (0.20, _move_targeted_swap),
    (0.15, _move_random_swap),
    (0.10, _move_random_reinsert),
    (0.10, _move_straggler_promote),
    (0.05, _move_window_shuffle),
]
```

Change `perturb` to take the active table (default preserves every existing call site):

```python
def perturb(order, placements, fills, rng, moves=_MOVES):
    """One weighted-random move from the active table applied to a copy of order."""
    r = float(rng.random())
    acc = 0.0
    for prob, move in moves:
        acc += prob
        if r < acc:
            return move(order, placements, fills, rng)
    return moves[-1][1](order, placements, fills, rng)
```

- [ ] **Step 4: Run the full improve suite**

Run: `uv run pytest tests/test_improve.py -v`
Expected: all PASS (new and pre-existing).

- [ ] **Step 5: Lint, format, commit**

```bash
uv run ruff format . && uv run ruff check .
git add src/plate_packer/improve.py tests/test_improve.py
git commit -m "feat: straggler-promote move + gated move table (ADR-018)"
```

---

### Task 2: `_restart_order` rotation helper

**Files:**
- Modify: `src/plate_packer/improve.py` (after `shake`)
- Test: `tests/test_improve.py`

**Interfaces:**
- Consumes: `_move_straggler_promote` (Task 1), `shake` (existing — its `_RANDOM_MOVES` all ignore the placements/fills arguments, so passing `None` for both is safe).
- Produces: `_restart_order(k, best_order, best_placements, best_fills, seed_ord, rng) -> list[int]` — `k` is the 0-based restart index; Task 3 calls it from the stall handler.

- [ ] **Step 1: Probe the k=2 jitter seed.** Before writing the test, verify with a throwaway script that `shake([0, 1, 2], None, None, np.random.default_rng(0))` returns something other than `[0, 1, 2]` (import `shake` from `plate_packer.improve`). If it returns the identity, try seeds 1, 2, ... and use the first differing seed in `test_restart_order_k2_jitters_seed_order` below (both in the rng constructor and a comment noting the probe).

- [ ] **Step 2: Write the failing tests** (append to `tests/test_improve.py`; add `_restart_order` to the imports):

```python
def test_restart_order_k0_promotes_stragglers():
    rng = np.random.default_rng(0)
    result = _restart_order(0, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert result == [2, 0, 1]


def test_restart_order_k0_single_plate_falls_through_to_permutation():
    placements = [Placement(0, 0, 0, 0, 0.0), Placement(1, 0, 0, 5, 0.0)]
    rng = np.random.default_rng(0)
    result = _restart_order(0, [0, 1], placements, [0.5], [0, 1], rng)
    assert sorted(result) == [0, 1]


def test_restart_order_k1_is_permutation():
    rng = np.random.default_rng(0)
    result = _restart_order(1, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert sorted(result) == ORDER


def test_restart_order_k2_jitters_seed_order():
    rng = np.random.default_rng(0)  # probe-verified: shake changes the order at this seed
    result = _restart_order(2, ORDER, _fixture_placements(), FILLS, ORDER, rng)
    assert sorted(result) == ORDER
    assert result != ORDER


def test_restart_order_k3_wraps_to_case_0():
    a = _restart_order(3, ORDER, _fixture_placements(), FILLS, ORDER, np.random.default_rng(5))
    b = _restart_order(0, ORDER, _fixture_placements(), FILLS, ORDER, np.random.default_rng(5))
    assert a == b
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_improve.py -k restart_order -v`
Expected: ImportError / FAIL on `_restart_order`.

- [ ] **Step 4: Implement** (in `improve.py`, directly after `shake`):

```python
def _restart_order(k, best_order, best_placements, best_fills, seed_ord, rng):
    """Fresh-basin ordering for restart k (0-based), rotating three diversity
    sources: 0 = straggler-promoted global best (min-fill plate to the front),
    1 = pure random permutation, 2 = jittered difficulty (shake of the seed
    order; shake's moves are placement-independent, so None placements are
    safe). A single-plate global best has no stragglers to promote and falls
    through to the random permutation."""
    mode = k % 3
    if mode == 0 and len(best_fills) >= 2:
        return _move_straggler_promote(best_order, best_placements, best_fills, rng)
    if mode == 2:
        return shake(seed_ord, None, None, rng)
    return [int(i) for i in rng.permutation(len(seed_ord))]
```

- [ ] **Step 5: Run, lint, commit**

Run: `uv run pytest tests/test_improve.py -v` — all PASS.

```bash
uv run ruff format . && uv run ruff check .
git add src/plate_packer/improve.py tests/test_improve.py
git commit -m "feat: restart-seed rotation helper (ADR-018)"
```

---

### Task 3: Epoch-restructured search loop (`restarts`, `straggler_moves`, `restarts_used`)

**Files:**
- Modify: `src/plate_packer/improve.py` (`ImproveResult`, `improve()` signature/docstring/loop)
- Test: `tests/test_improve.py`

**Interfaces:**
- Consumes: `_restart_order` (Task 2), `perturb(..., moves)` and `_MOVES`/`_MOVES_STRAGGLER` (Task 1).
- Produces: `improve(..., restarts=0, straggler_moves=False)`; `ImproveResult.restarts_used: int = 0` (field placed after `plates_dropped`). Task 5 (CLI) relies on both names exactly.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_improve.py`, near the existing ILS tests; `_FakeClock` already exists in the file):

```python
def test_improve_restarts_negative_rejected():
    with pytest.raises(ValueError, match="restarts"):
        improve(PIECES, (6, 6), budget_s=0.0, restarts=-1)


def test_improve_restarts_zero_reports_zero_used():
    res = improve(PIECES, (6, 6), budget_s=60.0, patience=3, min_improvement=10.0)
    assert res.restarts_used == 0


def test_improve_restarts_extend_the_stalled_search():
    # patience=3 with unmeetable min_improvement: an epoch is its opening
    # evaluation plus 3 stalled ones. Base run: 1 initial + 3 = 4. Each
    # restart adds 1 restart evaluation + 3 stalled: 4 + 2 * 4 = 12.
    kwargs = dict(budget_s=60.0, patience=3, min_improvement=10.0)
    base = improve(PIECES, (6, 6), **kwargs)
    res = improve(PIECES, (6, 6), restarts=2, **kwargs)
    assert base.evaluations == 4
    assert res.evaluations == 12
    assert res.restarts_used == 2


def test_improve_restarts_budget_expiry_skips_restarts(monkeypatch):
    monkeypatch.setattr("plate_packer.improve.time.monotonic", _FakeClock(0))
    res = improve(PIECES, (6, 6), budget_s=0.2, patience=10**9, min_improvement=0.0, restarts=5)
    assert res.evaluations == 1
    assert res.restarts_used == 0


def test_improve_restarts_coarse_best_never_worse():
    # Epochs only ADD evaluations after the knob-off stopping point and the
    # global best is monotone, so the best beam coarse fitness cannot regress.
    kwargs = dict(budget_s=60.0, patience=5, min_improvement=10.0, seed=3)
    off = improve(PIECES, (6, 6), **kwargs)
    on = improve(PIECES, (6, 6), restarts=3, **kwargs)
    assert max(c for c, _, _ in on.beam) >= max(c for c, _, _ in off.beam)


def test_improve_restarts_same_seed_same_result():
    kwargs = dict(
        budget_s=60.0, patience=3, min_improvement=10.0, seed=7, restarts=2, straggler_moves=True
    )
    a = improve(PIECES, (6, 6), **kwargs)
    b = improve(PIECES, (6, 6), **kwargs)
    assert a.placements == b.placements
    assert (a.evaluations, a.restarts_used) == (b.evaluations, b.restarts_used)


@pytest.mark.parametrize(
    "flag, expected_table", [(False, "_MOVES"), (True, "_MOVES_STRAGGLER")], ids=["off", "on"]
)
def test_improve_straggler_moves_selects_table(monkeypatch, flag, expected_table):
    # improve() resolves `perturb` from module globals at call time, so a
    # module-attribute spy intercepts (same pattern as the consolidate spies).
    seen = []
    real = improve_mod.perturb

    def spy(order, placements, fills, rng, moves):
        seen.append(moves)
        return real(order, placements, fills, rng, moves)

    monkeypatch.setattr(improve_mod, "perturb", spy)
    improve(PIECES, (6, 6), budget_s=60.0, patience=2, min_improvement=10.0, straggler_moves=flag)
    assert seen
    assert all(m is getattr(improve_mod, expected_table) for m in seen)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_improve.py -k "improve_restarts or straggler_moves_selects" -v`
Expected: FAIL — `improve() got an unexpected keyword argument 'restarts'`.

- [ ] **Step 3: Implement.**

3a. `ImproveResult` — add after `plates_dropped`:

```python
    restarts_used: int = 0  # epoch restarts actually performed (< restarts if budget expired)
```

3b. `improve()` signature — after `consolidate=False,` add:

```python
restarts = (0,)
straggler_moves = (False,)
```

3c. First statements of `improve()` (before `choose = choose or contact_first`):

```python
    if restarts < 0:
        raise ValueError(f"restarts must be >= 0, got {restarts}")
```

3d. Replace the block from `start = time.monotonic()` through the end of the `while` loop with (everything else between stays as-is; note `perturb` gains the `moves` argument and the accept branch now compares against the EPOCH best):

```python
    start = time.monotonic()
    seed_ord = seed_order(pieces, ordering)
    moves = _MOVES_STRAGGLER if straggler_moves else _MOVES

    best_order = seed_ord
    best, best_fit = eval_coarse(best_order)
    evaluations, improvements = 1, 0
    restarts_used = 0
    # Epoch state: the basin being explored. In epoch 1 it coincides with the
    # global best (they start equal and update together), which keeps
    # restarts=0 byte-identical to the single-basin loop: same draws, same
    # accepts, same beam updates.
    epoch_best, epoch_order, epoch_fit = best, best_order, best_fit
    marker, evals_since_marker, fails = epoch_fit, 0, 0
    incumbent = epoch_order
    beam_list = _update_beam([], best_order, best_fit, beam)

    while time.monotonic() - start < budget_s:
        fills = plate_fills(epoch_best, coarse_piece_px, coarse_usable)
        candidate = perturb(incumbent, epoch_best, fills, rng, moves)
        result, fit = eval_coarse(candidate)
        evaluations += 1
        evals_since_marker += 1
        if fit > epoch_fit:
            epoch_best, epoch_order, epoch_fit = result, candidate, fit
            incumbent = candidate
            fails = 0
            beam_list = _update_beam(beam_list, candidate, fit, beam)
            if fit > best_fit:
                best, best_order, best_fit = result, candidate, fit
                improvements += 1
                if on_improve is not None:
                    on_improve(evaluations, max(p.plate for p in best) + 1, best_fit)
            if epoch_fit - marker >= min_improvement:
                marker, evals_since_marker = epoch_fit, 0
        else:
            fails += 1
            if fails >= SHAKE_AFTER:
                incumbent = shake(epoch_order, epoch_best, fills, rng)
                fails = 0
        if evals_since_marker >= patience:
            if restarts_used >= restarts:
                break
            # Restart: fresh basin (ADR-018). The restart ordering is its
            # epoch's opening evaluation -- it counts toward the budget and
            # competes for the beam and the global best like any other.
            best_fills = plate_fills(best, coarse_piece_px, coarse_usable)
            candidate = _restart_order(restarts_used, best_order, best, best_fills, seed_ord, rng)
            restarts_used += 1
            result, fit = eval_coarse(candidate)
            evaluations += 1
            epoch_best, epoch_order, epoch_fit = result, candidate, fit
            incumbent = candidate
            marker, evals_since_marker, fails = fit, 0, 0
            beam_list = _update_beam(beam_list, candidate, fit, beam)
            if fit > best_fit:
                best, best_order, best_fit = result, candidate, fit
                improvements += 1
                if on_improve is not None:
                    on_improve(evaluations, max(p.plate for p in best) + 1, best_fit)
```

3e. The final `return ImproveResult(...)` gains `restarts_used` as the last positional argument (after `plates_dropped`).

3f. Docstring — add a paragraph after the `consolidate=True ...` paragraph:

```text
    restarts (default 0) turns the patience stall into a restart trigger:
    instead of terminating, the search restarts its incumbent from a fresh
    seed ordering -- rotating straggler-promoted global best, pure random
    permutation, and jittered difficulty (_restart_order) -- up to `restarts`
    times before the stall terminates as before. `patience` is therefore
    per-epoch when restarts > 0. Epochs only add evaluations after the point
    where a restarts=0 run would stop, and the coarse global best is monotone
    across epochs, so the coarse outcome never regresses vs. restarts=0 on
    the same seed; the FINE outcome is expected-better but NOT guaranteed
    (new beam entries can displace an ordering that would have won at fine
    resolution). straggler_moves=True adds the straggler-promote operator to
    the perturbation move table (all min-fill-plate pieces to the ordering
    front); False keeps the exact legacy table. restarts_used in the result
    counts restarts actually performed (< restarts when the wall-clock budget
    expires first).
```

- [ ] **Step 4: Run the FULL suite** (byte-identity check: every pre-existing test must pass unmodified)

Run: `uv run pytest -x -q`
Expected: all PASS. If any pre-existing improve test fails, the epoch refactor changed knob-off behavior — fix the loop, do not touch the test.

- [ ] **Step 5: Lint, format, commit**

```bash
uv run ruff format . && uv run ruff check .
git add src/plate_packer/improve.py tests/test_improve.py
git commit -m "feat: epoch-based restarts in the ILS loop (ADR-018)"
```

---

### Task 4: Config knobs `packing.restarts` / `packing.straggler_moves`

**Files:**
- Modify: `src/plate_packer/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `PackConfig.restarts: int = 3`, `PackConfig.straggler_moves: bool = True` — Task 5 threads `cfg.restarts` / `cfg.straggler_moves`; Task 6's completeness test iterates `dataclasses.fields(PackConfig)`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_config.py`, mirroring the nest_alpha/consolidate blocks at the end of the file):

```python
def test_restarts_default():
    assert PackConfig().restarts == 3


def test_restarts_from_toml(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[packing]\nrestarts = 0\n", encoding="utf-8")
    assert load_config(cfg_file).restarts == 0


def test_restarts_negative_rejected(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[packing]\nrestarts = -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="restarts"):
        load_config(cfg_file)


def test_straggler_moves_default():
    assert PackConfig().straggler_moves is True


def test_straggler_moves_from_toml(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[packing]\nstraggler_moves = false\n", encoding="utf-8")
    assert load_config(cfg_file).straggler_moves is False
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_config.py -k "restarts or straggler" -v`
Expected: FAIL — `PackConfig` has no attribute `restarts`.

- [ ] **Step 3: Implement.** In the dataclass, after the `consolidate` field:

```python
    restarts: int = 3  # epoch restarts on search stall; 0 = single-basin ILS (ADR-018)
    straggler_moves: bool = True  # straggler-promote perturbation operator (ADR-018)
```

In `load_config`, after the `consolidate=` line:

```python
restarts = (int(packing.get("restarts", PackConfig.restarts)),)
straggler_moves = (bool(packing.get("straggler_moves", PackConfig.straggler_moves)),)
```

In `_validate`, after the `nest_alpha` check:

```python
    if cfg.restarts < 0:
        raise ValueError("packing.restarts must be >= 0")
```

- [ ] **Step 4: Run, lint, commit**

Run: `uv run pytest tests/test_config.py -v` — all PASS.

```bash
uv run ruff format . && uv run ruff check .
git add src/plate_packer/config.py tests/test_config.py
git commit -m "feat: restarts + straggler_moves config knobs (ADR-018)"
```

---

### Task 5: CLI threading + restart report line

**Files:**
- Modify: `src/plate_packer/cli.py` (the `improve(...)` call ~line 281 and `improve_line` ~line 307)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `cfg.restarts` / `cfg.straggler_moves` (Task 4), `ImproveResult.restarts_used` (Task 3).
- Produces: the improve summary line ends with `, restarts {restarts_used}/{cfg.restarts}` — it is echoed AND lands in `report.txt` (the same string is appended to both, as today).

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_cli.py` (the threading test mirrors `test_pack_threads_consolidate_to_improve`; `_write_pieces`/`_setup`/`runner` already exist in the file):

```python
def test_pack_threads_restart_knobs_to_improve(tmp_path, monkeypatch):
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nrestarts = 1\nstraggler_moves = false\n", encoding="utf-8")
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
    assert seen["restarts"] == 1
    assert seen["straggler_moves"] is False


def test_pack_report_contains_restart_summary(tmp_path, monkeypatch):
    src = _setup(tmp_path, monkeypatch)
    result = runner.invoke(app, ["pack", str(src), "--budget", "1"])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "plates" / "report.txt").read_text(encoding="utf-8")
    assert ", restarts " in report
    assert ", restarts " in result.output
```

Also EXTEND the existing `test_pack_budget_zero_is_plain_greedy` with one line at the end (the only permitted edit to an existing test in this plan):

```python
    assert "restarts" not in result.output
```

(Check the test's existing asserts first — it already proves the improve line is absent on budget 0; this pins the new fragment too. Before relying on `_setup`/`runner`, read their definitions at the top of `tests/test_cli.py` — `_setup` chdirs into `tmp_path` so the default output dir is `tmp_path / "plates"`.)

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_cli.py -k "restart" -v`
Expected: `test_pack_threads_restart_knobs_to_improve` FAILS with KeyError `'restarts'`; the report test FAILS on the missing fragment.

- [ ] **Step 3: Implement.** In the `improve(...)` call, after `consolidate=cfg.consolidate,`:

```python
restarts = (cfg.restarts,)
straggler_moves = (cfg.straggler_moves,)
```

Replace the `improve_line = (...)` assignment with:

```python
        improve_line = (
            f"improvement: {res_improve.evaluations} evaluations, "
            f"{res_improve.improvements} improvements, "
            f"fitness {res_improve.fitness_initial:.4f} -> {res_improve.fitness_final:.4f}, "
            f"restarts {res_improve.restarts_used}/{cfg.restarts}"
        )
```

- [ ] **Step 4: Run, lint, commit**

Run: `uv run pytest tests/test_cli.py -v` — all PASS (including the extended budget-zero test).

```bash
uv run ruff format . && uv run ruff check .
git add src/plate_packer/cli.py tests/test_cli.py
git commit -m "feat: thread restart knobs through CLI, report restarts used (ADR-018)"
```

---

### Task 6: `docs/configuration.md` + completeness test + README link

**Files:**
- Create: `docs/configuration.md`
- Create: `tests/test_docs.py`
- Modify: `README.md` (Development section)

**Interfaces:**
- Consumes: `PackConfig` with all 26 fields (Tasks 4 done first).
- Produces: the doc every future knob must be added to; the test that enforces it.

- [ ] **Step 1: Write the failing test** (`tests/test_docs.py`, new file):

```python
"""docs/configuration.md is the single-source config-knob reference: every
PackConfig field must appear in it (ADR-018)."""

import dataclasses
from pathlib import Path

import pytest

from plate_packer.config import PackConfig

DOC = Path(__file__).resolve().parents[1] / "docs" / "configuration.md"


@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(PackConfig)])
def test_config_field_documented(name):
    assert name in DOC.read_text(encoding="utf-8"), (
        f"PackConfig.{name} is missing from docs/configuration.md"
    )
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_docs.py -v`
Expected: FAIL (FileNotFoundError — the doc does not exist yet).

- [ ] **Step 3: Write `docs/configuration.md`** with exactly this content:

````markdown
# Configuration Reference

All knobs live in `config.toml` (or a file passed via `plate-packer pack
--config`). **Every key is optional**: a missing file or missing key falls
back to the default below; unknown keys are ignored. Values are validated on
load — a bad value fails fast with the messages noted per knob.

**Single-source rule:** this file documents every `PackConfig` field.
`tests/test_docs.py` fails CI if a knob is added without documenting it here.

**Library-vs-config layering:** the search knobs `nest_alpha`,
`consolidate`, `restarts`, and `straggler_moves` default OFF/0 in the
library API (`pack()`, `improve()`) and ON here — library callers opt in
explicitly; the CLI opts in via this config.

## `[printer]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `plate_mm` | `[float, float]` | `[197.0, 122.0]` | two positive numbers | Usable build-plate size in mm, `[width (X), depth (Y)]`. Default: Anycubic Photon Mono X 6K. |
| `build_height_mm` | float | `245.0` | > 0 | Maximum print height. Taller pieces are hard per-piece errors before packing starts (never mysterious spillover). |

## `[packing]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `working_res_mm` | float | `0.1` | integer multiple of the canonical cache resolution 0.05 | Raster resolution (mm/px) the packer works at. Cached footprints are stored at 0.05 mm/px and downsampled on load (ADR-009). |
| `spacing_mm` | float | `1.0` | >= 0 | True minimum gap between pieces, applied by dilation at load time (ADR-010); the packer itself is margin-unaware. Bump for beefier supports. |
| `edge_margin_mm` | float | `0.0` | >= 0 | Dead border of the plate masked off as unusable. |
| `rotations` | int | `8` | >= 1 | **Legacy.** Uniform rotation count for direct library `pack(rotations=)` calls; the CLI ignores it — the CLI's rotation set is shape-aware angles (`angle_cap`, `min_edge_frac`) unioned with the `safety_grid` backstop (ADR-012). |
| `improve_budget_s` | float | `2700.0` | >= 0 | Wall-clock budget for the coarse ordering search. `0` = plain greedy (no search). Fine refinement afterwards is NOT budgeted: total runtime is roughly budget + (beam+1) fine packs. |
| `min_improvement` | float | `0.005` | >= 0 | Cumulative coarse-fitness gain that resets the stall marker; smaller values make the search more patient with slow progress. |
| `patience` | int | `30` | >= 1 | Coarse evaluations without `min_improvement` gain before the search stalls. With `restarts > 0` the stall triggers a restart instead of stopping, so patience is per-epoch (ADR-018). |
| `seed` | int | `0` | — | RNG seed for the ordering search. Deterministic per seed when the stall stop fires before the budget (see key_facts.md). |
| `placement` | str | `"contact"` | `"contact"` or `"bottom_left"` | Placement heuristic: highest-contact anchor, or lowest-then-leftmost. |
| `coarse_res_mm` | float | `0.4` | integer multiple of `working_res_mm`, >= it | Resolution of the coarse search raster. Coarse masks are conservative supersets, so coarse-legal implies fine-legal (ADR-012). |
| `beam` | int | `5` | >= 1 | Number of best distinct orderings re-packed at fine resolution after the coarse search. |
| `angle_cap` | int | `12` | >= 1 | Maximum shape-aware rotation candidates per piece (ADR-012). |
| `min_edge_frac` | float | `0.1` | in (0, 1] | Minimum fraction of a piece's outline an edge must span to nominate its angle (ADR-012). |
| `safety_grid` | int | `16` | >= 0 | Uniform-rotation backstop unioned with the shape-aware angles; `0` disables (ADR-012). |
| `edge_contact_weight` | float | `1.0` | >= 0 | Weight of plate-border pixels in the contact score; > 1 favors hugging the plate edge. |
| `nest_alpha` | float | `0.5` | in [0, 1] | Anchor-score blend on the raft-fusion path: `(1-a)*contact + a*nesting`. `0` = pure contact scoring (ADR-016). |
| `consolidate` | bool | `true` | — | Beam-aware last-plate consolidation post-pass: every fine candidate is consolidated and the winner is chosen plate-count-first (ADR-017). |
| `restarts` | int | `3` | >= 0 | Epoch restarts on search stall: instead of stopping, restart from a fresh ordering (rotating straggler-promoted best, random permutation, jittered difficulty). `0` = single-basin ILS (ADR-018). |
| `straggler_moves` | bool | `true` | — | Adds the straggler-promote perturbation (all min-fill-plate pieces to the ordering front) to the search's move table (ADR-018). |
| `ordering` | str | `"difficulty"` | `"difficulty"` or `"area"` | Greedy seed order: area x elongation descending, or legacy largest-area-first. |
| `support_aware` | bool | `false` | — | Opt-in: pack on the base-excluded `model_body` footprint, recovering interior concavity; enables raft-fusion nesting (ADR-013, ADR-015). |
| `support_cut_cap_mm` | float | `3.0` | > 0 | Base-cut detector search window AND the hard ceiling of the raft-fusion zone — geometry above it never overlaps (ADR-014, ADR-015). |

## `[paths]`

| key | type | default | constraints | meaning |
|-----|------|---------|-------------|---------|
| `footprints_dir` | path | `footprints` | — | Content-addressed footprint cache (shared with stl_curator, ADR-009). |
| `output_dir` | path | `plates` | — | Where `plate_NN.stl` and `report.txt` land. |
````

- [ ] **Step 4: Link from README.** In `README.md`, change the last line of the Development section from:

```markdown
Project knowledge (ADRs, bug log, key facts) lives in [docs/project_notes/](docs/project_notes/).
```

to:

```markdown
All config knobs are documented in [docs/configuration.md](docs/configuration.md).
Project knowledge (ADRs, bug log, key facts) lives in [docs/project_notes/](docs/project_notes/).
```

- [ ] **Step 5: Run, lint, commit**

Run: `uv run pytest tests/test_docs.py -v` — 26 PASS (one per field).

```bash
uv run ruff format . && uv run ruff check .
git add docs/configuration.md tests/test_docs.py README.md
git commit -m "docs: single-source configuration reference + completeness test (ADR-018)"
```

---

### Task 7: Project notes (ADR-018, work log, key facts)

**Files:**
- Modify: `docs/project_notes/decisions.md` (append ADR-018 AFTER ADR-017 — additions only)
- Modify: `docs/project_notes/issues.md` (append work-log entry)
- Modify: `docs/project_notes/key_facts.md` (append knob bullets + single-source rule)

**Anti-clobber procedure (mandatory — a docs subagent once replaced ADR-015 while inserting ADR-016):** before editing, run `grep -c "^## ADR-" docs/project_notes/decisions.md` and note the count N. After editing, the count must be N+1 and `git diff --numstat docs/project_notes/decisions.md` must show 0 deletions. Same additions-only check for the other two files.

- [ ] **Step 1: Append ADR-018 to `decisions.md`** (match the file's existing entry style; date 2026-08-09). Content — the spec (`docs/superpowers/specs/2026-08-09-search-diversity-restarts-design.md`) is authoritative if this draft drifts:

```markdown
## ADR-018: Epoch-based restarts + straggler-first perturbation (2026-08-09)

- **Context:** patience-500 diagnostic showed the single-basin ILS cannot
  reach 3 plates on the Tome corpus (491 evals, no change) — the incumbent
  only ever perturbs/shakes around the best-known ordering, so move
  structure, not effort, was the constraint.
- **Decision:** (1) the `patience` stall becomes a restart trigger: the
  incumbent restarts from a fresh ordering — rotating straggler-promoted
  global best, pure random permutation, jittered difficulty — up to
  `packing.restarts` times (default 3; per-epoch patience). Global
  best/beam/improvements semantics unchanged; perturbation and shake work
  against the epoch best. (2) new `_move_straggler_promote` operator (all
  min-fill-plate pieces to the ordering front, shuffled) in a second move
  table gated by `packing.straggler_moves` (default true). Library defaults
  off/0; knob-off byte-identical (pinned).
- **Guarantee:** coarse global best is monotone vs. restarts=0 on the same
  seed (epochs only add evaluations). The FINE outcome is expected-better
  but NOT guaranteed — new beam entries can displace an ordering that would
  have won at fine resolution.
- **Also:** `docs/configuration.md` is the single-source knob reference,
  enforced by tests/test_docs.py (every PackConfig field must appear).
```

- [ ] **Step 2: Append to `issues.md`** (top or wherever entries chronologically go — read the file's convention first):

```markdown
## SEARCH-DIVERSITY (2026-08-09)

- ADR-018: epoch restarts (`packing.restarts=3`) + straggler-promote move
  (`packing.straggler_moves=true`) in improve.py's ILS; knob-off
  byte-identical. `ImproveResult.restarts_used`; CLI line gains
  `restarts used/configured`.
- docs/configuration.md added (all 26 knobs), enforced by tests/test_docs.py.
- Baseline: pending post-merge user run on the 30-piece Tome set — target 3
  plates from the 4-plate plateau (52.2/62.6/62.3/12.9%); A/B each knob off.
  Escalation if still 4 plates: ejection chains (consolidate() is the commit
  mechanism), then 2.5D Z-banding.
```

- [ ] **Step 3: Append to `key_facts.md`** (knob bullets near the other packing knobs; rule bullet wherever conventions live — read the file first):

```markdown
- `packing.restarts` (default 3, >= 0): epoch restarts on stall; patience is
  per-epoch when > 0; library default 0 (ADR-018).
- `packing.straggler_moves` (default true): straggler-promote perturbation
  operator; library default False (ADR-018).
- docs/configuration.md is the single-source config-knob reference —
  tests/test_docs.py fails CI if a PackConfig field is missing from it.
```

- [ ] **Step 4: Verify additions-only, run full suite, commit**

```bash
grep -c "^## ADR-" docs/project_notes/decisions.md   # must be old count + 1
git diff --numstat docs/project_notes/                # 0 deletions on all three files
uv run pytest -q && uv run ruff format . && uv run ruff check .
git add docs/project_notes/
git commit -m "docs: ADR-018 + work log + key facts (search diversity)"
```

---

## Self-Review (done at plan time)

- **Spec coverage:** epoch loop → Task 3; rotation → Task 2; move/table → Task 1; knobs → Task 4; CLI line → Task 5; configuration.md + test + README → Task 6; ADR/notes → Task 7. Baseline is post-merge (user-run), per spec.
- **Placeholder scan:** none — all code, doc content, and ADR text are verbatim.
- **Type consistency:** `_restart_order(k, best_order, best_placements, best_fills, seed_ord, rng)` matches its Task 3 call site (`_restart_order(restarts_used, best_order, best, best_fills, seed_ord, rng)`); `perturb(..., moves)` positional call matches Task 1's signature; `restarts_used` field name consistent across Tasks 3/5/7.
- **Eval-count arithmetic** (Task 3 test): initial 1 + 3 stalled = 4; each restart adds 1 opening + 3 stalled; 4 + 2×4 = 12 — traced against the loop code (restart evals do not increment `evals_since_marker`; `min_improvement=10.0` is never met so accepts never reset the marker). Implementer must still probe-verify on the real fixture before asserting.
