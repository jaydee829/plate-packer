# Last-Plate Consolidation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A beam-aware consolidation post-pass that drops underfilled last plates: `consolidate()` re-places each last-plate piece onto earlier plates (all-or-nothing per round, looping), improve() applies it to every fine candidate and selects by plate count first, gated by `packing.consolidate` (default on).

**Architecture:** `consolidate()` lives in `packer.py` and consumes the existing reviewed primitives (`_best_spot_bounded`, `contact_ring`, the four-grid update rules) — legality and scoring are untouched. improve() consolidates each fine candidate and picks `max` by `(−plates, fitness)`; `ImproveResult` gains `plates_dropped`. Budget-0 CLI paths do NOT run the pass: greedy output is provably consolidation-tight (spec: greedy-tightness theorem) — a test pins that converse.

**Tech Stack:** Python 3.11+, numpy, pytest. Spec: `docs/superpowers/specs/2026-08-08-last-plate-consolidation-design.md`.

## Global Constraints

- `PackConfig.consolidate: bool = True`, TOML `packing.consolidate`, plain bool coercion (no validation clause). Library default in `improve()` is **False** (config supplies True) — same layering as `nest_alpha`.
- `consolidate()` must not modify legality or scoring: it calls `_best_spot_bounded` as-is. Never touch `legal = ...` expressions or the scoring block.
- All-or-nothing per round on scratch state: a failed round returns the input placements untouched; a successful round loops on the new last plate.
- First-fit plate order (0..L−1), pieces attempted in decreasing full-mask area.
- `boundary=None` mode: full variants = the body variants (every piece non-fused) — no separate code path.
- Case-driven tests parametrized, one atomic case per id — never loops inside a test body. Unit fixtures use `choose=bottom_left` for probe-free determinism except where the scoring path is deliberately exercised.
- Run tests `uv run pytest tests/<file> -q`; full suite + `uv run ruff check . ; uv run ruff format --check .` before each commit.
- Branch `feat/last-plate-consolidation` (created; spec committed).

---

### Task 1: Config knob `consolidate`

**Files:**
- Modify: `src/plate_packer/config.py` (field after `nest_alpha` ~line 32, loader after `nest_alpha=` ~line 68)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `PackConfig.consolidate: bool = True`; TOML key `packing.consolidate`. Task 4 consumes `cfg.consolidate`.

- [ ] **Step 1: Write the failing tests** (mirror the `support_aware` bool-knob tests already in the file):

```python
def test_consolidate_default():
    assert PackConfig().consolidate is True


def test_consolidate_from_toml(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[packing]\nconsolidate = false\n", encoding="utf-8")
    assert load_config(cfg_file).consolidate is False
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_config.py -q -k consolidate`
Expected: FAIL — no attribute `consolidate`.

- [ ] **Step 3: Implement**

Field, after `nest_alpha`:

```python
    consolidate: bool = True  # beam-aware last-plate consolidation post-pass (ADR-017)
```

Loader, after the `nest_alpha=` entry:

```python
consolidate = (bool(packing.get("consolidate", PackConfig.consolidate)),)
```

No `_validate` clause (bool knob, like `support_aware`).

- [ ] **Step 4: Run tests** — `uv run pytest tests/test_config.py -q` → all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/config.py tests/test_config.py
git commit -m "feat: packing.consolidate config knob (default on)"
```

---

### Task 2: `consolidate()` in packer.py

**Files:**
- Modify: `src/plate_packer/packer.py` (new function after `_pack_bounded`, ~line 290)
- Test: `tests/test_packer.py`

**Interfaces:**
- Consumes: `_best_spot_bounded`, `contact_ring`, `Placement`, `bottom_left`/`contact_first`.
- Produces: `consolidate(placements, prerotated, boundary, border, choose=None, edge_weight=1.0, nest_alpha=0.0) -> tuple[list[Placement], int]` — returns (possibly-new placements sorted by piece, number of plates dropped). Task 3 consumes it.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_packer.py` (uses the existing `_paired_variants` helper at ~line 478; import `consolidate` and `bottom_left` from `plate_packer.packer`). Hand-built placements — geometry chosen so `bottom_left` makes every expected anchor exact without probes (first legal anchor in row-major order):

```python
def _blocks(*widths):
    """Single-angle variant dicts for 10-row blocks of the given widths."""
    return [{0.0: np.ones((10, w), np.uint8)} for w in widths]


def _pl(piece, plate, row, col):
    return Placement(piece, plate, row, col, 0.0, 0.0)


def test_consolidate_moves_last_plate_singleton():
    """A 10x8 straggler on plate 1 fits plate 0's free right half: one round,
    one plate dropped, bottom_left lands it at the first legal anchor (0, 20)."""
    prerot = _blocks(20, 8)
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=bottom_left
    )
    assert dropped == 1
    assert [(p.piece, p.plate, p.row, p.col) for p in out] == [(0, 0, 0, 0), (1, 0, 0, 20)]


def test_consolidate_all_or_nothing_aborts_round():
    """Two stragglers on plate 1; the 8-wide fits plate 0 (cols 20-27) but the
    6-wide then has only 2 columns left -> the whole round aborts and the
    input placements come back untouched."""
    prerot = _blocks(20, 8, 6)
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0), _pl(2, 1, 0, 8)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=bottom_left
    )
    assert dropped == 0
    assert out == placements


def test_consolidate_collapses_multiple_rounds():
    """Three plates collapse 3 -> 1: round one moves the 10x6 (plate 2) to
    plate 0 cols 12-17, round two moves the 10x8 (plate 1) to cols 18-25."""
    prerot = _blocks(12, 8, 6)
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0), _pl(2, 2, 0, 0)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=bottom_left
    )
    assert dropped == 2
    assert [(p.piece, p.plate, p.col) for p in out] == [(0, 0, 0), (1, 0, 18), (2, 0, 12)]


@pytest.mark.parametrize(
    ("body_cols", "expected_plates"),
    [
        pytest.param((0, 4), 1, id="fused-body-nests-over-raft"),
        pytest.param(None, 2, id="nonfused-full-collides-stays"),
    ],
)
def test_consolidate_respects_fusion_legality(body_cols, expected_plates):
    """Straggler whose only earlier-plate anchor overlaps a placed fused full:
    legal (and taken) iff the straggler is itself fused with a disjoint body.
    body_cols=None -> body == full -> non-fused -> strict full-shadow -> stays."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    av, af = _paired_variants(full, a_body, [0.0])
    if body_cols is None:
        gv, gf = _paired_variants(full, full, [0.0])
    else:
        g_body = np.zeros((20, 20), np.uint8)
        g_body[:, body_cols[0] : body_cols[1]] = 1
        gv, gf = _paired_variants(full, g_body, [0.0])
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0)]
    out, dropped = consolidate(
        placements, [av, gv], [af, gf], np.zeros((20, 20), np.uint8), choose=bottom_left
    )
    assert max(p.plate for p in out) + 1 == expected_plates
    assert dropped == (1 if expected_plates == 1 else 0)


def test_consolidate_greedy_output_is_tight():
    """Greedy-tightness converse pin (spec theorem): a piece pack() spilled had
    no legal earlier anchor at placement time and plates only fill afterwards,
    so consolidating fresh pack() output must be a no-op. Three 10x8 blocks on
    a (10, 20) plate: two fit plate 0, the third spills and must stay spilled."""
    pieces = [np.ones((10, 8), np.uint8)] * 3
    prerot = [{0.0: p} for p in pieces]
    placements = pack(pieces, (10, 20), prerotated=prerot, order=[0, 1, 2], validate=False)
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 20), np.uint8), choose=bottom_left
    )
    assert dropped == 0
    assert out == placements


def test_consolidate_single_plate_is_noop():
    prerot = _blocks(8)
    placements = [_pl(0, 0, 0, 0)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=bottom_left
    )
    assert dropped == 0
    assert out == placements
```

Sanity-check the multi-round expectation before asserting (probe): round one's
last plate is index 2 (the 6-wide), landing at plate 0 col 12 (first legal after
the 12-wide); round two moves the 8-wide to col 18 (after 12+6). If a probe run
disagrees, trust the probe and fix literals + docstrings.

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_packer.py -q -k consolidate`
Expected: FAIL — ImportError (`consolidate` not defined).

- [ ] **Step 3: Implement**

In `src/plate_packer/packer.py`, after `_pack_bounded`:

```python
def consolidate(
    placements,
    prerotated,
    boundary,
    border,
    choose=None,
    edge_weight=1.0,
    nest_alpha=0.0,
):
    """Last-plate consolidation post-pass (ADR-017). Repeatedly try to move
    every piece of the last plate onto earlier plates using the same legality
    and scoring as packing (_best_spot_bounded); commit a round only if ALL
    of them relocate (all-or-nothing on scratch state), then repeat on the
    new last plate. Returns (placements sorted by piece, plates dropped).

    Never worsens: output is the input piece set on <= the input plate count,
    every move re-verified by the packing legality maps. On pure greedy
    output the pass is provably a no-op (a spilled piece had no legal earlier
    anchor when placed, and plates only gain occupancy afterwards) -- it
    exists for layouts with slack, e.g. improve()'s realized-coarse
    candidates. boundary=None treats every piece as non-fused (full = body),
    reproducing single-mask legality."""
    if not 0.0 <= nest_alpha <= 1.0:
        raise ValueError(f"nest_alpha must be in [0, 1], got {nest_alpha}")
    choose = choose or contact_first
    fullvars = boundary if boundary is not None else prerotated
    fused = [
        any(not np.array_equal(fullvars[i][a], prerotated[i][a]) for a in prerotated[i])
        for i in range(len(prerotated))
    ]
    area = [int(next(iter(fullvars[i].values())).sum()) for i in range(len(prerotated))]
    plate_shape = border.shape
    current = list(placements)
    dropped = 0
    while True:
        last = max(p.plate for p in current)
        if last == 0:
            break
        keep = [p for p in current if p.plate != last]
        movers = sorted(
            (p for p in current if p.plate == last), key=lambda p: area[p.piece], reverse=True
        )
        body_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        full_nf_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        full_all_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        fused_full_g = [np.zeros(plate_shape, np.uint8) for _ in range(last)]
        for p in keep:
            body = prerotated[p.piece][p.angle]
            full = fullvars[p.piece][p.angle]
            if fused[p.piece]:
                body_g[p.plate][p.row : p.row + body.shape[0], p.col : p.col + body.shape[1]] |= (
                    body
                )
                fused_full_g[p.plate][
                    p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]
                ] |= full
            else:
                full_nf_g[p.plate][
                    p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]
                ] |= full
            full_all_g[p.plate][p.row : p.row + full.shape[0], p.col : p.col + full.shape[1]] |= (
                full
            )
        moved = []
        for p in movers:
            rings = (
                {a: contact_ring(m) for a, m in prerotated[p.piece].items()}
                if getattr(choose, "uses_contact", False)
                else None
            )
            target = plate_idx = None
            for idx in range(last):
                target = _best_spot_bounded(
                    body_g[idx],
                    full_nf_g[idx],
                    full_all_g[idx],
                    fused_full_g[idx],
                    fused[p.piece],
                    border,
                    prerotated[p.piece],
                    fullvars[p.piece],
                    rings,
                    choose,
                    edge_weight,
                    nest_alpha,
                )
                if target:
                    plate_idx = idx
                    break
            if target is None:
                # Round fails: keep the LAST COMMITTED state (earlier rounds'
                # successes survive); this round's moves lived only in
                # moved/scratch grids and are discarded.
                return sorted(current, key=lambda p: p.piece), dropped
            (row, col), angle, score = target
            body = prerotated[p.piece][angle]
            full = fullvars[p.piece][angle]
            if fused[p.piece]:
                body_g[plate_idx][row : row + body.shape[0], col : col + body.shape[1]] |= body
                fused_full_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= (
                    full
                )
            else:
                full_nf_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
            full_all_g[plate_idx][row : row + full.shape[0], col : col + full.shape[1]] |= full
            moved.append(Placement(p.piece, plate_idx, row, col, angle, score))
        current = sorted(keep + moved, key=lambda p: p.piece)
        dropped += 1
    return sorted(current, key=lambda p: p.piece), dropped
```

The round-failure return is the subtlest line in the function: it must return
the LAST COMMITTED state (`current`), never the original input — otherwise a
failed round 2 would silently throw away round 1's success. Pin it with this
test (write it alongside the others in Step 1):

```python
def test_consolidate_keeps_earlier_rounds_when_a_later_round_fails():
    """Round one drops plate 2 (10x6 -> plate 0); round two cannot move the
    10x14 from plate 1 (only 12 free columns remain) -> result keeps round
    one's success: 2 plates, dropped == 1."""
    prerot = _blocks(12, 14, 6)
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0), _pl(2, 2, 0, 0)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=bottom_left
    )
    assert dropped == 1
    assert max(p.plate for p in out) == 1
    assert next(p for p in out if p.piece == 2).plate == 0
```

(Probe the geometry: plate (10, 30); round 1 last plate = 2, 6-wide moves to
col 12; round 2 last = 1, 14-wide needs 14 contiguous columns but only
30 − 12 − 6 = 12 remain → fails → keep round 1.)

- [ ] **Step 4: Run the new tests, then the whole file**

Run: `uv run pytest tests/test_packer.py -q`
Expected: all PASS (nothing existing touched).

- [ ] **Step 5: Full suite + lint, commit**

```bash
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
git add src/plate_packer/packer.py tests/test_packer.py
git commit -m "feat: consolidate() last-plate post-pass (all-or-nothing rounds, fusion-aware)"
```

---

### Task 3: Beam-aware integration in improve()

**Files:**
- Modify: `src/plate_packer/improve.py` (import ~line 10-16, `ImproveResult` ~line 23, signature ~line 212, candidate selection ~lines 399-431)
- Test: `tests/test_improve.py`

**Interfaces:**
- Consumes: `consolidate()` (Task 2), imported as `from plate_packer.packer import ... consolidate as _consolidate` (alias avoids shadowing by the new bool parameter).
- Produces: `improve(..., nest_alpha=0.0, consolidate=False, ...)`; `ImproveResult.plates_dropped: int = 0` (field appended after `beam`); winner selected by `(−plates, fitness)` over per-candidate-consolidated placements. Task 4 consumes both.

- [ ] **Step 1: Write the failing tests**

In `tests/test_improve.py` (reuse its existing small-fixture style; `import plate_packer.improve as improve_mod` for monkeypatching):

```python
def test_improve_consolidate_calls_pass_once_per_candidate(monkeypatch):
    """Plumbing: with the knob on, the consolidation pass runs on every fine
    candidate (budget 0 -> seed's fine re-pack + realized-coarse = 2 calls);
    with it off, never. The fake is identity, so results are unchanged."""
    calls = []

    def fake(placements, *args, **kwargs):
        calls.append(1)
        return placements, 0

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    pieces = [np.ones((10, 8), np.uint8), np.ones((10, 6), np.uint8)]
    improve_mod.improve(pieces, (10, 30), budget_s=0.0, consolidate=True)
    assert len(calls) == 2
    calls.clear()
    improve_mod.improve(pieces, (10, 30), budget_s=0.0, consolidate=False)
    assert calls == []


def test_improve_consolidate_selects_by_plate_count_first(monkeypatch):
    """Selection: a fake that 'consolidates' only the second candidate (all
    pieces to plate 0) must win even against a higher-fitness rival, and its
    drop count surfaces in ImproveResult.plates_dropped."""
    n = {"i": 0}

    def fake(placements, *args, **kwargs):
        n["i"] += 1
        if n["i"] == 2:
            squashed = [Placement(p.piece, 0, p.row, p.col, p.angle, p.contact) for p in placements]
            return squashed, 1
        return placements, 0

    monkeypatch.setattr(improve_mod, "_consolidate", fake)
    # Two pieces that genuinely spill to 2 plates so an unconsolidated
    # candidate can never be 1-plate on its own:
    pieces = [np.ones((10, 18), np.uint8), np.ones((10, 18), np.uint8)]
    res = improve_mod.improve(pieces, (10, 30), budget_s=0.0, consolidate=True)
    assert max(p.plate for p in res.placements) == 0
    assert res.plates_dropped == 1
    assert res.fitness_final >= res.fitness_initial
```

(`Placement` import from `plate_packer.packer` if not already in the file.
NOTE the fake's squashed placements overlap physically — fine for plumbing
tests: improve only recomputes fills/fitness, it does not re-verify, and the
real `consolidate` is unit-tested for legality in Task 2.)

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_improve.py -q -k consolidate`
Expected: FAIL — no attribute `_consolidate` / unexpected kwarg.

- [ ] **Step 3: Implement**

Import (top of improve.py, extend the existing packer import):

```python
from plate_packer.packer import ..., consolidate as _consolidate
```

`ImproveResult`: append after `beam`:

```python
    plates_dropped: int = 0  # by the consolidation pass, for the returned winner
```

`improve()` signature: add `consolidate=False` directly after `nest_alpha=0.0`. Docstring, after the nest_alpha paragraph:

```python
    consolidate=True runs the last-plate consolidation pass (ADR-017) on
    every fine candidate and selects the winner by plate count first,
    fitness second; plates_dropped reports the winner's drops. Off (default)
    preserves pure fitness selection.
```

Selection block — replace lines 410-431 region as follows (keep `fine_candidates` itself unchanged):

```python
seed_cands = fine_candidates(seed_ord)


def _post(cands):
    # Consolidation applies uniformly to every fine candidate; fitness is
    # recomputed on the consolidated placements. (plates, fitness, drops)
    out = []
    for res, fit in cands:
        drops = 0
        if consolidate:
            res, drops = _consolidate(
                res,
                fine_prerot,
                fine_bound,
                empty_fine,
                choose=choose,
                edge_weight=edge_contact_weight,
                nest_alpha=nest_alpha,
            )
            if drops:
                fit = falkenauer(plate_fills(res, fine_piece_px, fine_usable))
        out.append((res, fit, drops))
    return out


seed_post = _post(seed_cands)
fitness_initial = seed_post[0][1]  # seed fine re-pack (consolidated): the baseline

# Knob off must preserve today's pure-fitness selection byte-for-byte;
# plate-count-first ranking exists only when consolidation is active.
if consolidate:
    key = lambda c: (-(max(p.plate for p in c[0]) + 1), c[1])  # noqa: E731
else:
    key = lambda c: c[1]  # noqa: E731

all_cands = list(seed_post)
beam_out = []
for coarse_fit, order in beam_list:
    if order == seed_ord:
        cands = seed_post
    else:
        cands = _post(fine_candidates(order))
        all_cands.extend(cands)
    best_res, best_fit, _ = max(cands, key=key)
    beam_out.append((coarse_fit, best_fit, max(p.plate for p in best_res) + 1))

placements, fitness_final, plates_dropped = max(all_cands, key=key)
beam_out.sort(key=lambda t: -t[1])

return ImproveResult(
    placements,
    evaluations,
    improvements,
    fitness_initial,
    fitness_final,
    beam_out,
    plates_dropped,
)
```

Notes for the implementer:
- The gated `key` is load-bearing: with the knob off the selection must remain
  pure fitness (`c[1]`) so existing behavior is byte-identical — the existing
  improve tests pin this (they run with the default False). Never rank by
  plate count when `consolidate` is False.
- `fitness_initial` note: the seed's fine re-pack is greedy output, so the
  pass is a provable no-op on it (spec theorem) — `fitness_initial` is
  numerically identical with the knob on or off.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_improve.py -q && uv run pytest -q`
Expected: all PASS (existing improve tests exercise knob-off and must be untouched).

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/improve.py tests/test_improve.py
git commit -m "feat: improve() consolidates every fine candidate, selects plate-count-first"
```

---

### Task 4: CLI wiring + report line

**Files:**
- Modify: `src/plate_packer/cli.py` (improve call ~line 280-303; `improve_line` block ~line 304-308)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `cfg.consolidate` (Task 1), `improve(..., consolidate=)` + `ImproveResult.plates_dropped` (Task 3).
- Produces: improve call passes `consolidate=cfg.consolidate`; after the `improvement: ...` summary line the CLI echoes `consolidation: dropped N plate(s)` or `consolidation: no plates dropped` (improve path only, knob on only). Budget-0 paths unchanged (greedy-tight, see spec).

- [ ] **Step 1: Write the failing tests** (same spy/fixture machinery as the nest_alpha CLI tests — `_write_pieces`, `CliRunner`, `app`, `import plate_packer.cli as cli_mod`):

```python
def test_pack_threads_consolidate_to_improve(tmp_path, monkeypatch):
    import plate_packer.cli as cli_mod

    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text("[packing]\nconsolidate = false\n", encoding="utf-8")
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
    assert seen["consolidate"] is False


@pytest.mark.parametrize(
    ("toml", "expect_line"),
    [
        pytest.param("[packing]\n", True, id="default-on-line-present"),
        pytest.param("[packing]\nconsolidate = false\n", False, id="off-line-absent"),
    ],
)
def test_pack_consolidation_report_line(tmp_path, toml, expect_line):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml, encoding="utf-8")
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
    assert ("consolidation:" in result.output) is expect_line


def test_pack_budget0_has_no_consolidation_line(tmp_path):
    stl_dir = tmp_path / "stls"
    _write_pieces(stl_dir, 2)
    result = CliRunner().invoke(
        app,
        [
            "pack",
            str(stl_dir),
            "--footprints-dir",
            str(tmp_path / "fp"),
            "--out",
            str(tmp_path / "out"),
            "--budget",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "consolidation:" not in result.output
```

(The tiny 2-piece fixture packs onto one plate and is greedy output anyway, so
the on-line reads `consolidation: no plates dropped` — the tests assert line
presence/absence, not drop counts.)

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_cli.py -q -k consolidat`
Expected: FAIL — `KeyError: 'consolidate'` and missing line.

- [ ] **Step 3: Implement**

In the `improve(...)` call, after `nest_alpha=cfg.nest_alpha,`:

```python
consolidate = (cfg.consolidate,)
```

In the summary block after `improve_line = (...)` is built, extend it (keep one echo path; simplest is a second variable echoed right after `improve_line`):

```python
        consolidation_line = None
        if cfg.consolidate:
            n = res_improve.plates_dropped
            consolidation_line = (
                f"consolidation: dropped {n} plate(s)" if n else "consolidation: no plates dropped"
            )
```

and where `improve_line` is echoed (~line 361-362):

```python
    if improve_line:
        typer.echo(improve_line)
    if consolidation_line:
        typer.echo(consolidation_line)
```

(`consolidation_line = None` must be initialized alongside `improve_line = None`
before the budget branch so the budget-0 paths skip it.)

- [ ] **Step 4: Run tests** — `uv run pytest tests/test_cli.py -q && uv run pytest -q` → all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/plate_packer/cli.py tests/test_cli.py
git commit -m "feat: CLI threads packing.consolidate; consolidation report line"
```

---

### Task 5: Project docs (ADR-017 + key facts)

**Files:**
- Modify: `docs/project_notes/decisions.md`, `docs/project_notes/key_facts.md`

**Interfaces:** none (docs only). issues.md deferred to the pre-merge turn. CRITICAL, learned the hard way last cycle: ADR entries are APPENDED after ADR-016 — read the file first, verify afterwards that `git diff` for decisions.md is additions-only and `grep -c "^### ADR-01[4567]"` returns 4.

- [ ] **Step 1: Append ADR-017 to `decisions.md`** (match the file's Context/Decision/Alternatives/Consequences format, dated 2026-08-08, inserted between ADR-016's last line and `## Usage Tips`):

> **Superseded during the final review:** the "never below fitness_initial" claim below is false — see the corrected ADR-017 in docs/project_notes/decisions.md and the spec's Beam-aware integration section (fitness_final may drop when a fewer-plates candidate wins).

```markdown
### ADR-017: Last-plate consolidation pass (2026-08-08)

**Context:**
- Greedy assigns plates first-fit and never revisits; improve() permutes order but selects purely by Falkenauer fitness, which correlates with (but does not guarantee) a droppable last plate. ADR-016 baseline: plate 4 = 4 pieces at 12.9% while plates 1-3 hold ~23% combined free area.
- Greedy-tightness theorem: pure greedy output is provably consolidation-tight (a spilled piece had no legal earlier anchor at placement time; plates only fill afterwards). The slack lives in improve()'s realized-coarse candidates (block-max-conservative coarse masks scale to fine with room to spare).

**Decision:**
- `packer.consolidate()`: repeatedly re-place each last-plate piece (largest first, first-fit plates, same `_best_spot_bounded` legality + ADR-016 scoring) — all-or-nothing per round on scratch state, loop until a round fails. Never worsens; a failed later round keeps earlier rounds' commits.
- Beam-aware in improve(): with `packing.consolidate` (default true), every fine candidate is consolidated and the winner is selected by plate count first, fitness second; `ImproveResult.plates_dropped` feeds a CLI report line. Knob off = today's pure-fitness selection, byte-identical.
- Budget-0 CLI paths do NOT run the pass (provably inert on greedy output; avoids a permanently-false-hope report line).

**Alternatives Considered:**
- Consolidate only the final result → forfeits the beam's diversity, and the fitness winner is often greedy output where the pass provably cannot fire.
- Consolidation inside the coarse search loop → cost/entanglement; coarse wins may not survive fine re-pack.
- Partial moves (relocate some stragglers without dropping the plate) → churns layout without changing plate count.
- Ejection chains (move earlier pieces to make room) → that is the improve loop's job; deferred escalation if realized-coarse slack under-delivers.

**Consequences:**
- Plate count becomes the explicit primary objective at selection time (per settled design decision #4); fitness_final can drop only in exchange for fewer plates, and never below fitness_initial (seed is in the candidate set, consolidated uniformly; successful drops strictly raise Falkenauer).
- Spec: `docs/superpowers/specs/2026-08-08-last-plate-consolidation-design.md` (includes the tightness theorem and its converse pin test).
```

- [ ] **Step 2: Add to `key_facts.md`** (config-surface section, matching style):

```markdown
- `packing.consolidate` (default true): beam-aware last-plate consolidation
  (ADR-017) — improve() consolidates every fine candidate, selects plate-count
  first. Library default in improve() is false; config carries true. Inert on
  pure greedy output (budget-0 paths skip it) — the slack it exploits lives in
  realized-coarse candidates.
```

- [ ] **Step 3: Verify additions-only, lint, commit**

```bash
grep -c "^### ADR-01[4567]" docs/project_notes/decisions.md   # must print 4
git diff --numstat -- docs/project_notes/decisions.md          # deletions must be 0
uv run ruff format --check .
git add docs/project_notes/decisions.md docs/project_notes/key_facts.md
git commit -m "docs: ADR-017 last-plate consolidation + key facts"
```

---

### Task 6: PR

- [ ] **Step 1:** `uv run pytest -q` and `uv run ruff check . && uv run ruff format --check .` — all green.
- [ ] **Step 2:** Push, open PR against main titled "Last-plate consolidation: beam-aware post-pass (ADR-017)". Body: link spec, state the greedy-tightness theorem up front (reviewers will ask "why doesn't budget-0 get this"), note legality/scoring untouched, knob-off byte-identical selection.
- [ ] **Step 3:** Handle auto-review rounds (fix real findings TDD-style; rebut false positives with evidence).
