"""Packer tests: FFT legality, placement heuristic, greedy spillover."""

import numpy as np
import pytest

from plate_packer.packer import (
    Placement,
    bottom_left,
    consolidate,
    contact_first,
    contact_map,
    contact_ring,
    legal_placement_map,
    nest_map,
    pack,
    rotate_mask,
    rotate_pair,
    seed_order,
)


def occupancy_from(placements, pieces, plate_shape):
    """Rebuild per-plate occupancy from placements; asserts in-bounds."""
    n_plates = max(p.plate for p in placements) + 1
    plates = np.zeros((n_plates, *plate_shape), np.uint8)
    for p in placements:
        m, _ = rotate_mask(pieces[p.piece], p.angle)
        plates[p.plate, p.row : p.row + m.shape[0], p.col : p.col + m.shape[1]] += m
    return plates


def solid(h, w):
    return np.ones((h, w), dtype=np.uint8)


def test_empty_plate_every_anchor_is_legal():
    legal = legal_placement_map(np.zeros((10, 10), np.uint8), solid(3, 3))
    assert legal.shape == (8, 8)
    assert legal.all()


def test_full_plate_has_no_legal_anchor():
    legal = legal_placement_map(solid(10, 10), solid(3, 3))
    assert not legal.any()


@pytest.mark.parametrize(
    ("legal_positions", "expected"),
    [
        pytest.param([(0, 0), (0, 5), (3, 2)], (0, 0), id="origin-wins"),
        pytest.param([(2, 7), (2, 3), (5, 0)], (2, 3), id="lowest-row-then-lowest-col"),
        pytest.param([(4, 4)], (4, 4), id="single-option"),
        pytest.param([], None, id="no-legal-placement"),
    ],
)
def test_bottom_left_picks_lowest_row_then_col(legal_positions, expected):
    legal = np.zeros((8, 8), bool)
    for r, c in legal_positions:
        legal[r, c] = True
    assert bottom_left(legal) == expected


@pytest.mark.parametrize(
    ("angle", "expected_shape"),
    [
        pytest.param(0, (2, 5), id="0deg-unchanged"),
        pytest.param(90, (5, 2), id="90deg-swaps-axes"),
        pytest.param(180, (2, 5), id="180deg-keeps-shape"),
    ],
)
def test_rotate_mask_right_angles(angle, expected_shape):
    rotated, _ = rotate_mask(solid(2, 5), angle)
    assert rotated.shape == expected_shape
    assert rotated.all()  # solid rectangle stays solid at right angles


def test_rotate_mask_45deg_preserves_area_and_stays_binary():
    mask = solid(10, 10)
    rotated, _ = rotate_mask(mask, 45)
    assert set(np.unique(rotated)) <= {0, 1}
    # Conservative binarization: rotation may grow the footprint (collision
    # safety) but must never lose pixels; growth is bounded by the perimeter.
    assert 100 <= int(rotated.sum()) <= 160
    # canvas must expand to hold the diagonal, and content is cropped tight
    assert max(rotated.shape) >= 13
    assert rotated.any(axis=1).all() and rotated.any(axis=0).all()


def test_pack_places_two_pieces_on_one_plate_without_overlap():
    pieces = [solid(3, 3), solid(3, 3)]
    placements = pack(pieces, (10, 10))
    assert [p.plate for p in placements] == [0, 0]
    occ = occupancy_from(placements, pieces, (10, 10))
    assert occ.max() == 1  # no pixel claimed twice


def test_pack_spills_to_second_plate_when_first_is_full():
    pieces = [solid(6, 6), solid(6, 6)]
    placements = pack(pieces, (10, 10))
    assert sorted(p.plate for p in placements) == [0, 1]


def test_pack_sorts_largest_area_first():
    pieces = [solid(2, 2), solid(5, 5)]  # small listed first
    placements = pack(pieces, (10, 10))
    big = next(p for p in placements if p.piece == 1)
    assert (big.row, big.col) == (0, 0)  # largest got first pick


def test_pack_rotation_enables_fit():
    # 8x3 piece cannot fit a 4x10 plate upright, but fits rotated 90 degrees
    placements = pack([solid(8, 3)], (4, 10), rotations=4)
    assert placements[0].angle % 180 == 90


@pytest.mark.parametrize(
    ("piece_shape", "rotations"),
    [
        pytest.param((12, 12), 1, id="too-big-any-way-up"),
        pytest.param((8, 3), 1, id="fits-only-rotated-but-rotation-disabled"),
    ],
)
def test_pack_rejects_piece_that_cannot_fit_an_empty_plate(piece_shape, rotations):
    with pytest.raises(ValueError, match="does not fit"):
        pack([solid(*piece_shape)], (4, 10), rotations=rotations)


def test_pack_validate_false_still_raises_valueerror_on_unfittable_piece():
    # validate=False skips the up-front fit check, but a piece that fits no
    # plate must still fail with the documented ValueError, not a raw
    # TypeError from unpacking a None placement.
    with pytest.raises(ValueError, match="does not fit"):
        pack([solid(12, 12)], (4, 10), validate=False)


def test_obstacle_blocks_exactly_the_overlapping_anchors():
    plate = np.zeros((10, 10), np.uint8)
    plate[4, 4] = 1  # single occupied pixel
    legal = legal_placement_map(plate, solid(3, 3))
    # A 3x3 piece anchored at (r, c) covers rows r..r+2, cols c..c+2; it hits
    # (4,4) exactly when the anchor is in rows/cols 2..4.
    blocked = np.zeros((8, 8), bool)
    blocked[2:5, 2:5] = True
    assert (legal == ~blocked).all()


def _asym_mask():
    m = np.zeros((15, 25), np.uint8)
    m[2:13, 3:22] = 1
    m[2:5, 3:8] = 0  # notch: no rotational symmetry
    return m


@pytest.mark.parametrize("angle", [0.0, 90.0, 180.0, 270.0, 30.0, 45.0, 137.5])
def test_rotate_affine_maps_content_into_content(angle):
    mask = _asym_mask()
    rotated, aff = rotate_mask(mask, angle)
    rr, cc = np.nonzero(mask)
    pts = aff @ np.vstack([cc, rr, np.ones_like(cc)])  # (x', y') columns
    xs, ys = np.round(pts[0]).astype(int), np.round(pts[1]).astype(int)
    assert (xs >= 0).all() and (ys >= 0).all()
    assert (xs < rotated.shape[1]).all() and (ys < rotated.shape[0]).all()
    # binarization only GROWS the mask: each mapped point must hit an on-pixel
    # within its 3x3 neighborhood (exact pixel for right angles)
    if angle % 90 == 0:
        assert rotated[ys, xs].all()
    else:
        padded = np.pad(rotated, 1)
        hit = np.zeros(len(xs), bool)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                hit |= padded[ys + dy, xs + dx].astype(bool)
        assert hit.all()


@pytest.mark.parametrize("angle", [0.0, 90.0, 30.0, 137.5])
def test_rotate_affine_is_rigid(angle):
    _, aff = rotate_mask(_asym_mask(), angle)
    lin = aff[:, :2]
    np.testing.assert_allclose(lin @ lin.T, np.eye(2), atol=1e-9)
    assert np.linalg.det(lin) > 0


@pytest.mark.parametrize("angle", [90.0, 30.0])
def test_rotate_output_bbox_is_tight(angle):
    rotated, _ = rotate_mask(_asym_mask(), angle)
    assert rotated[0].any() and rotated[-1].any()
    assert rotated[:, 0].any() and rotated[:, -1].any()


# --- contact scoring (Task 1) ---

RING_1PX = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
RING_2X2 = np.array([[1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]], np.uint8)
# L-shape [[1,0],[1,1]] padded to 4x4; ring = dilation minus mask.
RING_L = np.array([[1, 1, 1, 0], [1, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]], np.uint8)


@pytest.mark.parametrize(
    "mask, expected",
    [
        (np.ones((1, 1), np.uint8), RING_1PX),
        (np.ones((2, 2), np.uint8), RING_2X2),
        (np.array([[1, 0], [1, 1]], np.uint8), RING_L),
    ],
    ids=["single-pixel", "square-2x2", "L-shape"],
)
def test_contact_ring_known_shapes(mask, expected):
    np.testing.assert_array_equal(contact_ring(mask), expected)


@pytest.mark.parametrize(
    "anchor, expected",
    [((0, 0), 5), ((0, 1), 3), ((1, 1), 0), ((0, 3), 5), ((3, 3), 5)],
    ids=["corner-tl", "top-edge", "interior", "corner-tr", "corner-br"],
)
def test_contact_map_empty_plate_border_contact(anchor, expected):
    plate = np.zeros((4, 4), np.uint8)
    ring = contact_ring(np.ones((1, 1), np.uint8))
    cmap = contact_map(plate, ring)
    assert cmap.shape == (4, 4)
    assert cmap[anchor] == expected


@pytest.mark.parametrize(
    "anchor, expected",
    [((1, 1), 1), ((2, 1), 1), ((2, 2), 0), ((0, 0), 5)],
    ids=["diagonal-neighbour", "side-neighbour", "on-top-center-excluded", "far-corner"],
)
def test_contact_map_single_occupied_pixel(anchor, expected):
    plate = np.zeros((5, 5), np.uint8)
    plate[2, 2] = 1
    ring = contact_ring(np.ones((1, 1), np.uint8))
    assert contact_map(plate, ring)[anchor] == expected


def test_contact_first_picks_max_contact():
    legal = np.ones((2, 2), bool)
    contact = np.array([[0.0, 1.0], [2.0, 0.0]])
    assert contact_first(legal, contact) == (1, 0)


def test_contact_first_tie_breaks_bottom_left():
    legal = np.ones((2, 2), bool)
    contact = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert contact_first(legal, contact) == (0, 0)


def test_contact_first_ignores_illegal_high_scores():
    legal = np.array([[False, True], [True, False]])
    contact = np.array([[9.0, 1.0], [2.0, 0.0]])
    assert contact_first(legal, contact) == (1, 0)


def test_contact_first_returns_none_when_nothing_legal():
    assert contact_first(np.zeros((3, 3), bool), np.ones((3, 3))) is None


def test_contact_first_declares_uses_contact():
    assert getattr(contact_first, "uses_contact", False) is True


def test_bottom_left_ignores_contact_argument():
    legal = np.ones((2, 2), bool)
    contact = np.array([[0.0, 0.0], [9.0, 9.0]])
    assert bottom_left(legal, contact) == (0, 0)


# --- scored placement integration (Task 2) ---


def test_placement_contact_defaults_to_zero():
    p = Placement(0, 0, 1, 2, 90.0)
    assert p.contact == 0.0


def test_pack_default_choose_records_contact_scores():
    placements = pack([solid(2, 2), solid(2, 2)], (6, 6))
    by_piece = {p.piece: p for p in placements}
    assert by_piece[0].contact == 7.0  # 2x2 in a corner: 7 halo px on the border frame
    # A free corner (2 border edges = 7) always outscores a mid-edge slot
    # adjacent to piece 0 (1 border edge + 1 neighbour = 4 + 2 = 6), so the
    # second piece takes the next free corner, not the adjacent slot.
    assert by_piece[1].contact == 7.0


def test_pack_contact_places_second_piece_in_a_free_corner():
    placements = pack([solid(2, 2), solid(2, 2)], (6, 6))
    by_piece = {p.piece: p for p in placements}
    assert (by_piece[0].row, by_piece[0].col) == (0, 0)
    assert (by_piece[1].row, by_piece[1].col) == (0, 4)


def test_pack_bottom_left_contact_is_zero():
    placements = pack([solid(2, 2)], (6, 6), choose=bottom_left)
    assert placements[0].contact == 0.0


def test_pack_rotation_chosen_for_snugness():
    # 8x8 plate; cols 0..2 occupied except a 1-wide, 4-deep slot at col 1.
    # A 1x4 bar fits the slot only rotated (4x1); the slot's 3-sided contact
    # (14) beats any open-area placement (8), so scoring must pick 90 deg
    # even though 0 deg is legal elsewhere.
    plate_mask = np.zeros((8, 8), np.uint8)
    plate_mask[:, :3] = 1
    plate_mask[:4, 1] = 0
    placements = pack([solid(1, 4)], (8, 8), rotations=4, plate_mask=plate_mask)
    p = placements[0]
    assert p.angle == 90.0
    assert (p.row, p.col) == (0, 1)
    assert p.contact == 14.0


def test_pack_prerotated_and_order_match_defaults():
    pieces = [solid(2, 2), solid(3, 3), solid(1, 2)]
    angles = [0.0, 90.0, 180.0, 270.0]
    prerotated = [{a: rotate_mask(p, a)[0] for a in angles} for p in pieces]
    order = sorted(range(len(pieces)), key=lambda i: int(pieces[i].sum()), reverse=True)
    default = pack(pieces, (8, 8), rotations=4)
    explicit = pack(pieces, (8, 8), rotations=4, prerotated=prerotated, order=order, validate=False)
    assert default == explicit


def test_pack_validate_true_rejects_oversized_piece():
    with pytest.raises(ValueError, match="does not fit"):
        pack([solid(9, 9)], (4, 4))


def test_pack_custom_order_is_respected():
    # Two pieces, reversed order: the SMALL piece is placed first and takes
    # the (0, 0) corner.
    pieces = [solid(3, 3), solid(2, 2)]
    placements = pack(pieces, (8, 8), order=[1, 0])
    by_piece = {p.piece: p for p in placements}
    assert (by_piece[1].row, by_piece[1].col) == (0, 0)


# --- edge_weight contact scaling (Task 2, ADR-012) ---


@pytest.mark.parametrize(
    "edge_weight, corner, top, interior",
    [(1.0, 5, 3, 0), (2.0, 10, 6, 0), (0.0, 0, 0, 0)],
    ids=["ew-1", "ew-2-doubles-border", "ew-0-zeroes-border"],
)
def test_contact_map_edge_weight_scales_border(edge_weight, corner, top, interior):
    plate = np.zeros((4, 4), np.uint8)
    ring = contact_ring(np.ones((1, 1), np.uint8))
    cmap = contact_map(plate, ring, edge_weight)
    assert cmap[0, 0] == corner
    assert cmap[0, 1] == top
    assert cmap[1, 1] == interior


@pytest.mark.parametrize("edge_weight", [1.0, 3.0], ids=["ew-1", "ew-3"])
def test_contact_map_edge_weight_leaves_piece_contact_unchanged(edge_weight):
    plate = np.zeros((5, 5), np.uint8)
    plate[2, 2] = 1  # one occupied interior pixel
    ring = contact_ring(np.ones((1, 1), np.uint8))
    cmap = contact_map(plate, ring, edge_weight)
    assert cmap[2, 1] == 1  # side neighbour of the occupied pixel: piece-piece only
    assert cmap[1, 1] == 1  # diagonal neighbour: piece-piece only


def test_contact_map_edge_weight_defaults_to_one():
    plate = np.zeros((4, 4), np.uint8)
    ring = contact_ring(np.ones((1, 1), np.uint8))
    np.testing.assert_array_equal(contact_map(plate, ring), contact_map(plate, ring, 1.0))


def test_contact_map_fractional_edge_weight_not_truncated():
    # A fractional edge_weight must actually take effect, not be coerced to 0 by
    # padding a uint8 array (regression: PR #6 Critical).
    plate = np.zeros((4, 4), np.uint8)
    ring = contact_ring(np.ones((1, 1), np.uint8))
    zero = contact_map(plate, ring, 0.0)[0, 0]
    half = contact_map(plate, ring, 0.5)[0, 0]
    full = contact_map(plate, ring, 1.0)[0, 0]
    assert zero == 0
    assert half > zero  # 0.5 must NOT truncate to 0
    assert half < full  # and stays below full weight


@pytest.mark.parametrize(
    "edge_weight, corner",
    [(0.1, 0.5), (0.2, 1.0), (0.3, 1.5)],
    ids=["ew-0.1", "ew-0.2", "ew-0.3"],
)
def test_contact_map_preserves_small_fractional_edge_weight(edge_weight, corner):
    # np.rint would quantize the 5-border-cell corner score to whole numbers
    # (0.1 -> rint(0.5) -> 0, erasing the knob); rounding to 2 decimals keeps the
    # fractional border signal (PR #6 review). corner = 5 border cells * weight.
    plate = np.zeros((4, 4), np.uint8)
    ring = contact_ring(np.ones((1, 1), np.uint8))
    assert contact_map(plate, ring, edge_weight)[0, 0] == pytest.approx(corner)


# --- difficulty ordering (Task 2, ADR-012) ---


@pytest.mark.parametrize(
    "ordering, expected",
    [("difficulty", [1, 0]), ("area", [0, 1])],
    ids=["difficulty-elongated-first", "area-equal-keeps-index-order"],
)
def test_seed_order_equal_area_bar_vs_blob(ordering, expected):
    # bar and blob both have area 36; difficulty (area*elongation) puts the
    # elongated bar first, area treats them as a tie broken by index.
    pieces = [solid(6, 6), solid(2, 18)]
    assert seed_order(pieces, ordering) == expected


@pytest.mark.parametrize(
    "ordering, expected",
    [("difficulty", [1, 0]), ("area", [0, 1])],
    ids=["difficulty-elongation-dominates", "area-bigger-blob-first"],
)
def test_seed_order_elongation_can_outrank_area(ordering, expected):
    # big blob has more area (49 > 36) but the bar's elongation dominates the
    # difficulty product.
    pieces = [solid(7, 7), solid(2, 18)]
    assert seed_order(pieces, ordering) == expected


def test_seed_order_area_matches_legacy_largest_first():
    pieces = [solid(2, 2), solid(5, 5), solid(3, 3)]
    assert seed_order(pieces, "area") == sorted(
        range(len(pieces)), key=lambda i: int(pieces[i].sum()), reverse=True
    )


# --- shared-canvas rotation (Task 8) ---


def test_rotate_pair_degenerate_full_equals_body():
    full = np.ones((10, 12), np.uint8)
    fr, br, _aff = rotate_pair(full, full, 37.0)
    assert br.shape == fr.shape
    assert (br == fr).all()


def test_rotate_pair_angle0_reconstructs_body():
    full = np.ones((12, 12), np.uint8)
    body = np.zeros((12, 12), np.uint8)
    body[2:10, 4:8] = 1  # narrower body, smaller bbox than full
    fr, br, _aff = rotate_pair(full, body, 0.0)
    assert (fr == full).all()
    assert (br == body).all()  # body placed back at its full-frame position


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 150.0], ids=lambda a: f"deg{a:g}")
def test_rotate_pair_body_subset_same_shape(angle):
    full = np.ones((12, 12), np.uint8)
    body = full.copy()
    body[3:9, 3:9] = 0  # interior hole (same bbox as full)
    fr, br, _aff = rotate_pair(full, body, angle)
    assert br.shape == fr.shape
    assert (br & ~fr).sum() == 0  # body_rot is a subset of full_rot
    assert br.sum() < fr.sum()  # the hole survives


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 150.0], ids=lambda a: f"deg{a:g}")
def test_rotate_pair_offset_body_stays_subset(angle):
    """ADR-015 legality leans on body_rot ⊆ full_rot: the fused branch checks
    the candidate's FULL (not its body) against non-fused fulls, so a subset
    break would silently open a collision hole. Pin the invariant for a body
    with a smaller, OFF-CENTER bbox, where the integer paste offset between
    the two independent crops carries the containment."""
    full = np.ones((14, 11), np.uint8)
    body = np.zeros((14, 11), np.uint8)
    body[1:6, 2:5] = 1  # small off-center body -> different crop origin
    fr, br, _aff = rotate_pair(full, body, angle)
    assert br.shape == fr.shape
    assert (br & ~fr).sum() == 0  # body_rot is a subset of full_rot


# --- two-mask packing (Task 9) ---


def _paired_variants(full, body, angles):
    """Build (body_variants, full_variants) dicts sharing a canvas per angle."""
    bvar, fvar = {}, {}
    for a in angles:
        fr, br, _ = rotate_pair(full, body, a)
        fvar[a], bvar[a] = fr, br
    return bvar, fvar


def test_boundary_rafts_may_overlap_same_plate():
    # full = 20x20 raft; body = central 6-wide column (bodies stay disjoint,
    # but the wide rafts overlap). Two pieces should share ONE plate.
    full = np.ones((20, 20), np.uint8)
    body = np.zeros((20, 20), np.uint8)
    body[:, 7:13] = 1
    b, f = _paired_variants(full, body, [0.0])
    placements = pack([body], (20, 40), prerotated=[b], boundary=[f], order=[0], validate=False)
    # pack a second identical piece by passing two
    placements = pack(
        [body, body],
        (20, 40),
        prerotated=[b, b],
        boundary=[f, f],
        order=[0, 1],
        validate=False,
    )
    assert max(p.plate for p in placements) == 0  # both on plate 0


def test_boundary_full_kept_on_plate():
    # A piece whose body would fit flush at the right edge but whose full shadow
    # (same shared shape, wider content) must stay within the plate: with a
    # bordered plate the full may not overlap the border.
    full = np.ones((10, 10), np.uint8)
    body = np.zeros((10, 10), np.uint8)
    body[:, :4] = 1  # body content only on the left of the shared canvas
    b, f = _paired_variants(full, body, [0.0])
    border = np.zeros((10, 30), np.uint8)
    border[:, :2] = border[:, -2:] = 1  # 2px dead margins left/right
    placements = pack(
        [body],
        (10, 30),
        plate_mask=border,
        prerotated=[b],
        boundary=[f],
        order=[0],
        validate=False,
    )
    (pl,) = placements
    # full (all 10 cols occupied) must sit clear of both 2px borders
    assert pl.col >= 2 and pl.col + 10 <= 28


def test_boundary_empty_plate_fit_uses_full():
    # body fits a tiny plate but the full shadow does not -> rejected.
    full = np.ones((10, 10), np.uint8)
    body = np.zeros((10, 10), np.uint8)
    body[:4, :4] = 1
    b, f = _paired_variants(full, body, [0.0])
    with pytest.raises(ValueError, match="does not fit"):
        pack([body], (6, 6), prerotated=[b], boundary=[f], order=[0], validate=True)


def test_boundary_raft_may_not_overlap_another_body():
    # B: solid, no cut (body == full). A: cut, body is the RIGHT strip; raft = left.
    B_full = np.ones((20, 20), np.uint8)
    A_full = np.ones((20, 20), np.uint8)
    A_body = np.zeros((20, 20), np.uint8)
    A_body[:, 16:] = 1
    plate = (20, 40)
    prerot = [{0.0: B_full}, {0.0: A_body}]
    bound = [{0.0: B_full}, {0.0: A_full}]
    placements = pack(
        [B_full, A_body], plate, prerotated=prerot, boundary=bound, order=[0, 1], validate=False
    )
    occ_body_B = np.zeros(plate, np.uint8)
    occ_full_A = np.zeros(plate, np.uint8)
    for pl in placements:
        m = bound[pl.piece][0.0] if pl.piece == 1 else B_full  # A: full; B: body(==full)
        tgt = occ_full_A if pl.piece == 1 else occ_body_B
        tgt[pl.row : pl.row + 20, pl.col : pl.col + 20] |= m
    assert (occ_full_A & occ_body_B).sum() == 0  # A's raft must not sit on B's body


# --- nest_map (Task 2) ---


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        pytest.param((0, 0), 4.0, id="fully-over-block"),
        pytest.param((0, 2), 4.0, id="full-within-block-right"),
        pytest.param((2, 0), 4.0, id="full-within-block-down"),
        pytest.param((0, 3), 2.0, id="partial-overlap-right"),
        pytest.param((3, 0), 2.0, id="partial-overlap-down"),
        pytest.param((4, 4), 0.0, id="clear-of-block"),
    ],
)
def test_nest_map_counts_overlap_pixels(anchor, expected):
    """nest_map at an anchor = pixels the candidate full would share with the
    fused-full grid: a 2x2 candidate over a 4x4 occupied block. Tests full overlap
    (within block), partial overlap (candidate hanging off block edge), and no overlap
    (clear): hand-computed anchors."""
    grid = np.zeros((8, 8), np.uint8)
    grid[0:4, 0:4] = 1
    full = np.ones((2, 2), np.uint8)
    scores = nest_map(grid, full)
    assert scores.shape == (7, 7)
    assert scores[anchor] == pytest.approx(expected)


def test_boundary_body_may_not_overlap_another_raft():
    # B: cut, body is the LEFT strip; raft = right. A: solid (body == full).
    B_full = np.ones((20, 20), np.uint8)
    B_body = np.zeros((20, 20), np.uint8)
    B_body[:, :4] = 1
    A_full = np.ones((20, 20), np.uint8)
    plate = (20, 40)
    prerot = [{0.0: B_body}, {0.0: A_full}]
    bound = [{0.0: B_full}, {0.0: A_full}]
    placements = pack(
        [B_body, A_full], plate, prerotated=prerot, boundary=bound, order=[0, 1], validate=False
    )
    occ_full_B = np.zeros(plate, np.uint8)
    occ_body_A = np.zeros(plate, np.uint8)
    for pl in placements:
        if pl.piece == 0:
            occ_full_B[pl.row : pl.row + 20, pl.col : pl.col + 20] |= B_full
        else:
            occ_body_A[pl.row : pl.row + 20, pl.col : pl.col + 20] |= A_full
    # A (non-fused) must clear B's ENTIRE full -- raft and body alike
    assert (occ_body_A & occ_full_B).sum() == 0


def test_fusion_two_nonfused_fulls_still_collide():
    """ADR-015 regression pin: two solid (non-fused) pieces through the
    boundary path must keep strict full-shadow collision -- a one-anchor plate
    forces the second to spill. Guards full_all_occ against dropping non-fused
    fulls (the ADR-013 missing-ordered-pair failure shape)."""
    solid = np.ones((20, 20), np.uint8)
    v = {0.0: solid}
    placements = pack(
        [solid, solid],
        (20, 20),
        prerotated=[v, v],
        boundary=[v, v],
        order=[0, 1],
        validate=False,
    )
    assert max(p.plate for p in placements) == 1


def test_fusion_body_may_nest_over_fused_raft():
    """ADR-015: two gate-accepted (fused) pieces may overlap fulls as long as
    their BODIES stay disjoint -- A's body nests over B's raft and vice versa.
    On a plate exactly one canvas wide, both must land at the same anchor,
    which strict two-mask packing (full-vs-body) would spill to a new plate."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1  # body on the right; raft = left 16 cols
    b_body = np.zeros((20, 20), np.uint8)
    b_body[:, :4] = 1  # body on the left; raft = right 16 cols
    av, af = _paired_variants(full, a_body, [0.0])
    bv, bf = _paired_variants(full, b_body, [0.0])
    placements = pack(
        [a_body, b_body],
        (20, 20),
        prerotated=[av, bv],
        boundary=[af, bf],
        order=[0, 1],
        validate=False,
    )
    assert max(p.plate for p in placements) == 0  # nested onto ONE plate
    occ = np.zeros((20, 20), np.uint8)
    for pl in placements:
        body = [a_body, b_body][pl.piece]
        assert (occ[pl.row : pl.row + 20, pl.col : pl.col + 20] & body).sum() == 0
        occ[pl.row : pl.row + 20, pl.col : pl.col + 20] |= body


def test_fusion_bodies_still_collide():
    """ADR-015: fused pieces' BODIES never overlap -- two center-body pieces
    cannot share a one-anchor plate, so the second spills."""
    full = np.ones((20, 20), np.uint8)
    body = np.zeros((20, 20), np.uint8)
    body[:, 8:12] = 1
    bv, fv = _paired_variants(full, body, [0.0])
    placements = pack(
        [body, body],
        (20, 20),
        prerotated=[bv, bv],
        boundary=[fv, fv],
        order=[0, 1],
        validate=False,
    )
    assert max(p.plate for p in placements) == 1


def test_fusion_collapsed_angle_is_stricter_not_permissive():
    """PR #10 review probe: a piece can be fused overall (the body/full split
    survives at some angle) while another angle's raster collapses to
    body == full. The fused branch then tests the WHOLE full against placed
    fused bodies -- strictly harsher than the split raster (full is a superset
    of body), so collapse only removes placements, never admits new ones. Pin
    the harsh direction: the collapsed variant may not overlap a placed fused
    BODY even though the piece carries the fused flag. (The nesting permission
    itself is justified per-piece -- a gate-accepted cut -- not per-raster.)"""
    a_full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 12:] = 1  # placed fused piece: body = right strip
    # candidate: fused via the 30x30 split variant (which cannot fit the plate,
    # forcing the search onto the collapsed 20x20 variant at angle 90)
    c_split_full = np.ones((30, 30), np.uint8)
    c_split_body = np.zeros((30, 30), np.uint8)
    c_split_body[:, :8] = 1
    c_collapsed = np.ones((20, 20), np.uint8)  # body == full at this angle
    prerot = [{0.0: a_body}, {0.0: c_split_body, 90.0: c_collapsed}]
    bound = [{0.0: a_full}, {0.0: c_split_full, 90.0: c_collapsed}]
    placements = pack(
        [a_body, c_collapsed],
        (20, 20),
        prerotated=prerot,
        boundary=bound,
        order=[0, 1],
        validate=False,
    )
    # collapsed full overlaps A's body at the only anchor -> must spill
    assert max(p.plate for p in placements) == 1


def test_nonfused_candidate_attracted_to_fused_full_edge():
    """Attraction-field fix: a NON-fused candidate's legal boundary is every
    placed full, so hugging a fused piece's raft edge must earn contact.
    edge_weight=0 kills border attraction; before the fix the block scored 0
    everywhere legal and fell to the tie-break anchor (0, 20) with contact 0.

    A's body sits in the MIDDLE of its full (cols 6-9), not touching either
    edge -- deliberately, so the block's only legal edge (col 20, hugging A's
    full's right edge) is NOT also adjacent to A's body. That isolates the
    fix: under the old body_occ|full_nf_occ attraction this edge earns zero
    contact (nothing placed there), while full_all_occ attraction earns
    contact from A's full alone. (A body touching the full's right edge, e.g.
    cols 16-19, would score contact under the OLD formula too, since the
    body's edge and the full's edge coincide there -- that config can't tell
    old and new code apart.)"""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 6:10] = 1  # fused: body is a mid-raft strip, clear of both edges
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
    assert block.row == 1  # probed: ring-over-full overlap peaks off the plate edge
    assert block.contact == pytest.approx(6.0)  # probed


# --- nest_alpha (Task 4) ---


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


@pytest.mark.parametrize("alpha", [0.0, 1.0], ids=["alpha0", "alpha1"])
def test_nest_alpha_ignores_nonfused_candidates(alpha):
    """A non-fused candidate's nest term is identically zero at legal anchors
    (its legality forbids overlap with ALL fulls). After Task 3 the non-fused
    candidate has REAL contact against A's full, so at alpha=0 it hugs col 20
    with nonzero contact (row picked by the halo peak, pinned by
    test_nonfused_candidate_attracted_to_fused_full_edge); at alpha=1 the
    score is (1-1)*contact_norm + 0 = 0 everywhere, so the tie-break lands it
    bottom-left of its legal region at row 0. Rows legitimately differ between
    the two alphas -- pin the probed truth shared by both: column 20."""
    full = np.ones((20, 20), np.uint8)
    a_body = np.zeros((20, 20), np.uint8)
    a_body[:, 16:] = 1
    av, af = _paired_variants(full, a_body, [0.0])
    blk = np.ones((4, 4), np.uint8)
    bv, bf = _paired_variants(blk, blk, [0.0])  # non-fused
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
    assert b.col == 20


@pytest.mark.parametrize(
    "alpha",
    [pytest.param(-0.1, id="below-zero"), pytest.param(1.5, id="above-one")],
)
def test_nest_alpha_out_of_range_raises(alpha):
    """nest_alpha must stay in [0, 1]: above 1 the blended score can go
    negative on a legal anchor (e.g. alpha=2, contact_norm=1, nest=0 -> -1.0),
    colliding with contact_first's -1.0 illegal-anchor sentinel and silently
    returning an illegal (overlapping) anchor -- a body-body collision with no
    error, on the safety path. Reject out-of-range alpha up front."""
    body = np.ones((4, 4), np.uint8)
    v = {0.0: body}
    with pytest.raises(ValueError, match="nest_alpha"):
        pack(
            [body],
            (4, 4),
            prerotated=[v],
            boundary=[v],
            order=[0],
            validate=False,
            nest_alpha=alpha,
        )


# --- consolidate() last-plate post-pass (ADR-017, Task 2) ---


def _blocks(*widths):
    """Single-angle variant dicts for 10-row blocks of the given widths."""
    return [{0.0: np.ones((10, w), np.uint8)} for w in widths]


def _pl(piece, plate, row, col):
    return Placement(piece, plate, row, col, 0.0, 0.0)


@pytest.mark.parametrize(
    "choose",
    [
        pytest.param(bottom_left, id="bottom-left"),
        pytest.param(contact_first, id="contact-first"),
        pytest.param(None, id="default-chooser"),
    ],
)
def test_consolidate_moves_last_plate_singleton(choose):
    """A 10x8 straggler on plate 1 fits plate 0's free right half: one round,
    one plate dropped. Col 20 hugging the placed 20-wide block is both the
    first-legal anchor (bottom_left) AND the max-contact anchor (contact_first
    / the default chooser, which is contact_first) -- probed: all three land
    on (0, 20). contact_first and the default additionally build rings from
    `prerotated` and score the anchor at contact 30.0 (top+bottom edges of the
    8-wide block along the 20-wide neighbor, contact_map's ring convention);
    bottom_left ignores contact and always records 0.0."""
    prerot = _blocks(20, 8)
    placements = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0)]
    out, dropped = consolidate(
        placements, prerot, None, np.zeros((10, 30), np.uint8), choose=choose
    )
    assert dropped == 1
    assert [(p.piece, p.plate, p.row, p.col) for p in out] == [(0, 0, 0, 0), (1, 0, 0, 20)]
    moved = next(p for p in out if p.piece == 1)
    if choose is bottom_left:
        assert moved.contact == 0.0
    else:
        assert moved.contact > 0.0


def test_eject_resident_into_other_plate_to_free_contiguous_space() -> None:
    """Neither two-column gap fits the four-column piece until a resident moves."""
    pieces = _blocks(6, 2, 8, 4)
    layout = [_pl(0, 0, 0, 0), _pl(1, 0, 0, 6), _pl(2, 1, 0, 0), _pl(3, 2, 0, 0)]
    border = np.zeros((10, 10), np.uint8)
    assert consolidate(layout, pieces, None, border) == (layout, 0)
    result, drops = consolidate(layout, pieces, None, border, ejection_trials=1)
    assert drops == 1
    assert [(p.piece, p.plate, p.col) for p in result] == [
        (0, 0, 0),
        (1, 1, 8),
        (2, 1, 0),
        (3, 0, 6),
    ]


def test_ejection_rejects_empty_middle_plate_from_stateful_chooser() -> None:
    # Built-in first-fit cannot leave a sole resident's plate empty because
    # the direct round would have succeeded. A custom chooser can change its mind.
    attempts = 0

    def delayed(legal: np.ndarray, contact: np.ndarray) -> tuple[int, int] | None:
        nonlocal attempts
        attempts += 1
        return None if attempts <= 2 else bottom_left(legal, contact)

    start = [_pl(0, 0, 0, 0), _pl(1, 1, 0, 0), _pl(2, 2, 0, 0)]
    out = consolidate(
        start.copy(),
        _blocks(4, 1, 3),
        None,
        np.zeros((10, 10), np.uint8),
        choose=delayed,
        ejection_trials=1,
    )
    assert out == (start, 0)


def test_fused_resident_can_move_onto_another_raft() -> None:
    # Plate one has only a one-column gap. The two-column resident fits
    # there only if its raft can overlap the fixed neighbor's raft.
    full = _blocks(6, 2, 9, 4)
    body = _blocks(6, 2, 9, 4)
    body[1][0.0][:, 0] = 0
    body[2][0.0][:, -1] = 0
    layout = [_pl(0, 0, 0, 0), _pl(1, 0, 0, 6), _pl(2, 1, 0, 0), _pl(3, 2, 0, 0)]
    border = np.zeros((10, 10), np.uint8)
    assert consolidate(layout, body, full, border) == (layout, 0)
    out, drops = consolidate(layout, body, full, border, choose=bottom_left, ejection_trials=1)
    assert drops == 1
    assert [(p.plate, p.col) for p in out] == [(0, 0), (1, 7), (1, 0), (0, 6)]


def test_ejection_limit_bounds_independent_retries() -> None:
    """Removing the smallest piece frees only three columns. The next frees four."""
    layout = [
        _pl(0, 0, 0, 0),
        _pl(1, 0, 0, 6),
        _pl(2, 1, 0, 0),
        _pl(3, 1, 0, 7),
        _pl(4, 2, 0, 0),
    ]
    pieces = _blocks(6, 2, 7, 1, 4)
    border = np.zeros((10, 10), np.uint8)
    assert consolidate(layout, pieces, None, border, ejection_trials=1) == (layout, 0)
    out, drops = consolidate(layout, pieces, None, border, ejection_trials=2)
    assert drops == 1
    assert [(p.piece, p.plate, p.col) for p in out] == [
        (0, 0, 0),
        (1, 1, 8),
        (2, 1, 0),
        (3, 1, 7),
        (4, 0, 6),
    ]


def test_failed_reinsertion_rolls_back_even_when_incoming_piece_fits() -> None:
    """A blocked edge prevents the ejected piece from fitting back on the plate."""
    layout = [_pl(0, 0, 0, 3), _pl(1, 1, 0, 0)]
    border = np.zeros((10, 10), np.uint8)
    border[:, -1] = 1
    result = consolidate(layout.copy(), _blocks(4, 6), None, border, ejection_trials=1)
    assert result == (layout, 0)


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


def test_consolidate_empty_placements_noop():
    """No placements -> nothing to consolidate; guards the max() over an
    empty `current` that would otherwise raise ValueError on the first
    iteration."""
    out, dropped = consolidate([], [], None, np.zeros((10, 30), np.uint8), choose=bottom_left)
    assert out == []
    assert dropped == 0
