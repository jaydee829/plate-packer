"""Check clearance-driven translations against native geometry and hard constraints."""

import numpy as np
import pytest
import trimesh

from plate_packer.mesh_refine import _choose, _distances, _options
from plate_packer.packer import Placement


def test_two_pieces_must_move_together_without_hitting_clear_neighbor() -> None:
    # The cheapest apparent fix for 0 and 1 closes the gap between 1 and 2.
    edges = {
        (0, 1): np.array([[0.0, 0.1], [0.2, 0.5]]),
        (1, 2): np.array([[0.5, 0.5], [0.0, 0.5]]),
    }
    assert _choose([2, 2, 2], edges, 0.5) == [1, 1, 1]
    assert _choose([2, 2, 1], {(0, 1): edges[0, 1], (1, 2): edges[1, 2][:, :1]}, 0.5) == [1, 0, 0]


def test_no_contact_traded_for_two_smaller_gaps() -> None:
    edges = {(0, 1): np.array([[0.01, 0.0]]), (1, 2): np.array([[0.01], [0.5]])}
    assert _choose([1, 2, 1], edges, 0.5) == [0, 0, 0]


def test_keep_original_if_already_clear() -> None:
    assert _choose([9, 9], {}, 0.5) == [0, 0]


def test_candidates_respect_plate_and_margin() -> None:
    border = np.zeros((4, 5), np.uint8)
    border[:, 0] = 1
    p = Placement(0, 0, 0, 1, 0.0)
    assert set(_options(p, np.ones((3, 3), np.uint8), border, 1)) == {
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    }


def test_native_translation_includes_originally_clear_pair() -> None:
    pytest.importorskip("fcl")
    a = trimesh.creation.box(extents=[1, 1, 1])
    b = a.copy().apply_translation([1.75, 0, 0])
    # Individual moves can miss spacing even when the original bounds clear.
    offsets = [(0, 0), (0, 5), (0, 10), (0, -5), (10, 0)]
    gaps = _distances(a.triangles, b.triangles, offsets, 0.1, 0.5)
    assert gaps == pytest.approx([0.5, 0.25, 0.0, 0.5, 0.5], abs=1e-6)
