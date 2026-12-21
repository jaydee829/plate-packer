"""Opt-in strategies should compose without changing baseline searches."""

from pathlib import Path

import numpy as np
import pytest

from plate_packer.config import load_config
from plate_packer.improve import falkenauer, improve, plate_fills
from plate_packer.packer import minimum_length


@pytest.mark.parametrize("knob", ["jostle_passes", "partial_beam_width", "overlap_trials"])
@pytest.mark.parametrize("value", ["true", "1.5", "-1"])
def test_reject_invalid_search_limits(tmp_path: Path, knob: str, value: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[packing]\n{knob}={value}\n")
    with pytest.raises(ValueError, match=knob):
        load_config(path)


def test_jostle_only_is_bounded_and_replays_reverse() -> None:
    from plate_packer import improve as search

    masks = [np.ones((3, w), np.uint8) for w in [6, 6, 4, 4]]
    result = search.improve(
        masks,
        (3, 10),
        choose=minimum_length,
        angle_cap=1,
        coarse_res_mm=0.1,
        budget_s=10,
        jostle_passes=1,
    )
    assert result.evaluations == 2
    assert result.jostle_passes == 1
    assert result.partial_orders == 0
    assert len(result.beam) == 2


def test_layered_search_preserves_bands_and_margin() -> None:
    masks = [np.ones((4, 6), np.uint8) for _ in range(4)]
    border = np.zeros((5, 8), np.uint8)
    border[:, 0:2] = 1
    result = improve(
        masks,
        border.shape,
        plate_mask=border,
        choose=minimum_length,
        coarse_res_mm=0.2,
        angle_cap=1,
        jostle_passes=2,
        partial_beam_width=2,
        overlap_trials=1,
        budget_s=10,
        band_fields=[m * (1 + i % 2) for i, m in enumerate(masks)],
        consolidate=True,
    )
    assert result.jostle_passes > 0 and 0 < result.partial_orders <= 2
    assert [p.piece for p in result.placements] == list(range(4))
    assert all(p.col == 2 and p.row in (0, 1) for p in result.placements)
    assert result.placements[0].plate != result.placements[2].plate
    assert result.placements[1].plate != result.placements[3].plate
    assert max(p.plate for p in result.placements) == 1


def test_overlap_repairs_winner_and_recomputes_fitness(monkeypatch: pytest.MonkeyPatch) -> None:
    from plate_packer import improve as search
    from plate_packer.packer import Placement

    masks = [np.ones((1, w), np.uint8) for w in (2, 4)]

    def fragmented(*args: object, **kwargs: object) -> list[Placement]:
        return [Placement(0, 0, 0, 2, 0.0), Placement(1, 1, 0, 0, 0.0)]

    monkeypatch.setattr(search, "pack", fragmented)
    result = improve(
        masks, (1, 6), coarse_res_mm=0.1, angle_cap=1, budget_s=0, overlap_trials=4, seed=8
    )
    assert result.overlap_drops == 1
    assert result.fitness_final == falkenauer(plate_fills(result.placements, [2, 4], 6)) == 1.0
