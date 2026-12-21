"""Regression tests for minimizing the candidate's right edge."""

from pathlib import Path

import numpy as np
import pytest

from plate_packer.config import load_config
from plate_packer.packer import CHOOSERS, Placement, consolidate, pack


@pytest.mark.parametrize("mode", ["minimum_length", "minimum_length_contact"])
@pytest.mark.parametrize("banded", [False, True])
def test_length_across_angles_and_consolidation(tmp_path: Path, mode: str, banded: bool) -> None:
    config = tmp_path / "pack.toml"
    config.write_text(f'[packing]\nplacement = "{mode}"\n')
    choose = CHOOSERS[load_config(config).placement]
    resident = np.ones((1, 1), np.uint8)
    bar = np.ones((1, 4), np.uint8)
    variants = [{0.0: resident}, {0.0: bar, 90.0: bar.T}]
    bands = variants if banded else None
    plate = np.zeros((6, 7), np.uint8)
    packed = pack(
        [resident, bar], plate.shape, order=[0, 1], prerotated=variants, choose=choose, bands=bands
    )
    layout = [Placement(0, 0, 0, 0, 0), Placement(1, 1, 0, 0, 0)]
    moved, drops = consolidate(layout, variants, None, plate, choose=choose, bands=bands)
    assert drops == 1
    for candidate in (packed[1], moved[1]):
        assert (candidate.angle, candidate.col) == (90, 0)
        assert (candidate.contact > 0) == (mode == "minimum_length_contact")


def test_contact_only_breaks_length_ties() -> None:
    legal = np.array([[False, True, True], [True, True, True], [True, True, True]])
    scores = np.array([[100, 10, 20], [1, 10, 20], [2, 10, 20]])
    assert CHOOSERS["minimum_length"](legal, scores) == (1, 0)
    assert CHOOSERS["minimum_length_contact"](legal, scores) == (2, 0)


@pytest.mark.parametrize("mode", ["minimum_length", "minimum_length_contact"])
def test_partially_applied_chooser_preserves_rotation_ranking(mode: str) -> None:
    from functools import partial

    bar = np.ones((1, 4), np.uint8)
    opts = [{0.0: bar, 90.0: bar.T}]
    result = pack([bar], (6, 7), prerotated=opts, choose=partial(CHOOSERS[mode]))
    assert result[0].angle == 90
    assert (result[0].contact > 0) == (mode == "minimum_length_contact")
