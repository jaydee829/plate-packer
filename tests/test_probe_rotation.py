"""Exercise the offline rotation comparison without a licensed Tome mesh."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import numpy as np
import pytest

from plate_packer.diagnostics import Geometry
from plate_packer.packer import Placement


def test_rotation_requires_joint_and_reaches_both_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "probe_bands.py"
    main = run_path(str(tool))["main"]
    config = tmp_path / "config.toml"
    config.write_text("[packing]\nz_bands=2\ncoarse_res_mm=0.1\n", encoding="utf-8")
    ps = [Placement(i, i, 0, 0, 0.0) for i in range(2)]
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps([dict(file="toy.stl", placement=asdict(p)) for p in ps]))
    out = tmp_path / "result.json"
    args = [
        str(tool),
        "--layout",
        str(layout),
        "--config",
        str(config),
        "--footprints-dir",
        str(tmp_path),
        "--out",
        str(out),
        "--plates",
        "1",
        "--feedback-steps",
        "10",
        "--joint-rotate",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert "--joint-rotate requires --joint" in capsys.readouterr().err
    assert not out.exists()

    masks = [{0.0: np.ones((1, 1), np.uint8)} for _ in ps]
    g = Geometry(masks, masks, masks, np.zeros((1, 1), np.uint8))
    runner = Mock(return_value=(ps, []))
    monkeypatch.setitem(main.__globals__, "_job_cuts", lambda *_: np.array([1.0]))
    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (g, g, 1))
    monkeypatch.setitem(main.__globals__, "repair", runner)
    args.append("--joint")
    main()
    assert len(runner.call_args_list) == 4
    assert all(c.kwargs["rotate"] and c.kwargs["joint"] for c in runner.call_args_list)
    result = json.loads(out.read_text())
    for label in ("adaptive", "fixed", "adaptive_reverse", "fixed_reverse"):
        assert result[label]["rotate"] and result[label]["fine_valid"]
