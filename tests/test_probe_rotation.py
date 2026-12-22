"""Exercise the offline rotation comparison without a licensed Tome mesh."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from plate_packer.config import PackConfig
from plate_packer.diagnostics import Geometry
from plate_packer.feedback import repair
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

    # One upper-band conflict at zero degrees. Turning either piece alone
    # adds a lower collision, but opposing quarter turns clear both bands.
    a = np.array([[0, 0, 2], [2, 2, 1], [2, 2, 0]], np.uint8)
    b = np.array([[0, 1, 0], [2, 0, 0], [0, 1, 2]], np.uint8)
    fields = [{0.0: a, 90.0: np.rot90(a)}, {0.0: b, 270.0: np.rot90(b, -1)}]
    masks = [{angle: (m != 0).astype(np.uint8) for angle, m in v.items()} for v in fields]
    g = Geometry(masks, masks, fields, np.zeros((3, 3), np.uint8))
    with pytest.raises(ValueError, match="requires joint"):
        repair(g, ps, 2, steps=10, seed=0, rotate=True)
    assert repair(g, ps, 2, steps=10, seed=0, joint=True)[0] == ps
    monkeypatch.setitem(main.__globals__, "_job_cuts", lambda *_: np.array([1.0]))
    monkeypatch.setitem(main.__globals__, "_prepare", lambda *_: (g, g, 1))
    args.append("--joint")
    main()
    result = json.loads(out.read_text())
    for label in ("adaptive", "fixed", "adaptive_reverse", "fixed_reverse"):
        assert result[label]["rotate"] and result[label]["fine_valid"]
        assert result[label]["sizes"] == [2]
        assert [p["angle"] for p in result[label]["layout"]] == [90.0, 270.0]
        assert any(
            sorted(h.get("joint", {}).get("rotated", [])) == [0, 1]
            for h in result[label]["history"]
        )

    args.extend(["--spacing-mm", "0.5"])

    def prepare(*params: object) -> tuple[Geometry, Geometry, int]:
        assert isinstance(params[1], PackConfig) and params[1].spacing_mm == 0.5
        assert params[4] == 1.0
        return g, g, 1

    monkeypatch.setitem(main.__globals__, "_prepare", prepare)
    main()
    report = json.loads(out.read_text())
    assert report["spacing_mm"] == 0.5
    assert report["radius_px"] == 3
    assert report["bands"][0]["mandatory_px"] == 3
    assert report["probes"][0]["joint"] == 0
