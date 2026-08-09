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
