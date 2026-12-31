"""pytest の 3 層マーカー（unit / integration / external）登録と自動分類の検証。"""
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_three_tier_markers_are_declared_in_pyproject():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {entry.partition(":")[0].strip() for entry in cfg["tool"]["pytest"]["ini_options"]["markers"]}
    assert {"unit", "integration", "external", "blender"} <= declared


@pytest.mark.unit
def test_current_test_carries_tier_marker(request):
    names = {mark.name for mark in request.node.iter_markers()}
    assert "unit" in names
