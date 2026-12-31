"""本体と model3d のどちらを単独で収集しても -m でテストの種類を選べるようにする。"""
from pathlib import Path

import pytest

TIER_MARKERS = frozenset({"unit", "integration", "external"})
INTEGRATION_PREFIXES = (
    "test_distribution",
    "test_output_golden",
    "test_m3d_output_golden",
    "test_dance_compat",
    "test_deliver",
    "test_song",
    "test_workbench",
    "test_archive",
    "test_handoff",
    "test_fx_render",
    "test_fx_draft",
)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if config.rootpath != Path(__file__).resolve().parent:
        return
    for item in items:
        existing = {mark.name for mark in item.iter_markers()}
        if existing & TIER_MARKERS:
            continue
        fname = item.path.name
        if "blender" in existing or "blender" in fname:
            item.add_marker(pytest.mark.external)
        elif fname.startswith(INTEGRATION_PREFIXES):
            item.add_marker(pytest.mark.integration)
        else:
            item.add_marker(pytest.mark.unit)
