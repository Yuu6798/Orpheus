"""任意の extra が足りない環境で、黙って緑にならないよう最初と最後に知らせる（止めはしない。CI は skip を不合格にする）。
あわせて全テストを 3 層（unit / integration / external）へ自動分類し、ローカルでの高速選別実行（`-m unit` 等）を可能にする。
"""
from importlib.util import find_spec
from pathlib import Path

import pytest

EXTRAS = {"analysis": ("librosa",), "fx": ("cv2",), "japanese": ("janome", "wordfreq"), "model3d": ("model3d",)}
missing = [extra for extra, modules in EXTRAS.items() if not all(map(find_spec, modules))]
SYNC = "uv sync --locked " + " ".join(f"--extra {extra}" for extra in EXTRAS)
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


def pytest_collection_modifyitems(config, items):
    for item in items:
        existing = {mark.name for mark in item.iter_markers()}
        if existing & TIER_MARKERS:
            continue
        fname = Path(str(item.fspath)).name
        if "blender" in existing or "blender" in fname:
            item.add_marker(pytest.mark.external)
        elif fname.startswith(INTEGRATION_PREFIXES):
            item.add_marker(pytest.mark.integration)
        else:
            item.add_marker(pytest.mark.unit)


def pytest_report_header():
    return f"注意: extra が足りません（{', '.join(missing)}）。関係するテストは skip されます。全部を動かすには: {SYNC}" if missing else None


def pytest_terminal_summary(terminalreporter):
    skipped = len(terminalreporter.stats.get("skipped", ()))
    if missing and skipped:
        terminalreporter.write_line(
            f"未検証あり: {skipped} 件を skip しました（足りない extra: {', '.join(missing)}）。{SYNC}", yellow=True)
