"""エコシステム横断の依存バージョン統一（exact pin）とパッケージ allowlist 自動同期の検査。"""
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "check-ecosystem-pins.py"


@pytest.fixture(scope="module")
def pins_guard():
    spec = importlib.util.spec_from_file_location("check_ecosystem_pins", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ecosystem_pins_and_allowlists_are_consistent(pins_guard):
    assert pins_guard.check_pins(ROOT) == []
    assert pins_guard.check_allowlists(ROOT) == []


def test_pin_drift_across_subprojects_is_detected(pins_guard, tmp_path):
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    sub = tmp_path / "tools" / "terpsichore"
    sub.mkdir(parents=True)
    text = (ROOT / "tools/terpsichore/pyproject.toml").read_text(encoding="utf-8")
    (sub / "pyproject.toml").write_text(text.replace("numpy==2.3.5", "numpy==2.5.5"), encoding="utf-8")
    errors = pins_guard.check_pins(tmp_path)
    assert any("tools/terpsichore/pyproject.toml: numpy==2.5.5 differs from root numpy==2.3.5" in e for e in errors)


def test_allowlist_sync_repairs_stale_only_include(pins_guard, tmp_path):
    sub = tmp_path / "tools" / "aether" / "src" / "aether"
    (sub / "viewer").mkdir(parents=True)
    (sub / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (sub / "extra_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (sub / "viewer" / "splat.html").write_text("<!doctype html>\n", encoding="utf-8")
    (sub / "viewer" / "private.html").write_text("ignored\n", encoding="utf-8")
    pyproject = tmp_path / "tools" / "aether" / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "orpheus-aether"\nlicense = "LicenseRef-PolyForm-Strict-1.0.0"\n\n'
        '[tool.hatch.build]\nonly-include = [\n    "src/aether/__init__.py",\n]\n',
        encoding="utf-8",
    )
    assert pins_guard.check_allowlists(tmp_path) != []
    updated = pins_guard.sync_allowlists(tmp_path)
    assert updated == ["tools/aether/pyproject.toml"]
    assert pins_guard.check_allowlists(tmp_path) == []
    synced = pyproject.read_text(encoding="utf-8")
    assert '"src/aether/extra_mod.py"' in synced
    assert '"src/aether/viewer/splat.html"' in synced
    assert "private.html" not in synced
