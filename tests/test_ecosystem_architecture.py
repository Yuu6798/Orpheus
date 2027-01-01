"""エコシステムのアーキテクチャ責務境界・Library First API・サブパッケージ後方互換の検証。"""
import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from mv_pipeline import legacy
from orpheus_catalog.architecture import ALL_ECOSYSTEM_PACKAGES, ECOSYSTEM_ROLES, check_package_boundaries

ROOT = Path(__file__).resolve().parents[1]


def _load_file(rel: str, name: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ecosystem_roles_and_package_import_boundaries():
    assert ALL_ECOSYSTEM_PACKAGES == {"orpheus_catalog", "mv_pipeline", "model3d", "terpsichore", "daedalus", "aether",
                                       "athena"}
    roles_by_pkg = {r.package: r for r in ECOSYSTEM_ROLES}
    assert "surface_keyflow_interpolation" in roles_by_pkg["aether"].canonical_for
    assert "keyframe_planning" in roles_by_pkg["daedalus"].canonical_for
    assert "action_choreography" in roles_by_pkg["athena"].canonical_for
    assert check_package_boundaries(ROOT) == []


def test_mv_pipeline_subpackage_aliases_resolve_to_identical_modules():
    for alias, canonical in (
        ("mv_pipeline.archive_seal", "mv_pipeline.archive.seal"),
        ("mv_pipeline.handoff_job", "mv_pipeline.handoff.job"),
        ("mv_pipeline.song_revision", "mv_pipeline.song.revision"),
        ("mv_pipeline.workflow_prepare", "mv_pipeline.workflow.prepare"),
    ):
        left = importlib.import_module(alias)
        right = importlib.import_module(canonical)
        assert left is right

    import mv_pipeline
    assert mv_pipeline.handoff_packet is importlib.import_module("mv_pipeline.handoff.packet")
    assert legacy.FROZEN_WORKFLOW_ID == "workflow.lyric_mv"
    assert legacy.RECOMMENDED_WORKFLOW_ID == "workflow.lyric_mv_fx"


def test_cli_and_lightweight_aliases_still_import_with_only_the_standard_library():
    # パッケージ移動の前に追加の依存なしで読めた旧名。親の __init__ も読み込む。
    code = """
import importlib
import sys
sys.path.insert(0, sys.argv[1])
from mv_pipeline.cli import parser
parser()
for name in (
    "archive_drive", "archive_paths", "archive_seal", "archive_upload", "handoff_crop",
    "song_history", "song_input", "song_performance", "song_runtime", "song_typeset",
    "workflow_binding", "workflow_chain", "workflow_fx", "workflow_inspection", "workflow_prepare", "workflow_records",
):
    old = importlib.import_module("mv_pipeline." + name)
    assert old is importlib.import_module("mv_pipeline." + name.replace("_", ".", 1))
"""
    subprocess.run([sys.executable, "-IBS", "-X", "utf8", "-c", code, str(ROOT / "src")], check=True, cwd=ROOT, timeout=60)


def test_engine_clis_remain_inspectable_standalone_and_expose_library_apis():
    # orpheus_catalog inspects engine cli.py files without a package context
    aether_cli = _load_file("tools/aether/src/aether/cli.py", "standalone_aether_cli")
    daedalus_cli = _load_file("tools/daedalus/src/daedalus/cli.py", "standalone_daedalus_cli")
    athena_cli = _load_file("tools/athena/src/athena/cli.py", "standalone_athena_cli")
    assert aether_cli.parser().prog == "aether"
    assert athena_cli.parser().prog == "athena"
    assert daedalus_cli.parser().prog == "daedalus"

    aether_api = _load_file("tools/aether/src/aether/api.py", "standalone_aether_api")
    daedalus_api = _load_file("tools/daedalus/src/daedalus/api.py", "standalone_daedalus_api")
    for fn in ("execute", "run_render", "run_keyflow", "run_laplace", "run_render_and_keyflow"):
        assert callable(getattr(aether_api, fn))
    for fn in ("execute", "run_contact", "plan_inbetween", "run_preflight", "run_motion_gate_pipeline"):
        assert callable(getattr(daedalus_api, fn))


def test_model3d_render_ops_split_preserves_all_registered_operations():
    ops = pytest.importorskip("model3d.ops")

    registered = ops.load_all()
    assert {"render.stage", "render.prepare_push", "render.passes", "render.box_room", "render.part_colors"} <= set(registered)
    for mod_name in ("render_ops", "render_passes_ops", "render_diag_ops"):
        lines = (ROOT / f"tools/model3d/src/model3d/ops/{mod_name}.py").read_text(encoding="utf-8").splitlines()
        assert len(lines) < 600, f"{mod_name} is still monolithic ({len(lines)} lines)"


@pytest.mark.parametrize("first", ["render_ops", "render_passes_ops", "render_diag_ops"])
def test_render_modules_can_be_imported_first(first):
    pytest.importorskip("model3d")
    code = """
import importlib
import sys
from model3d import ops
importlib.import_module("model3d.ops." + sys.argv[1])
from model3d.ops import render_ops, render_passes_ops, render_diag_ops
assert render_ops.render_passes is render_passes_ops.render_passes
assert render_ops.box_room is render_diag_ops.box_room
assert ops.load_all()["render.passes"].function is render_passes_ops.render_passes
"""
    subprocess.run([sys.executable, "-c", code, first], check=True, cwd=ROOT, timeout=60)
