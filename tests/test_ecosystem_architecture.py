"""エコシステムのアーキテクチャ責務境界・Library First API・サブパッケージ後方互換の検証。"""
import importlib
import importlib.util
from pathlib import Path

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
    assert ALL_ECOSYSTEM_PACKAGES == {"orpheus_catalog", "mv_pipeline", "model3d", "terpsichore", "daedalus", "aether"}
    roles_by_pkg = {r.package: r for r in ECOSYSTEM_ROLES}
    assert "surface_keyflow_interpolation" in roles_by_pkg["aether"].canonical_for
    assert "keyframe_planning" in roles_by_pkg["daedalus"].canonical_for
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


def test_engine_clis_remain_inspectable_standalone_and_expose_library_apis():
    # orpheus_catalog inspects engine cli.py files without a package context
    aether_cli = _load_file("tools/aether/src/aether/cli.py", "standalone_aether_cli")
    daedalus_cli = _load_file("tools/daedalus/src/daedalus/cli.py", "standalone_daedalus_cli")
    assert aether_cli.parser().prog == "aether"
    assert daedalus_cli.parser().prog == "daedalus"

    aether_api = _load_file("tools/aether/src/aether/api.py", "standalone_aether_api")
    daedalus_api = _load_file("tools/daedalus/src/daedalus/api.py", "standalone_daedalus_api")
    for fn in ("execute", "run_render", "run_keyflow", "run_laplace", "run_render_and_keyflow"):
        assert callable(getattr(aether_api, fn))
    for fn in ("execute", "run_contact", "plan_inbetween", "run_preflight", "run_motion_gate_pipeline"):
        assert callable(getattr(daedalus_api, fn))


def test_model3d_render_ops_split_preserves_all_registered_operations():
    from model3d import ops

    registered = ops.load_all()
    assert {"render.stage", "render.prepare_push", "render.passes", "render.box_room", "render.part_colors"} <= set(registered)
    for mod_name in ("render_ops", "render_passes_ops", "render_diag_ops"):
        lines = (ROOT / f"tools/model3d/src/model3d/ops/{mod_name}.py").read_text(encoding="utf-8").splitlines()
        assert len(lines) < 600, f"{mod_name} is still monolithic ({len(lines)} lines)"
