"""Historical import paths still refer to the implementations used by the CLI."""

import pytest


def test_command_entry_points_have_not_moved_for_callers():
    from mv_pipeline import capabilities_cli, cli, cli_commands, io
    from orpheus_catalog import capabilities_cli as catalog

    assert capabilities_cli.main is catalog.main
    assert cli._progress is cli_commands._progress
    assert cli._require_fx is cli_commands._require_fx
    assert cli_commands.PipelineError is io.PipelineError


def test_existing_rendering_scripts_keep_their_imports():
    pytest.importorskip("cv2")
    from mv_pipeline import encode
    from mv_pipeline.dance import camera, compose, passes, passes_layers, passes_scene, passes_spec
    from mv_pipeline.fx import fire, render, sequence, sequence_plan, sequence_render, sequence_spec

    assert compose.camera_matrix is camera.camera_matrix
    assert passes.parse_spec is passes_spec.parse_spec
    assert passes.load_scene is passes_scene.load_scene
    assert passes.compose is passes_layers.compose
    assert sequence.ease is sequence_spec.ease is fire.ease
    assert sequence.plan_frame is sequence_plan.plan_frame
    assert sequence.render_run is sequence_render.render_run
    assert render.audio_filter is encode.audio_filter
    assert render.ffmpeg_command is encode.ffmpeg_command
