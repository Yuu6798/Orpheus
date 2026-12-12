"""Operation effects are declarations. They must be explicit, including for in-process work."""
from model3d import ops


def test_installed_operations_declare_their_execution_requirements():
    for item in ops.describe():
        if not ops.get(item["operation"]).function.__module__.startswith("model3d.ops."):
            continue
        c = item.get("capability", {})
        assert c.get("network_mode") in {"never", "recipe-defined"}, item["operation"]
        assert c.get("external_process_mode") in {"never", "always", "opt-in"}, item["operation"]
        if c["external_process_mode"] == "never":
            assert not c.get("tools"), item["operation"]
        else:
            assert c.get("tools"), item["operation"]
        if c["network_mode"] == "recipe-defined":
            assert c.get("network_note"), item["operation"]


def test_discovery_does_not_use_prefixes_as_executable_requirements():
    operations = {row["operation"]: row["capability"] for row in ops.describe() if "capability" in row}
    for name in ("check.arm_overlap", "check.pushout_moves", "cloth.lining_gap", "model.recolor",
                 "motion.spring_bones", "render.show", "texture.apply_to_blend", "vrm.avoid_hair_arm"):
        assert operations[name]["tools"] == ["blender"]
        assert operations[name]["external_process_mode"] == "always"
    for name in ("check.motion", "model.face_shapes", "motion.resample_keypoints", "plan.lights",
                 "render.afterimage", "render.composite_fx", "texture.view_parts"):
        assert operations[name]["external_process_mode"] == "never"
    for name in ("external.run", "generate.initial_model", "blender.run_script", "render.show"):
        assert operations[name]["network_mode"] == "recipe-defined"
    assert "hooks" in operations["render.show"]["network_note"]
    notebook = operations["motion.extract_s3d_colab"]
    assert notebook["network_mode"] == notebook["external_process_mode"] == "never"
    assert "Colab" in notebook["network_note"]


def test_video_tools_distinguish_required_and_optional_decoding():
    for name in ("render.assemble", "check.video_frames", "check.colors"):
        capability = ops.get(name).capability
        assert capability["tools"] == ["ffmpeg"]
        requirement, = capability["tool_requirements"]
        assert requirement["parameter"] == requirement["context_tool"] == "ffmpeg"
        assert requirement["bundled_by"] == "imageio-ffmpeg"
        if name == "check.colors":
            assert requirement["required"] is False
            assert capability["external_process_mode"] == "opt-in"
        else:
            assert requirement.get("required", True)
            assert capability["external_process_mode"] == "always"
    # The optional declaration must not leak to other operations, even after editing a result.
    exposed = {item["operation"]: item["capability"] for item in ops.describe() if "capability" in item}
    exposed["check.colors"]["tool_requirements"][0]["required"] = True
    assert ops.get("check.colors").capability["tool_requirements"][0]["required"] is False
