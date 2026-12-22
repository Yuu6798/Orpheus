import copy
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orpheus_catalog import capabilities_cli, runtime
from orpheus_catalog.schemas import validation_errors


def executable(tmp_path, name):
    path = tmp_path / name
    path.write_text("test executable\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def capability(name, tools=(), *, available=True, mode="always"):
    return {"id": name, "kind": "command", "maturity": "experimental", "summary": name,
            "entrypoint": {"docs": "docs/capabilities.md"},
            "requires": {"extras": [], "tools": list(tools), "tool_requirements": [{"name": tool} for tool in tools],
                         "network": {"mode": "never"}, "external_process": {"mode": mode}},
            "availability": {"available": available, "reason": None}}


def workflow(name, steps, alternatives=()):
    return {"id": name, "kind": "workflow", "maturity": "experimental", "summary": name,
            "docs": "docs/capabilities.md", "steps": [{"capability": step, "required": required} for step, required in steps],
            "availability": {"available": True, "reason": None}, "alternatives": list(alternatives)}


class FakeProbe:
    active = False

    def __init__(self, states=None, **kwargs):
        self.states, self.calls = dict(states or {}), []
        self.active = kwargs.get("active", False)

    def tool(self, requirement):
        name = requirement["name"]
        self.calls.append(name)
        return runtime.check_result(name, self.states.get(name, "pass"), f"measured {name}")

    def extra(self, name):
        return runtime.check_result(f"extra:{name}", "pass", "installed")


def test_discovery_never_starts_blender_and_leaves_its_execution_unknown(monkeypatch, tmp_path):
    blender = executable(tmp_path, "blender")
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("discovery launched a process"))
    probe = runtime.RuntimeProbe(root=tmp_path, tools={"blender": str(blender)})
    assert probe.tool({"name": "blender"})["status"] == "unknown"
    assert "未検査" in probe.tool({"name": "blender"})["reason"]
    assert runtime.RuntimeProbe(root=tmp_path).tool({"name": "blender"})["status"] == "unknown"


def test_doctor_runs_only_selected_dependencies(monkeypatch):
    probe = FakeProbe(active=True)
    monkeypatch.setattr(runtime, "RuntimeProbe", lambda **kwargs: probe)
    catalog = {"capabilities": [capability("mv.fx.render", ["ffmpeg"]), capability("model3d.render", ["blender"])],
               "workflows": [workflow("workflow.fx", [("mv.fx.render", True)])]}
    report = runtime.doctor(catalog, target="workflow.fx")
    assert probe.calls == ["ffmpeg"]
    assert report["availability"]["runnable"] is True
    assert report["maturity"] == "experimental"
    assert validation_errors("doctor", report) == []


def test_version_timeout_and_wrong_executable_are_not_success(monkeypatch, tmp_path):
    binary = executable(tmp_path, "node")
    monkeypatch.setenv("ORPHEUS_NODE", str(binary))
    calls = []

    def timeout(argv, **kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(runtime.subprocess, "run", timeout)
    report = runtime.RuntimeProbe(active=True, root=tmp_path, timeout=0.25).tool({"name": "node"})
    assert report["status"] == "fail" and "timeout" in report["reason"]
    assert "doctor --timeout 30" in report["reason"]
    assert calls[0]["timeout"] == 0.25 and calls[0]["stdin"] is subprocess.DEVNULL
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="unrelated program", stderr=""))
    assert runtime.RuntimeProbe(active=True, root=tmp_path).tool({"name": "node"})["status"] == "unknown"
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="v20.0.0\n", stderr=""))
    assert runtime.RuntimeProbe(active=True, root=tmp_path).tool({"name": "node"})["status"] == "fail"


def test_discovery_checks_node_version_with_a_timeout(monkeypatch, tmp_path):
    binary = executable(tmp_path, "node")
    monkeypatch.setenv("ORPHEUS_NODE", str(binary))
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs["timeout"]))
        return SimpleNamespace(returncode=0, stdout="v20.0.0\n", stderr="")

    monkeypatch.setattr(runtime.subprocess, "run", run)
    report = runtime.RuntimeProbe(root=tmp_path, timeout=0.25).tool({"name": "node"})
    assert report["status"] == "fail"
    assert calls == [([str(binary), "--version"], 0.25)]


def test_explicit_browser_failure_does_not_find_or_download_a_replacement(monkeypatch, tmp_path):
    monkeypatch.setenv("ORPHEUS_BROWSER", str(tmp_path / "missing-browser"))
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("missing browser was launched"))
    result = runtime.RuntimeProbe(active=True, root=tmp_path).tool({"name": "browser"})
    assert result["status"] == "fail" and result["source"] == "ORPHEUS_BROWSER"


def test_diagnostics_follow_browser_and_blender_path_semantics(monkeypatch, tmp_path):
    other = executable(tmp_path, "elsewhere")
    monkeypatch.setattr(runtime.shutil, "which", lambda value: str(other))
    monkeypatch.setenv("ORPHEUS_BROWSER", "chrome")
    probe = runtime.RuntimeProbe(root=tmp_path, tools={"blender": "blender"})
    assert probe.tool({"name": "browser"})["status"] == "fail"  # Remotion does not search PATH for this override.
    assert probe.tool({"name": "blender"})["status"] == "fail"  # The model3d launcher requires an absolute path.


def test_command_names_do_not_fall_back_to_unsearched_local_files(monkeypatch, tmp_path):
    executable(tmp_path, "custom-node")
    monkeypatch.setenv("ORPHEUS_NODE", "custom-node")
    monkeypatch.setattr(runtime.shutil, "which", lambda value: None)
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("unresolvable command was launched"))
    assert runtime.RuntimeProbe(root=tmp_path).tool({"name": "node"})["status"] == "fail"


def test_ffprobe_relative_override_uses_the_callers_directory(monkeypatch, tmp_path):
    caller, repo = tmp_path / "caller", tmp_path / "repo"
    (caller / "tools").mkdir(parents=True)
    repo.mkdir()
    binary = executable(caller / "tools", "ffprobe")
    monkeypatch.chdir(caller)
    monkeypatch.setenv("ORPHEUS_FFPROBE", "./tools/ffprobe")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="ffprobe version 7.1.5\n", stderr="")

    monkeypatch.setattr(runtime.subprocess, "run", run)
    result = runtime.RuntimeProbe(active=True, root=repo).tool({"name": "ffprobe"})
    assert result["status"] == "pass" and result["path"] == str(binary)
    assert calls == [[str(binary), "-version"]]


def test_managed_browser_checks_the_installed_version_without_downloading(monkeypatch, tmp_path):
    monkeypatch.delenv("ORPHEUS_BROWSER", raising=False)
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "x86_64")
    package = tmp_path / "node_modules/@remotion/renderer"
    (package / "dist/browser").mkdir(parents=True)
    (package / "package.json").write_text('{"version":"4.0.532"}')
    (package / "dist/browser/get-chrome-download-url.js").write_text("exports.TESTED_VERSION = '149.0.0.0';")
    cache = tmp_path / "node_modules/.remotion/chrome-headless-shell"
    folder = cache / "linux64/chrome-headless-shell-linux64"
    folder.mkdir(parents=True)
    executable(folder, "chrome-headless-shell")
    (cache / "VERSION").write_text("148.0.0.0")
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("browser inspection launched a process"))
    assert runtime.RuntimeProbe(root=tmp_path).tool({"name": "browser"})["status"] == "fail"
    (cache / "VERSION").write_text("149.0.0.0")
    result = runtime.RuntimeProbe(root=tmp_path).tool({"name": "browser"})
    assert result["status"] == "unknown" and result["source"] == "remotion-cache"
    assert "未検査" in result["reason"]


def test_loopback_connect_refusal_is_not_hidden_by_successful_bind(monkeypatch):
    calls = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append("closed")

        def settimeout(self, timeout):
            assert 0 < timeout <= 1

        def bind(self, address):
            calls.append("bind")
            assert address == ("127.0.0.1", 0)

        def listen(self, count):
            calls.append("listen")

        def getsockname(self):
            return ("127.0.0.1", 12345)

        def connect(self, address):
            calls.append("connect")
            raise PermissionError("simulated no-loopback connect")

    monkeypatch.setattr(runtime.socket, "socket", lambda *args: Socket())
    result = runtime.loopback_check(0.2)
    assert result["status"] == "fail" and "simulated no-loopback connect" in result["reason"]
    assert calls == ["bind", "listen", "connect", "closed", "closed"]


def test_loopback_bind_refusal_is_reported_as_measured_failure(monkeypatch):
    def refuse(*args):
        raise PermissionError("simulated socket prohibition")
    monkeypatch.setattr(runtime.socket, "socket", refuse)
    result = runtime.loopback_check(0.2)
    assert result["status"] == "fail" and "simulated socket prohibition" in result["reason"]


def test_required_workflow_dependency_blocks_without_changing_available():
    catalog = {"capabilities": [capability("mv.render", ["loopback"]), capability("mv.inspect", ["optional"])],
               "workflows": [workflow("workflow.mv", [("mv.render", True), ("mv.inspect", False)])]}
    runtime.apply_runtime(catalog, probe=FakeProbe({"loopback": "fail", "optional": "unknown"}))
    availability = catalog["workflows"][0]["availability"]
    assert availability["available"] is True and availability["runnable"] is False
    assert availability["blocked_by"] == [{"requirement": "loopback", "status": "fail", "reason": "measured loopback", "capability": "mv.render"}]
    runtime.apply_runtime(catalog, probe=FakeProbe({"optional": "fail"}))
    assert catalog["workflows"][0]["availability"]["runnable"] is True


def test_unknown_metadata_and_unconfigured_tools_never_become_true():
    catalog = {"capabilities": [capability("mv.unknown", mode="unknown"), capability("model3d.custom", ["configured-process"])], "workflows": []}
    runtime.apply_runtime(catalog, probe=FakeProbe({"configured-process": "unknown"}))
    assert all(item["availability"]["runnable"] is None for item in catalog["capabilities"])
    assert all(item["availability"]["blocked_by"] for item in catalog["capabilities"])


def test_optional_vlm_is_not_a_prerequisite_for_local_inspection():
    item = capability("mv.inspect.check", ["ffmpeg", "optional-vlm-adapter"])
    item["requires"]["tool_requirements"][1]["required"] = False
    probe = FakeProbe({"optional-vlm-adapter": "unknown"})
    runtime.apply_runtime({"capabilities": [item], "workflows": []}, probe=probe)
    assert item["availability"]["runnable"] is True and probe.calls == ["ffmpeg"]


def test_only_declared_and_runnable_equivalent_workflow_can_be_an_alternative():
    catalog = {"capabilities": [capability("mv.render", ["loopback"]), capability("mv.fx", ["ffmpeg"])],
               "workflows": [workflow("workflow.old", [("mv.render", True)], [{"id": "workflow.equivalent", "scope": "same lyrics MV"}]),
                             workflow("workflow.equivalent", [("mv.fx", True)]),
                             workflow("workflow.unrelated_one_image", [("mv.fx", True)])]}
    runtime.apply_runtime(catalog, probe=FakeProbe({"loopback": "fail"}))
    assert catalog["workflows"][0]["availability"]["alternative"] == {"id": "workflow.equivalent", "scope": "same lyrics MV"}
    runtime.apply_runtime(catalog, probe=FakeProbe({"loopback": "fail", "ffmpeg": "unknown"}))
    assert "alternative" not in catalog["workflows"][0]["availability"]
    catalog["workflows"][0]["alternatives"] = []
    runtime.apply_runtime(catalog, probe=FakeProbe({"loopback": "fail"}))
    assert "alternative" not in catalog["workflows"][0]["availability"]


def test_brief_preserves_registered_state_and_explains_runtime_block():
    item = capability("mv.render", ["loopback"])
    runtime.apply_runtime({"capabilities": [item], "workflows": []}, probe=FakeProbe({"loopback": "fail"}))
    result = capabilities_cli.brief_item(item)
    assert result["available"] is True and result["runnable"] is False
    assert result["runtime_check"] == "discovery"
    assert result["blocked_by"][0]["reason"] == "measured loopback"
    assert validation_errors("brief", {"schema_version": capabilities_cli.BRIEF_SCHEMA, "results": [result]}) == []


@pytest.mark.parametrize("active", [False, True])
def test_ffmpeg_uses_the_probed_shared_resolver_in_both_modes(monkeypatch, tmp_path, active):
    module, calls = ModuleType("mv_pipeline.ffmpeg_runtime"), []
    binary = executable(tmp_path, "ffmpeg")
    def resolve(**kwargs):
        calls.append(kwargs)
        return {"path": str(binary), "source": "bundled", "version": "ffmpeg version 9.1",
                "runnable": True if kwargs["probe"] else None, "fallbacks": [], "error": None}
    module.resolve_ffmpeg = resolve
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = runtime.RuntimeProbe(active=active, root=tmp_path, timeout=1.5).tool({"name": "ffmpeg"})
    assert result["status"] == "pass" and result["source"] == "bundled" and result["version"] == "ffmpeg version 9.1"
    assert calls == [{"probe": True, "timeout": 1.5}]


def test_discovery_uses_ffmpeg_fallback_evidence_without_probing_the_bundle_again(monkeypatch, tmp_path):
    module = ModuleType("mv_pipeline.ffmpeg_runtime")
    selected = {"path": str(executable(tmp_path, "ffmpeg")), "source": "path", "version": "7.1",
                "runnable": True, "fallbacks": [{"path": "/blocked/bundle", "source": "bundled", "reason": "execution denied"}], "error": None}
    module.resolve_ffmpeg = lambda **kwargs: selected
    module.bundled_ffmpeg = lambda: pytest.fail("discovery inspected the unused bundle")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    report = runtime.RuntimeProbe(root=tmp_path).tool({"name": "ffmpeg"})
    assert report["status"] == "pass" and report["source"] == "path"
    assert report["fallbacks"][0]["reason"] == "execution denied"
    selected.update(path=None, runnable=False, error="explicit binary denied")
    assert runtime.RuntimeProbe(root=tmp_path).tool({"name": "ffmpeg"})["status"] == "fail"


def test_doctor_warns_when_selected_ffmpeg_differs_from_the_bundle(monkeypatch, tmp_path):
    module = ModuleType("mv_pipeline.ffmpeg_runtime")
    selected = {"path": str(executable(tmp_path, "ffmpeg-system")), "source": "system", "version": "7.1",
                "runnable": True, "fallbacks": [], "error": None}
    bundle = executable(tmp_path, "ffmpeg-bundled")
    module.resolve_ffmpeg = lambda **kwargs: selected
    module.bundled_ffmpeg = lambda: str(bundle)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs["timeout"]))
        return SimpleNamespace(returncode=0, stdout="ffmpeg version 9.0.2 Copyright\n", stderr="")

    monkeypatch.setattr(runtime.subprocess, "run", run)
    result = runtime.RuntimeProbe(active=True, root=tmp_path, timeout=0.5).tool({"name": "ffmpeg"})
    assert result["status"] == "pass" and result["warnings"]
    assert result["bundled"]["version"] == "9.0.2"
    assert calls == [([str(bundle), "-version"], 0.5)]
    selected["fallbacks"] = [{"path": str(bundle), "source": "bundled", "reason": "execution denied"}]
    result = runtime.RuntimeProbe(active=True, root=tmp_path).tool({"name": "ffmpeg"})
    assert result["status"] == "pass" and result["bundled"]["reason"] == "execution denied"
    assert len(calls) == 1  # The already observed rejection is not retried.


def test_3d_ffmpeg_cannot_be_inferred_from_the_mv_selection(tmp_path):
    report = runtime.RuntimeProbe(active=True, root=tmp_path).tool({"name": "ffmpeg", "context_tool": "ffmpeg"})
    assert report["status"] == "unknown" and "recipe" in report["reason"]


def test_doctor_cli_reports_failures_with_exit_one_and_argument_errors_with_two(monkeypatch, capsys):
    catalog = {"capabilities": [capability("mv.render", ["loopback"])], "workflows": []}
    monkeypatch.setattr(capabilities_cli, "build_catalog", lambda **kwargs: copy.deepcopy(catalog))
    monkeypatch.setattr(runtime, "RuntimeProbe", lambda **kwargs: FakeProbe({"loopback": "fail"}, active=True))
    assert capabilities_cli.main(["doctor", "mv.render"]) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["ok"] is True and response["result"]["availability"]["runnable"] is False
    assert validation_errors("doctor", response["result"]) == []
    assert capabilities_cli.main(["doctor", "mv.render", "--tool", "bad=value"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "ARGUMENT_ERROR"


@pytest.mark.parametrize("timeout", [0, -1, 31, float("inf"), float("nan")])
def test_timeout_must_be_finite_and_bounded(timeout):
    with pytest.raises(ValueError):
        runtime.RuntimeProbe(timeout=timeout)


def test_remotion_entrypoints_require_loopback():
    from orpheus_catalog.capability_catalog import MV_RUNTIME, TOOL_RESOLUTION
    for path in (("render",), ("preview",), ("resume",), ("layer", "render")):
        assert "loopback" in MV_RUNTIME[path]["tools"]
    assert TOOL_RESOLUTION["loopback"]["resolution"] == "local-bind-and-connect"


def test_only_media_rendering_declares_the_renderer_encoder():
    from orpheus_catalog.capability_catalog import MV_RUNTIME, TOOL_RESOLUTION

    targets = {path for path, meta in MV_RUNTIME.items() if "remotion-ffmpeg" in meta.get("tools", [])}
    assert targets == {("render",), ("preview",), ("resume",)}
    assert TOOL_RESOLUTION["remotion-ffmpeg"]["bundled_by"] == "remotion"


def test_search_never_starts_the_encoder_or_resolves_node_for_it(tmp_path, monkeypatch):
    probe = runtime.RuntimeProbe(root=tmp_path)
    monkeypatch.setattr(probe, "_run", lambda *a, **k: pytest.fail("discovery must not launch the compositor"))
    check = probe.tool({"name": "remotion-ffmpeg"})
    assert check["status"] == "unknown" and "doctor" in check["reason"]


@pytest.mark.parametrize("returncode, version, status", [
    (0, "ffmpeg version n7.1", "pass"),
    (0, "different binary", "unknown"),
    (3221225477, "", "fail"),
])
def test_render_doctor_probes_real_renderer_path_even_with_an_override(
        tmp_path, monkeypatch, returncode, version, status):
    node = executable(tmp_path, "node")
    (tmp_path / "renderer").mkdir()
    script = executable(tmp_path / "renderer", "tool-path.mjs")
    bundled = executable(tmp_path, "renderer ffmpeg")
    other = executable(tmp_path, "system-ffmpeg")
    monkeypatch.setenv("ORPHEUS_NODE", str(node))
    monkeypatch.setenv("ORPHEUS_FFMPEG", str(other))
    calls = []

    def run(argv, **kwargs):
        assert kwargs["timeout"] == 0.75
        calls.append(argv)
        if argv == [str(node), "--version"]:
            return SimpleNamespace(returncode=0, stdout="v24.0.0", stderr="")
        if argv == [str(node), str(script), "ffmpeg"]:
            return SimpleNamespace(returncode=0, stdout=str(bundled), stderr="")
        assert argv == [str(bundled), "-version"]
        return SimpleNamespace(returncode=returncode, stdout=version, stderr="")

    monkeypatch.setattr(runtime.subprocess, "run", run)
    catalog = {"capabilities": [capability("mv.render", ["remotion-ffmpeg"])], "workflows": []}
    report = runtime.doctor(catalog, target="mv.render", timeout=0.75, root=tmp_path)
    assert len(calls) == 3
    check, = report["checks"]
    assert check["id"] == "remotion-ffmpeg" and check["source"] == "remotion"
    assert check["status"] == status and check["path"] == str(bundled.resolve())
    assert report["availability"]["runnable"] is {"pass": True, "fail": False, "unknown": None}[status]
    assert validation_errors("doctor", report) == []
    if returncode:
        assert str(returncode) in check["reason"]


def test_renderer_tool_resolution_failure_never_runs_a_path_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    probe = runtime.RuntimeProbe(active=True, root=tmp_path)
    (tmp_path / "renderer").mkdir()
    script = executable(tmp_path / "renderer", "tool-path.mjs")
    node = executable(tmp_path, "node")
    monkeypatch.setenv("ORPHEUS_NODE", str(node))

    def run(argv, **kwargs):
        if argv == [str(node), "--version"]:
            return True, "v24.0.0"
        assert argv == [str(node), str(script), "ffmpeg"]
        return True, "relative-untrusted-name"

    monkeypatch.setattr(probe, "_run", run)
    check = probe.tool({"name": "remotion-ffmpeg"})
    assert check["status"] == "fail" and "解決できません" in check["reason"]


def test_renderer_ffmpeg_uses_bundled_libraries(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    probe = runtime.RuntimeProbe(active=True, root=tmp_path)
    (tmp_path / "renderer").mkdir()
    script = executable(tmp_path / "renderer", "tool-path.mjs")
    node = executable(tmp_path, "node")
    bundled = executable(tmp_path / "renderer", "ffmpeg")
    monkeypatch.setenv("ORPHEUS_NODE", str(node))

    def run(argv, **kwargs):
        if argv == [str(node), "--version"]:
            return True, "v24.0.0"
        if argv == [str(node), str(script), "ffmpeg"]:
            return True, str(bundled)
        assert argv == [str(bundled), "-version"]
        assert kwargs["extra_env"] == {"DYLD_LIBRARY_PATH": str(bundled.parent)}
        return True, "ffmpeg version n7.1"

    monkeypatch.setattr(probe, "_run", run)
    check = probe.tool({"name": "remotion-ffmpeg"})
    assert check["status"] == "pass" and check["source"] == "remotion"


def test_ffprobe_is_not_required_and_node_is_not_started_for_it(tmp_path, monkeypatch):
    monkeypatch.delenv("ORPHEUS_FFPROBE", raising=False)
    probe = runtime.RuntimeProbe(active=True, root=tmp_path)
    monkeypatch.setattr(probe, "_run", lambda *a, **k: pytest.fail("no process is needed"))
    assert probe.tool({"name": "ffprobe"})["status"] == "pass"
