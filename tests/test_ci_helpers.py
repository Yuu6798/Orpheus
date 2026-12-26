"""CI の補助スクリプト: Windows / macOS の分担に漏れが無いこと、許していない skip が不合格になること、PR スコープ判定。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def helper(name, *args):
    return subprocess.run([sys.executable, str(ROOT / ".github" / name), *map(str, args)], capture_output=True, timeout=60)


def scope_for(*paths, event="pull_request"):
    args = ["--event", event]
    if paths:
        args += ["--paths", *paths]
    done = helper("ci-scope.py", *args)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return json.loads(done.stdout.decode("utf-8"))


def test_desktop_parts_cover_every_test_file_except_the_fixed_reference_comparisons():
    parts = [helper("list-desktop-tests.py", part, 2).stdout for part in (0, 1)]
    assert all(b"\r" not in part for part in parts)
    listed = [name for part in parts for name in part.decode().split()]
    every = {path.relative_to(ROOT).as_posix() for folder in ("tests", "tools/model3d/tests")
             for path in (ROOT / folder).glob("test_*.py")}
    assert len(listed) == len(set(listed)) and set(listed) < every
    assert {Path(name).name for name in every - set(listed)} == {
        "test_output_golden.py", "test_dance_compat.py", "test_m3d_output_golden.py"}


@pytest.mark.parametrize(("reasons", "allowed", "code"), [
    ((), (), 0), (("symlinks unavailable",), ("symlink",), 0), (("symlinks unavailable",), (), 1),
    (("symlinks unavailable", "could not import 'cv2'"), ("symlink",), 1)])
def test_only_the_named_skip_reasons_are_accepted(tmp_path, reasons, allowed, code):
    skipped = "".join(f'<testcase classname="a" name="s"><skipped message="{text}"/></testcase>' for text in reasons)
    report = tmp_path / "report.xml"
    report.write_text(f'<testsuite><testcase classname="a" name="ran"/>{skipped}</testsuite>', encoding="utf-8")
    assert helper("assert-no-pytest-skips.py", report, *allowed).returncode == code
    report.write_text("<testsuite/>", encoding="utf-8")
    assert helper("assert-no-pytest-skips.py", report).returncode == 1


def test_ci_scope_skips_heavy_jobs_on_docs_only_pr():
    flags = scope_for("docs/runbook.md", "README.md")
    assert flags["python"] is True
    for skipped in ("distribution", "python_core_smokes", "python_terpsichore", "python_daedalus", "python_aether",
                    "python_desktop", "node", "render_smoke", "dependency_audit", "blender_vrm"):
        assert flags[skipped] is False, skipped


def test_ci_scope_isolates_terpsichore_daedalus_model3d_and_node():
    terp = scope_for("tools/terpsichore/src/terpsichore/retarget.py")
    assert terp["python_terpsichore"] is True and terp["distribution"] is True and terp["blender_terpsichore"] is True
    assert terp["blender_daedalus"] is True and terp["blender_model3d"] is False
    assert terp["python_desktop"] is False and terp["node"] is False and terp["render_smoke"] is False
    assert terp["dependency_audit"] is False and terp["python_daedalus"] is False

    daed = scope_for("tools/daedalus/src/daedalus/cli.py")
    assert daed["python_daedalus"] is True and daed["blender_vrm"] is True and daed["blender_daedalus"] is True
    assert daed["blender_model3d"] is False and daed["blender_terpsichore"] is False
    assert daed["distribution"] is False and daed["python_desktop"] is False and daed["render_smoke"] is False
    assert daed["python_aether"] is False

    m3d = scope_for("tools/model3d/src/model3d/mesh.py")
    assert m3d["distribution"] is True and m3d["python_core_smokes"] is True and m3d["python_desktop"] is True
    assert m3d["blender_model3d"] is True and m3d["blender_daedalus"] is True
    assert m3d["node"] is False and m3d["render_smoke"] is False and m3d["python_terpsichore"] is False

    ffmpeg_sync = scope_for("tools/model3d/src/model3d/ffmpeg_tool.py")
    assert ffmpeg_sync["python_terpsichore"] is True

    ui = scope_for("renderer/src/Composition.tsx", "tests/ui/workbench.test.mjs")
    assert ui["node"] is True and ui["render_smoke"] is True
    assert ui["python"] is False and ui["distribution"] is False and ui["blender_vrm"] is False

    comparison_html = scope_for("tools/terpsichore/src/terpsichore/comparison.html")
    assert comparison_html["node"] is True and comparison_html["render_smoke"] is True
    assert comparison_html["python_terpsichore"] is True and comparison_html["distribution"] is True

    # tests/ui/scripts.test.mjs checks every tracked *.html page across the repo.
    for html in ("Windows-Help.html", "tools/preview/compare.html", "tools/daedalus/src/daedalus/viewer/viewer.html"):
        assert scope_for(html)["node"] is True, html

    lyric_fixture = scope_for("examples/lyric-motion/timing.json")
    assert lyric_fixture["node"] is True and lyric_fixture["render_smoke"] is True and lyric_fixture["distribution"] is True

    e2e_py = scope_for("tests/ui/e2e/fixture.py")
    assert e2e_py["python"] is True and e2e_py["node"] is True and e2e_py["render_smoke"] is True


@pytest.mark.parametrize(("path", "extra"), [
    ("tools/aether/src/aether/bake.py", set()),
    ("tools/aether/tests/test_render.py", set()),
    (".github/check-aether.py", set()),
    ("tools/aether/src/aether/viewer/splat.html", {"node"}),
    ("tools/aether/pyproject.toml", {"dependency_audit"}),
    ("tools/aether/uv.lock", {"dependency_audit"}),
])
def test_ci_scope_runs_the_isolated_aether_checks(path, extra):
    enabled = {key for key, value in scope_for(path).items() if value}
    assert enabled == {"python", "python_aether"} | extra


def test_ci_scope_fails_open_on_push_unknown_and_shared_files():
    assert all(scope_for(event="push").values())
    assert all(scope_for("pyproject.toml").values())
    assert all(scope_for(".github/workflows/ci.yml").values())
    assert all(scope_for("brand_new_unrecognized_file.toml").values())


def test_ci_scope_writes_github_output(tmp_path):
    out = tmp_path / "github_output.txt"
    done = helper("ci-scope.py", "--event", "pull_request", "--paths", "tools/daedalus/uv.lock", "--github-output", out)
    assert done.returncode == 0
    lines = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    assert lines["python_daedalus"] == "true" and lines["dependency_audit"] == "true"
    assert lines["node"] == "false" and lines["python_desktop"] == "false"


def test_ci_workflow_wires_every_scope_flag_and_pins_every_action():
    import re
    import runpy

    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "\t" not in ci
    flags = runpy.run_path(str(ROOT / ".github/ci-scope.py"))["FLAGS"]
    for flag in flags:
        assert f"      {flag}: ${{{{ steps.scope.outputs.{flag} }}}}" in ci, flag
        assert f"needs.changes.outputs.{flag}" in ci, flag
    uses = [line.strip() for line in ci.splitlines() if re.match(r"^\s*uses:\s+", line)]
    assert uses
    for line in uses:
        assert re.match(r"^uses:\s+[\w.-]+/[\w.-]+@[0-9a-f]{40}\s+#\s+v\d+", line), line
