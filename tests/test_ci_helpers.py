"""CI の補助スクリプト: テストの分担に漏れが無いこと、許していない skip が不合格になること、PR スコープ判定。"""
import json
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
FLAGS = runpy.run_path(str(ROOT / ".github/ci-scope.py"))["FLAGS"]


def helper(name, *args):
    return subprocess.run([sys.executable, str(ROOT / ".github" / name), *map(str, args)], capture_output=True, timeout=60)


def scope_for(*paths, event="pull_request"):
    args = ["--event", event]
    if paths:
        args += ["--paths", *paths]
    done = helper("ci-scope.py", *args)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return json.loads(done.stdout.decode("utf-8"))


def enabled(*paths):
    return {name for name, value in scope_for(*paths).items() if value}


@pytest.mark.parametrize(("options", "left_out"), [
    ((), set()),
    (("--portable",), {"test_output_golden.py", "test_dance_compat.py", "test_m3d_output_golden.py"}),
])
def test_the_parts_cover_every_test_file_once(options, left_out):
    """Linux では全部。Windows / macOS では、Linux だけが作れる基準との比較を除いた全部。"""
    pytest_options = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    every = {path.relative_to(ROOT).as_posix() for folder in pytest_options["testpaths"]
             for path in (ROOT / folder).rglob("*.py") if path.name.startswith("test_") or path.stem.endswith("_test")}
    parts = [helper("list-tests.py", part, 2, *options).stdout for part in (0, 1)]
    assert all(b"\r" not in part for part in parts)
    listed = [name for part in parts for name in part.decode().split()]
    assert len(listed) == len(set(listed)) and set(listed) <= every
    assert {Path(name).name for name in every - set(listed)} == left_out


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


def test_the_main_tests_always_run_and_docs_need_nothing_else():
    """本体のテストは資料・記録・画面・道具のどれも読むので、python ジョブは判定に関わらず動かす。"""
    job = CI[CI.index("\n  python:\n"):CI.index("\n  terpsichore:\n")]
    assert "\n    if: github.event_name != 'schedule'\n" in job
    assert enabled("docs/runbook.md", "README.md", ".claude/memory/STATUS.md") == set()
    assert enabled("docs/terpsichore-dance.md") == {"python_terpsichore"}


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
    assert ui["python_desktop"] is False and ui["distribution"] is False and ui["blender_vrm"] is False

    launcher = scope_for("Start-Orpheus.cmd")
    assert launcher["distribution"] is True and launcher["python_desktop"] is True and launcher["node"] is False

    comparison_html = scope_for("tools/terpsichore/src/terpsichore/comparison.html")
    assert comparison_html["node"] is True and comparison_html["render_smoke"] is True
    assert comparison_html["python_terpsichore"] is True and comparison_html["distribution"] is True

    # tests/ui/scripts.test.mjs checks every tracked *.html page across the repo.
    for html in ("Windows-Help.html", "tools/preview/compare.html", "tools/daedalus/src/daedalus/viewer/viewer.html"):
        assert scope_for(html)["node"] is True, html

    lyric_fixture = scope_for("examples/lyric-motion/timing.json")
    assert lyric_fixture["node"] is True and lyric_fixture["render_smoke"] is True and lyric_fixture["distribution"] is True

    assert enabled("tests/ui/e2e/fixture.py") == {"node", "render_smoke"}


@pytest.mark.parametrize(("path", "extra"), [
    ("tools/aether/src/aether/bake.py", set()),
    ("tools/aether/tests/test_render.py", set()),
    (".github/check-aether.py", set()),
    ("tools/aether/src/aether/viewer/splat.html", {"node"}),
    ("tools/aether/pyproject.toml", {"dependency_audit"}),
    ("tools/aether/uv.lock", {"dependency_audit"}),
])
def test_ci_scope_runs_the_isolated_aether_checks(path, extra):
    assert enabled(path) == {"python_aether"} | extra


@pytest.mark.parametrize(("path", "extra"), [
    ("tools/athena/src/athena/moves/blade.py", set()),
    ("tools/athena/tests/test_gates.py", set()),
    ("tools/athena/examples/duel.py", set()),
    (".github/check-athena.py", set()),
    ("tools/athena/src/athena/viewer.html", {"node"}),
    ("tools/athena/pyproject.toml", {"dependency_audit"}),
    ("tools/athena/uv.lock", {"dependency_audit"}),
])
def test_ci_scope_runs_the_isolated_athena_checks(path, extra):
    assert enabled(path) == {"python_athena"} | extra


def test_ci_scope_fails_open_on_push_unknown_and_shared_files():
    assert all(scope_for(event="push").values())
    assert all(scope_for("pyproject.toml").values())
    assert all(scope_for(".github/workflows/ci.yml").values())
    assert all(scope_for("brand_new_unrecognized_file.toml").values())


@pytest.mark.parametrize("name", ["evaluations.json", "maturity_assessments.json", "promotion.json", "formats.json",
                                  "tool_parameters.json", "catalog_tools.py"])
def test_ci_scope_checks_records_on_linux_only(name):
    record = f"src/orpheus_catalog/{name}"
    assert (ROOT / record).is_file()
    assert enabled(record, "docs/evaluations.md") == set()
    daedalus = "tools/daedalus/src/daedalus/cli.py"
    assert enabled(record, daedalus) == enabled(daedalus)
    assert scope_for(record, "src/orpheus_catalog/evaluations.py")["python_desktop"] is True


def test_the_filter_works_in_the_checkout_that_the_workflow_makes(tmp_path):
    """ci.yml に書いた深さと比べる相手のまま、main と合わせたコミットから PR の変更だけを見分ける。"""
    job = CI[CI.index("\n  changes:\n"):CI.index("\n  distribution:\n")]
    depth, = re.findall(r"^ +fetch-depth: (.+)$", job, re.MULTILINE)
    (base, head), = re.findall(r'ci-scope\.py --event "\$\{\{ github\.event_name \}\}" --base "(.+?)" --head "(.+?)"', job)
    origin = tmp_path / "origin"

    def git(*args):
        identity = ("-c", "user.name=ci", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false")
        subprocess.run(["git", *identity, *args], cwd=origin, check=True, capture_output=True, timeout=60)

    def commit(name):
        path = origin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        git("add", "-A")
        git("commit", "-m", name)

    def scope(name, *options):
        git("clone", *options, origin.as_uri(), str(tmp_path / name))
        done = subprocess.run([sys.executable, ".github/ci-scope.py", "--event", "pull_request", "--base", base, "--head", head],
                              cwd=tmp_path / name, capture_output=True, timeout=60, check=True)
        *notes, flags = done.stdout.decode("utf-8").splitlines()
        return notes, {flag for flag, value in json.loads(flags).items() if value}

    (origin / ".github").mkdir(parents=True)
    shutil.copy(ROOT / ".github/ci-scope.py", origin / ".github")
    git("init", "-b", "main")
    commit("README.md")
    git("switch", "-c", "topic")
    commit("docs/手引き.md")
    commit("tools/aether/README.md")
    git("switch", "main")
    commit("src/mv_pipeline/other.py")  # ほかの PR が先に main へ入った
    git("merge", "--no-ff", "topic")
    assert scope("pull", "--depth", depth) == ([], {"python_aether"})
    notes, flags = scope("shallow", "--depth", "1")
    assert flags == set(FLAGS) and len(notes) == 1 and notes[0].startswith("::warning ")


def test_ci_scope_writes_github_output(tmp_path):
    out = tmp_path / "github_output.txt"
    done = helper("ci-scope.py", "--event", "pull_request", "--paths", "tools/daedalus/uv.lock", "--github-output", out)
    assert done.returncode == 0
    lines = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    assert lines["python_daedalus"] == "true" and lines["dependency_audit"] == "true"
    assert lines["node"] == "false" and lines["python_desktop"] == "false"


def test_ci_workflow_wires_every_scope_flag_and_pins_every_action():
    assert "\t" not in CI
    for flag in FLAGS:
        assert f"      {flag}: ${{{{ steps.scope.outputs.{flag} }}}}" in CI, flag
        assert f"needs.changes.outputs.{flag}" in CI, flag
    uses = [line.strip() for line in CI.splitlines() if re.match(r"^\s*uses:\s+", line)]
    assert uses
    for line in uses:
        assert re.match(r"^uses:\s+[\w.-]+/[\w.-]+@[0-9a-f]{40}\s+#\s+v\d+", line), line
    # 式の「条件 && 0 || 1」は、0 が偽なので必ず 1 になる。
    assert not re.search(r"&&\s*(?:0|false|null|'')\s*\|\|", CI)
