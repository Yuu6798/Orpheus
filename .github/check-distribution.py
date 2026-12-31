"""Smoke-test an sdist-built wheel without a development install, Node, or private assets."""
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_source_archive(tmp):
    if not (ROOT / ".git").exists():
        return
    path = tmp / "source.zip"
    subprocess.run(["git", "archive", "--worktree-attributes", "--format=zip", "-o", str(path), "HEAD"],
                   cwd=ROOT, check=True)
    with zipfile.ZipFile(path) as archive:
        assert "LICENSE" in archive.namelist() and "src/mv_pipeline/start.py" in archive.namelist()
        if any(name.startswith(".claude/") for name in archive.namelist()):
            raise RuntimeError("Development notes found in source archive")


def check_license(wheel):
    license_file, = (name for name in wheel.namelist() if name.endswith(".dist-info/licenses/LICENSE"))
    if wheel.read(license_file).rstrip(b"\r\n") != (ROOT / "LICENSE").read_bytes().rstrip(b"\r\n"):
        raise RuntimeError(f"License mismatch: {license_file}")


def check_model_wheel(path):
    model = ROOT / "tools/model3d"
    with zipfile.ZipFile(path) as wheel:
        check_license(wheel)
        script = "backends/standin_initial_model.py"
        assert wheel.read(f"model3d/{script}") == (model / script).read_bytes()
        for entry in wheel.namelist():
            package, _, rest = entry.partition("/")
            if package.endswith(".dist-info") or entry == f"model3d/{script}":
                continue
            if package != "model3d" or not (rest.endswith(".py") or
                                             (rest.startswith("schemas/") and rest.endswith(".schema.json"))):
                raise RuntimeError(f"Unexpected model3d wheel content: {entry}")
            if wheel.read(entry) != (model / "src" / entry).read_bytes():
                raise RuntimeError(f"Model3d resource mismatch: {entry}")


def check_motion_wheel(path):
    """The motion tool carries its own pages. They must be in its wheel, and nothing else may be."""
    source = ROOT / "tools/terpsichore/src"
    with zipfile.ZipFile(path) as wheel:
        check_license(wheel)
        entries = {name for name in wheel.namelist() if ".dist-info/" not in name}
        expected = {file.relative_to(source).as_posix() for kind in ("*.py", "*.html") for file in (source / "terpsichore").rglob(kind)}
        if entries != expected:
            raise RuntimeError(f"Unexpected terpsichore wheel content: {sorted(entries ^ expected)}")
        for entry in entries:
            if wheel.read(entry) != (source / entry).read_bytes():
                raise RuntimeError(f"Terpsichore resource mismatch: {entry}")


def check_wheel(path):
    with zipfile.ZipFile(path) as wheel:
        check_license(wheel)
        pages = {
            "mv_pipeline/ui/song_review.html", "mv_pipeline/ui/song_review.mjs",
            "mv_pipeline/ui/cue_editor.html", "mv_pipeline/ui/cue_editor.mjs",
            "mv_pipeline/ui/page_keep.mjs", "mv_pipeline/ui/page_timeline.mjs",
            "mv_pipeline/ui/workbench.html", "mv_pipeline/ui/workbench.mjs",
            "mv_pipeline/story/review.html", "mv_pipeline/story/kanji.html", "mv_pipeline/story/page.mjs",
        }
        # Check every record file, including shards that could disappear without a schema error.
        records = {path.relative_to(ROOT / "src").as_posix()
                   for path in (ROOT / "src/orpheus_catalog").rglob("*.json")}
        for entry in sorted(pages | records):
            if wheel.read(entry) != (ROOT / "src" / entry).read_bytes():
                raise RuntimeError(f"Resource mismatch: {entry}")
        for entry in wheel.namelist():
            package, _, rest = entry.partition("/")
            if package.endswith(".dist-info") or entry in pages:
                continue
            if package not in {"mv_pipeline", "orpheus_catalog"} or Path(rest).suffix not in {".json", ".md", ".py"}:
                raise RuntimeError(f"Unexpected wheel content: {entry}")
        for pattern in ("contracts/*.schema.json", "docs/**/*.md", "prompts/*.md"):
            for source in ROOT.glob(pattern):
                name = source.relative_to(ROOT).as_posix()
                if wheel.read(f"orpheus_catalog/_resources/{name}") != source.read_bytes():
                    raise RuntimeError(f"Resource mismatch: {name}")


def check(tmp):
    venv = tmp / "project env"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORPHEUS_", "PYTHONPATH", "VIRTUAL_ENV"))}
    env.update(UV_PROJECT_ENVIRONMENT=str(venv), PYTHONUTF8="1")
    subprocess.run(["uv", "build", "--out-dir", str(tmp)], env=env, cwd=ROOT, check=True)
    wheel, = tmp.glob("*.whl")
    check_wheel(wheel)
    subprocess.run(["uv", "sync", "--locked", "--no-dev", "--no-install-project", "--extra", "fx"],
                   env=env, cwd=ROOT, check=True)
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")

    def exe(name):
        return str(bin_dir / (name + ".exe" if os.name == "nt" else name))

    subprocess.run(["uv", "pip", "install", "--python", exe("python"), "--no-deps", str(wheel)],
                   cwd=tmp, env=env, check=True)

    def run(*args, code=0):
        print(">", *args, flush=True)
        result = subprocess.run([exe(args[0]), *args[1:]], env=env, cwd=tmp,
                                stdout=subprocess.PIPE, timeout=180)
        if result.returncode != code:
            raise RuntimeError(f"Exit code {result.returncode}: {result.stdout[-2000:].decode('utf-8', 'replace')}")
        return json.loads(result.stdout)

    assert run("orpheus", "validate")["result"]["valid"]
    brief = run("orpheus", "evaluations", "--brief", "--kind", "paired_agent_run", "--per-kind", "1")["result"]
    assert brief["count"] == 1 and brief["total"] == brief["by_kind"]["paired_agent_run"]
    identifier = brief["evaluations"][0]["id"]
    record, = run("orpheus", "evaluations", "--id", identifier)["result"]["evaluations"]
    assert record["id"] == identifier and record["headline"] == brief["evaluations"][0]["headline"]
    assert run("orpheus", "docs", "workflow.lyric_mv_fx")["ok"]
    assert run("orpheus", "doctor", "workflow.lyric_mv_fx", "--timeout", "25")["result"]["availability"]["runnable"]
    assert run("orpheus", "doctor", "mv.song", "--timeout", "25")["result"]["availability"]["runnable"]
    cues = run("orpheus-mv", "--response-json", "cue-editor", str(ROOT / "examples/lyric-motion/timing.json"),
               "--out", "発音と文字")["result"]
    assert (cues["mora"], cues["glyphs"]) == (6, 5)
    assert "function mount(" in (tmp / cues["editor"]).read_text(encoding="utf-8")
    lyrics = ROOT / "examples/story/spelling.txt"
    words = run("mv", "--response-json", "story", "kanji", str(lyrics), "表記確認")["result"]
    report = json.loads((tmp / words["report"]).read_text(encoding="utf-8"))
    assert [r["options"][0] for r in report["candidates"][:3]] == ["橋", "端", "箸"]
    assert "歌詞の表記を確認" in (tmp / words["review"]).read_text(encoding="utf-8")
    choices = {"report": report["digest"], "selected": [{"id": report["candidates"][0]["id"], "text": "橋"}]}
    (tmp / "choices.json").write_text(json.dumps(choices), encoding="utf-8")
    edited = run("mv", "--response-json", "story", "apply-kanji", str(lyrics), words["report"],
                 "choices.json", "selected.txt")["result"]
    assert edited["applied"] == 1
    assert (tmp / "selected.txt").read_text(encoding="utf-8") == lyrics.read_text(encoding="utf-8").replace("はし", "橋", 1)
    project = "合成 Demo"
    assert run("mv", "--response-json", "demo", project, "--width", "640", "--height", "360")["ok"]
    assert run("mv", "--response-json", "validate", project)["result"]["valid"]
    assert run("mv", "--response-json", "export-brief", project)["ok"]
    assert (tmp / project / "work/brief/instructions.md").read_bytes() == (ROOT / "prompts/storyboard.md").read_bytes()
    failure = run("mv", "--response-json", "render", project, code=1)["error"]
    assert failure["code"] == "DEPENDENCY_ERROR" and "Remotion" in failure["message"]
    result = run("python", "-I", "-X", "utf8", str(ROOT / "examples/fx_mv/run.py"), "音付き Example")
    assert result["workflow"] == "complete" and result["technical_pass"] and not result["accepted"]
    assert Path(result["video"]).is_file()
    parts = {row["id"]: row for row in run("orpheus-mv", "features", "--json")["features"]}
    assert parts["song"]["available"] and not parts["remotion"]["available"] and parts["remotion"]["needs"]
    version = run("orpheus-mv", "--response-json", "--version")["result"]["version"]
    assert version == wheel.name.split("-")[1]
    if os.name == "nt":
        subprocess.run([exe("orpheus-start"), "--check"], cwd=tmp, env=env, check=True, timeout=60)
        subprocess.run([exe("python"), "-I", str(ROOT / ".github/check-start-window.py")],
                       cwd=tmp, env=env, check=True, timeout=60)
    route = run("orpheus", "search", "カット表から歌詞付きMVの下書き", "--limit", "1", "--brief")["result"]["results"][0]
    assert route["id"] == "workflow.lyric_mv_draft"
    (draft,), = route["starters"]
    assert draft == ["orpheus-mv", "fx", "draft", "MATERIAL", "OUT", "--font", "FONT"]
    assert run("orpheus", "docs", route["id"])["result"]["file"] == "docs/recipes/lyric-mv-draft.md"
    assert run("orpheus", "doctor", route["id"], "--timeout", "25")["result"]["availability"]["runnable"]
    brief = run("orpheus", "search", "歌詞付きMV", "--limit", "1", "--brief")["result"]["results"][0]
    assert brief["id"] == "workflow.lyric_mv_fx"
    (starter,), = brief["starters"]
    assert starter == ["orpheus-mv", "song", "PROJECT_DIR", "--demo", "--size", "640x360"]
    demo = run(starter[0], "--response-json", *(s.replace("PROJECT_DIR", "新しい MV") for s in starter[1:]))["result"]
    assert demo["workflow"] == "complete" and demo["technical_pass"] and not demo["accepted"]
    assert demo["frames"] == 288 and Path(demo["sheet"]).is_file()
    assert Path(demo["review_page"]).is_file()
    revision = run("mv", "--response-json", "song", "再試写", "--from", "新しい MV", "--quiet")["result"]
    assert revision["review"] == "unreviewed" and revision["workflow"] == "incomplete"
    assert revision["reuse"] == {"background": True, "lyric_frames": 288}
    assert run("orpheus", "docs", "mv.song")["ok"]

    # Keep the base install check above independent of the optional, separately built wheel.
    subprocess.run(["uv", "build", "tools/model3d", "--out-dir", str(tmp)], env=env, cwd=ROOT, check=True)
    model_wheel, = tmp.glob("orpheus_model3d-*.whl")
    check_model_wheel(model_wheel)
    subprocess.run(["uv", "build", "tools/terpsichore", "--wheel", "--out-dir", str(tmp)], env=env, cwd=ROOT, check=True)
    motion_wheel, = tmp.glob("orpheus_terpsichore-*.whl")
    check_motion_wheel(motion_wheel)
    subprocess.run(["uv", "pip", "install", "--python", exe("python"), "--no-index", str(model_wheel)],
                   cwd=tmp, env=env, check=True)
    subprocess.run(["uv", "pip", "check", "--python", exe("python")], cwd=tmp, env=env, check=True)
    assert run("orpheus", "validate")["result"]["valid"]
    chapter = run("orpheus", "docs", "model3d.check.animation")["result"]
    assert chapter["file"].startswith("docs/model3d/") and chapter["matched_by"] == "heading"
    section = run("orpheus", "docs", "docs/model3d.md", "--section", chapter["sections"][0]["heading"])["result"]
    assert section["file"] == chapter["file"]
    operations = {op["operation"] for op in run("model3d", "ops")}
    assert {"mesh.weld", "check.penetration", "mesh.export_obj"} <= operations
    # Out-of-process consumers should not need a UTF-8 Python locale to receive UTF-8.
    legacy = {**env, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    for args in (("orpheus", "show", "mv.song"), ("model3d", "ops"), ("orpheus-mv", "--help")):
        data = subprocess.check_output([exe(args[0]), *args[1:]], env=legacy, cwd=tmp, timeout=60)
        text = data.decode("utf-8")
        if args[-1] != "--help":
            assert json.loads(text)
    sample = run("model3d", "demo", "立体 Demo")
    for key, external in (("recipe", []), ("recipe_generate", ["generate"])):
        plan = run("model3d", "plan", sample[key])
        assert plan["executed"] is False and not plan["parameter_issues"] and not plan["parameters_unchecked"]
        assert plan["network_review"] == plan["external_process_review"] == external
    assert not (tmp / "立体 Demo/model3d_runs").exists()
    processed = run("model3d", "run", sample["recipe"], "--quiet")
    assert processed["status"] == "succeeded" and not processed["candidates"]
    assert processed["steps"]["after"]["observations"][0]["inside"] == 0
    generated = run("model3d", "run", sample["recipe_generate"], "--quiet")
    assert generated["status"] == "needs_review" and generated["candidates"] == ["generate"]
    assert generated["steps"]["generate"]["observations"][0]["backend"]["kind"] == "stand_in"
    print("Installed wheel smoke passed including optional model3d.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="orpheus-") as folder:
        check_source_archive(Path(folder))
        check(Path(folder))
