"""Smoke-test an sdist-built wheel without a development install, Node, or private assets."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def check_wheel(path):
    with zipfile.ZipFile(path) as wheel:
        for entry in wheel.namelist():
            package, _, rest = entry.partition("/")
            if package.endswith(".dist-info"):
                continue
            if entry in {"mv_pipeline/song_review.html", "mv_pipeline/song_review.mjs"}:
                assert wheel.read(entry) == (ROOT / "src" / entry).read_bytes()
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
    assert run("orpheus", "docs", "workflow.lyric_mv_fx")["ok"]
    assert run("orpheus", "doctor", "workflow.lyric_mv_fx", "--timeout", "25")["result"]["availability"]["runnable"]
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
    demo = run("mv", "--response-json", "song", "新しい MV", "--demo", "--size", "320x180", "--fps", "12", "--quiet")["result"]
    assert demo["workflow"] == "complete" and demo["technical_pass"] and not demo["accepted"]
    assert demo["frames"] == 144 and Path(demo["sheet"]).is_file()
    assert Path(demo["review_page"]).is_file()
    revision = run("mv", "--response-json", "song", "再試写", "--from", "新しい MV", "--quiet")["result"]
    assert revision["review"] == "unreviewed" and revision["workflow"] == "incomplete"
    assert revision["reuse"] == {"background": True, "lyric_frames": 144}
    assert run("orpheus", "docs", "mv.song")["ok"]
    print("Installed wheel smoke passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="orpheus-") as folder:
        check(Path(folder))
