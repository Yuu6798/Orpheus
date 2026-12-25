"""Check both archives and run the sdist-built wheel outside the checkout."""

import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tools/daedalus"
PACKAGE = ROOT / "src/daedalus"
META = ("LICENSE", "README.md", "pyproject.toml", "uv.lock")


def check_distribution(directory):
    (wheel,) = directory.glob("orpheus_daedalus-*.whl")
    (sdist,) = directory.glob("orpheus_daedalus-*.tar.gz")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    included = config["tool"]["hatch"]["build"]["only-include"]
    files = {
        p.relative_to(ROOT / "src").as_posix(): p
        for p in PACKAGE.rglob("*")
        if p.suffix == ".py" or p.relative_to(PACKAGE).as_posix() in {
            "viewer/viewer.html", "viewer/swing.js", "viewer/sway.js", "viewer/faces.js", "viewer/comparison.js",
            "viewer/finish.js",
        }
    }
    if sorted(included) != sorted(f"src/{n}" for n in files):
        raise RuntimeError("Unexpected source or stale package allowlist")
    with tarfile.open(sdist, "r:gz") as archive:
        source = {"src/" + n: p for n, p in files.items()} | {n: ROOT / n for n in META}
        names = set()
        for member in archive.getmembers():
            name = member.name.removeprefix(sdist.name.removesuffix(".tar.gz") + "/")
            if not member.isfile() or name in names or name not in {*source, ".gitignore", "PKG-INFO"}:
                raise RuntimeError(f"unexpected sdist member {name}")
            names.add(name)
            stream = archive.extractfile(member)
            if name in source and (stream is None or stream.read() != source[name].read_bytes()):
                raise RuntimeError(f"sdist content mismatch: {name}")
        if set(source) - names:
            raise RuntimeError(f"sdist missing {sorted(set(source) - names)}")
    with zipfile.ZipFile(wheel) as archive:
        expected = files | {"daedalus/distribution/" + n: ROOT / n for n in META}
        prefix = f"orpheus_daedalus-{config['project']['version']}.dist-info/"
        expected[prefix + "licenses/LICENSE"] = ROOT / "LICENSE"
        allowed = set(expected) | {prefix + n for n in ("METADATA", "WHEEL", "entry_points.txt", "RECORD")}
        if sorted(archive.namelist()) != sorted(allowed):
            raise RuntimeError(f"wheel missing or extra contents: {set(archive.namelist()) ^ allowed}")
        for name, path in expected.items():
            if archive.read(name) != path.read_bytes():
                raise RuntimeError(f"wheel content mismatch: {name}")
    return wheel


def check_isolation(tmp, run):
    """A direct wheel and an sdist must ignore stray projects, even under src."""
    src, out = tmp / "fixture", tmp / "direct"
    config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    for name in (*META, ".gitignore", *config["tool"]["hatch"]["build"]["only-include"]):
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for name in (
        "projects/sample/spec.json", "src/daedalus/texture.png", "src/daedalus/viewer/private.js",
        "src/daedalus/viewer/private.html", "src/daedalus/secret.py", "src/daedalus/parts/script.py",
        "src/daedalus/geometry/coords.csv", "drawing.jpg", "maps/mask.png", "model.glb", "model.vrm",
        "avatar.blend", "examples/spec.json", "examples/build.py", "tests/custom.py", "src/daedalus/projects/part.npz",
    ):
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic private fixture")
    for flag in ("--wheel", "--sdist"):
        run("uv", "build", flag, src, "--out-dir", out)
    check_distribution(out)
    for path in out.glob("orpheus_daedalus-*"):
        if path.read_bytes() != (tmp / path.name).read_bytes():
            raise RuntimeError(f"Direct build differs with extra project files: {path.name}")


def check(tmp):
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    env.update(PYTHONUTF8="1", UV_PROJECT_ENVIRONMENT=str(tmp / "env"))

    def run(*argv):
        return subprocess.run(argv, cwd=tmp, env=env, check=True, timeout=240)

    run("uv", "build", ROOT, "--out-dir", tmp)
    wheel = check_distribution(tmp)
    check_isolation(tmp, run)
    run("uv", "sync", "--locked", "--no-dev", "--no-install-project", "--project", ROOT)
    binary = tmp / "env" / ("Scripts" if os.name == "nt" else "bin")
    exe = ".exe" if os.name == "nt" else ""
    python = binary / f"python{exe}"
    run("uv", "pip", "install", "--no-deps", "--python", python, wheel)
    run("uv", "pip", "check", "--python", python)
    run(
        python,
        "-I",
        "-c",
        "import daedalus,sys,pathlib; assert pathlib.Path(daedalus.__file__).resolve().is_relative_to(sys.prefix)",
    )
    tool = binary / f"daedalus{exe}"
    d = tmp / "合成 demo"
    run(tool, "demo", d, "--detailed")
    run(tool, "verify", d / "take")
    run(tool, "replay", d / "spec.json", d / "take", tmp / "again")
    run(tool, "freeze", d / "spec.json", d / "take", tmp / "frozen")
    # Move the frozen sources and use a different environment, without the wheel.
    moved = (tmp / "frozen").rename(tmp / "移動した設計")
    restored = tmp / "restored"
    env["UV_PROJECT_ENVIRONMENT"] = str(restored)
    run("uv", "sync", "--project", moved, "--locked", "--no-dev")
    rebuilt = restored / binary.name / tool.name
    run(rebuilt, "verify", moved)
    run(rebuilt, "replay", moved / "take/source/spec.json", moved / "take", tmp / "rebuilt")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="daedalus-") as scratch:
        check(Path(scratch))
