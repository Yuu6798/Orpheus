"""Check both archives and run the sdist-built wheel outside the checkout."""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tools/athena"
PACKAGE = ROOT / "src/athena"
META = ("LICENSE", "README.md", "pyproject.toml", "uv.lock")
SCORE = '''
from athena import ActionScore, WeaponSpec


def build_score():
    score = ActionScore(duration_s=2.6, title="wheel")
    hero = score.add_actor("hero", origin_xy=(0.0, 1.6))
    hero.add_weapon(WeaponSpec.spear("spear"))
    hero.polearm_sweep(impact_s=1.0, duration_s=0.6, spin_yaw_deg=200.0, step_m=0.0)
    score.add_actor("dummy", origin_xy=(0.0, -0.4), yaw_deg=180.0)
    score.add_causal_hit("hero", "dummy", impact_s=1.0)
    return score
'''


def check_distribution(directory):
    (wheel,) = directory.glob("orpheus_athena-*.whl")
    (sdist,) = directory.glob("orpheus_athena-*.tar.gz")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    included = config["tool"]["hatch"]["build"]["only-include"]
    files = {
        p.relative_to(ROOT / "src").as_posix(): p
        for p in PACKAGE.rglob("*")
        if p.suffix == ".py" or p.relative_to(PACKAGE).as_posix() == "viewer.html"
    }
    if sorted(included) != sorted(f"src/{n}" for n in files):
        raise RuntimeError("Unexpected source or stale package allowlist")
    with tarfile.open(sdist, "r:gz") as archive:
        source = {"src/" + n: p for n, p in files.items()} | {n: ROOT / n for n in META}
        names = set()
        for member in archive.getmembers():
            name = member.name.removeprefix(sdist.name.removesuffix(".tar.gz") + "/")
            if (
                name == member.name
                or not member.isfile()
                or name in names
                or name not in {*source, ".gitignore", "PKG-INFO"}
            ):
                raise RuntimeError(f"unexpected sdist member {name}")
            names.add(name)
            stream = archive.extractfile(member)
            if name in source and (stream is None or stream.read() != source[name].read_bytes()):
                raise RuntimeError(f"sdist content mismatch: {name}")
        if set(source) - names:
            raise RuntimeError(f"sdist missing {sorted(set(source) - names)}")
    with zipfile.ZipFile(wheel) as archive:
        expected = files | {"athena/distribution/" + n: ROOT / n for n in META}
        prefix = f"orpheus_athena-{config['project']['version']}.dist-info/"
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
        "projects/sample/spec.frozen.json",
        "src/athena/secret.py",
        "src/athena/private/score.py",
        "src/athena/moves/unpublished.py",
        "src/athena/action_viewer.html",
        "src/athena/motion.npz",
        "take/actors/hero/motion.npz",
        "take/actors/hero/motion.bvh",
        "character.vrm",
        "recipe.py",
        "preview.png",
        "tests/private.py",
        ".env",
    ):
        target = src / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic private fixture")
    for flag in ("--wheel", "--sdist"):
        run("uv", "build", flag, src, "--out-dir", out)
    check_distribution(out)
    for path in out.glob("orpheus_athena-*"):
        if path.read_bytes() != (tmp / path.name).read_bytes():
            raise RuntimeError(f"Direct build differs with extra project files: {path.name}")


def check(tmp):
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    env.update(PYTHONUTF8="1", UV_PROJECT_ENVIRONMENT=str(tmp / "env"))

    def run(*argv):
        return subprocess.run(argv, cwd=tmp, env=env, check=True, timeout=600)

    def report(*argv):
        done = subprocess.run(argv, cwd=tmp, env=env, timeout=600, capture_output=True, text=True, encoding="utf-8")
        found = json.loads(done.stdout or done.stderr)
        if done.returncode or found["ok"] is not True or found["accepted"] is not False:
            raise RuntimeError(f"unexpected result of {argv[1]}: {found}")
        return found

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
        "import athena,sys,pathlib; assert pathlib.Path(athena.__file__).resolve().is_relative_to(sys.prefix)",
    )
    tool = binary / f"athena{exe}"
    run(tool, "--version")
    take = tmp / "合成 demo"
    if report(tool, "demo", take)["failed"]:
        raise RuntimeError("the demo fails a gate")
    report(tool, "verify", take, "--strict")
    recipe = tmp / "譜面.py"
    recipe.write_text(SCORE, encoding="utf-8")
    fight = tmp / "fight"
    report(tool, "build", recipe, fight)
    again = report(tool, "replay", fight, tmp / "again")
    if again["identical"] is not True:
        raise RuntimeError(f"replay differs: {again['changed']}")
    report(tool, "preview", fight, tmp / "sheet.png", "--frames", "0", "60", "90", "--view", "side")
    # The frozen folder is a project of its own. It has to run without the wheel and without the checkout.
    report(tool, "freeze", fight, tmp / "frozen")
    report(tool, "verify", tmp / "frozen")
    frozen = subprocess.run(
        [python, "-P", "-c", "from athena.cli import main; raise SystemExit(main())", "verify", tmp / "frozen/take", "--strict"],
        cwd=tmp,
        env=env | {"PYTHONPATH": str(tmp / "frozen/src")},
        check=True,
        timeout=600,
        capture_output=True,
    )  # fmt: skip
    found = json.loads(frozen.stdout)
    if found["ok"] is not True or found["engine_changed"]:
        raise RuntimeError(f"the frozen engine disagrees with its take: {found}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        check(Path(folder).resolve())
