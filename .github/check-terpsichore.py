"""Install the sdist-built Terpsichore wheel with its locked dependencies and run it outside the checkout."""
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tools/terpsichore"


def check_wheel(path):
    """配布物の中身が src と一致し、余分も不足も無いことを確かめる。"""
    with zipfile.ZipFile(path) as wheel:
        names = {name for name in wheel.namelist() if ".dist-info/" not in name}
        expected = {p.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src/terpsichore").rglob("*")
                    if p.suffix in {".py", ".html"}}
        if names != expected:
            raise RuntimeError(f"Unexpected or missing wheel content: {sorted(names ^ expected)}")
        for name in names:
            if wheel.read(name) != (ROOT / "src" / name).read_bytes():
                raise RuntimeError(f"Resource mismatch: {name}")
        license_file, = (name for name in wheel.namelist() if name.endswith(".dist-info/licenses/LICENSE"))
        if wheel.read(license_file).splitlines() != (ROOT / "LICENSE").read_bytes().splitlines():
            raise RuntimeError(f"License mismatch: {license_file}")


def check(tmp):
    venv = tmp / "project env"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORPHEUS_", "PYTHONPATH", "VIRTUAL_ENV"))}
    env.update(UV_PROJECT_ENVIRONMENT=str(venv), PYTHONUTF8="1")
    subprocess.run(["uv", "build", str(ROOT), "--out-dir", str(tmp)], env=env, cwd=tmp, check=True)
    wheel, = tmp.glob("orpheus_terpsichore-*.whl")
    check_wheel(wheel)
    subprocess.run(["uv", "sync", "--project", str(ROOT), "--locked", "--no-dev", "--no-install-project"],
                   env=env, cwd=tmp, check=True)
    bin_dir, suffix = venv / ("Scripts" if os.name == "nt" else "bin"), ".exe" if os.name == "nt" else ""
    python = str(bin_dir / f"python{suffix}")
    subprocess.run(["uv", "pip", "install", "--python", python, "--no-deps", str(wheel)], env=env, cwd=tmp, check=True)
    subprocess.run(["uv", "pip", "check", "--python", python], env=env, cwd=tmp, check=True)
    where = subprocess.check_output([python, "-I", "-c", "import terpsichore; print(terpsichore.__file__)"],
                                    env=env, cwd=tmp, text=True, encoding="utf-8").strip()
    if not Path(where).resolve().is_relative_to(venv.resolve()):
        raise RuntimeError(f"Terpsichore was not loaded from the wheel: {where}")
    demo = "合成 Demo"
    for args in (("demo", demo, "--beats", "2", "--fps", "60000/1001"), ("verify", f"{demo}/take"),
                 ("replay", f"{demo}/job.json", f"{demo}/take", "replayed"), ("verify", "replayed")):
        print("> terpsichore", *args, flush=True)
        subprocess.run([str(bin_dir / f"terpsichore{suffix}"), *args], env=env, cwd=tmp, check=True, timeout=180)
    for path in ("review.html", "motion.bvh", "motion.npz"):
        if not (tmp / "replayed" / path).stat().st_size:
            raise RuntimeError(f"Empty output: {path}")
    print("Installed Terpsichore wheel smoke passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="orpheus-") as folder:
        check(Path(folder))
