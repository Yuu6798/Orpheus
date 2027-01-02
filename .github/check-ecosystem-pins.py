"""エコシステム全体の依存バージョン固定（exact pin）の一致と、配布 allowlist（only-include）の同期を検査する。"""
from __future__ import annotations

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBPROJECTS = (
    "tools/model3d",
    "tools/terpsichore",
    "tools/daedalus",
    "tools/aether",
    "tools/athena",
)
SHARED_PACKAGES = frozenset({
    "hatchling",
    "numpy",
    "scipy",
    "pillow",
    "jsonschema",
    "numba",
    "llvmlite",
    "opencv-python-headless",
    "imageio-ffmpeg",
    "pytest",
    "ruff",
})
ALLOWLIST_TARGETS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("tools/aether", "aether", frozenset({"viewer/splat.html"})),
    ("tools/athena", "athena", frozenset({"viewer.html"})),
    (
        "tools/daedalus",
        "daedalus",
        frozenset({
            "viewer/viewer.html",
            "viewer/swing.js",
            "viewer/sway.js",
            "viewer/faces.js",
            "viewer/comparison.js",
            "viewer/finish.js",
        }),
    ),
)
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;]+)(?:\s*;\s*(.+))?$")


def _iter_requirement_strings(config: dict) -> list[str]:
    found: list[str] = []
    found.extend(config.get("build-system", {}).get("requires", ()))
    project = config.get("project", {})
    found.extend(project.get("dependencies", ()))
    for items in project.get("optional-dependencies", {}).values():
        found.extend(items)
    for items in config.get("dependency-groups", {}).values():
        for entry in items:
            if isinstance(entry, str):
                found.append(entry)
    return found


def _extract_pins(config: dict) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw in _iter_requirement_strings(config):
        match = _REQ_RE.match(raw)
        if not match:
            continue
        name, version, marker = match.group(1).lower().replace("_", "-"), match.group(2), match.group(3)
        if name not in SHARED_PACKAGES:
            continue
        if marker and "< '3.12'" in marker:
            continue
        pins[name] = version
    return pins


def _lock_versions(lock_path: Path) -> dict[str, str]:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for pkg in data.get("package", ()):
        name = str(pkg.get("name", "")).lower().replace("_", "-")
        version = pkg.get("version")
        if name in SHARED_PACKAGES and isinstance(version, str):
            # 環境マーカーで複数版がある場合は新しい版（Python 3.12+ 基準）を代表値とする
            if name not in out or tuple(map(int, re.findall(r"\d+", version))) > tuple(map(int, re.findall(r"\d+", out[name]))):
                out[name] = version
    return out


def check_pins(root: Path = ROOT) -> list[str]:
    """ルート pyproject.toml を基準に、全サブパッケージの pyproject.toml と uv.lock の版分裂を検出する。"""
    errors: list[str] = []
    root_cfg = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    canonical = _extract_pins(root_cfg)
    root_license = root_cfg["project"]["license"]
    root_uv = root_cfg.get("tool", {}).get("uv", {}).get("required-version")

    if (root / "uv.lock").is_file():
        root_locked = _lock_versions(root / "uv.lock")
        for pkg, expected in sorted(canonical.items()):
            actual = root_locked.get(pkg)
            if actual is not None and actual != expected:
                errors.append(f"uv.lock: {pkg} is {actual}, expected {expected}")

    for rel in SUBPROJECTS:
        pyproject = root / rel / "pyproject.toml"
        if not pyproject.is_file():
            continue
        cfg = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        lic = cfg.get("project", {}).get("license")
        if lic != root_license:
            errors.append(f"{rel}/pyproject.toml: license is {lic!r}, expected {root_license!r}")
        uv_req = cfg.get("tool", {}).get("uv", {}).get("required-version")
        if uv_req is not None and uv_req != root_uv:
            errors.append(f"{rel}/pyproject.toml: tool.uv.required-version is {uv_req!r}, expected {root_uv!r}")
        pins = _extract_pins(cfg)
        for pkg, actual in sorted(pins.items()):
            expected = canonical.get(pkg)
            if expected is not None and actual != expected:
                errors.append(f"{rel}/pyproject.toml: {pkg}=={actual} differs from root {pkg}=={expected}")
        lock = root / rel / "uv.lock"
        if lock.is_file():
            locked = _lock_versions(lock)
            for pkg, expected in sorted(pins.items()):
                actual = locked.get(pkg)
                if actual is not None and actual != expected:
                    errors.append(f"{rel}/uv.lock: {pkg} is {actual}, expected {expected}")
    return errors


def _runtime_files(root: Path, rel: str, package: str, assets: frozenset[str]) -> list[str]:
    tool_dir = root / rel
    pkg_dir = tool_dir / "src" / package
    candidates: set[Path] | None = None
    if (root / ".git").exists():
        done = subprocess.run(
            ["git", "ls-files", "-z", "--", f"{rel}/src/{package}"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if done.returncode == 0:
            names = [n for n in done.stdout.decode("utf-8").split("\0") if n]
            if names:
                candidates = {root / n for n in names if (root / n).is_file()}
    if candidates is None:
        candidates = {p for p in pkg_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    entries: list[str] = []
    for path in candidates:
        in_pkg = path.relative_to(pkg_dir).as_posix()
        if path.suffix == ".py" or in_pkg in assets:
            entries.append(f"src/{package}/{in_pkg}")
    return sorted(set(entries))


def check_allowlists(root: Path = ROOT) -> list[str]:
    """明示 allowlist（only-include）を使うパッケージで、ランタイムソースとの過不足を検出する。"""
    errors: list[str] = []
    for rel, package, assets in ALLOWLIST_TARGETS:
        pyproject = root / rel / "pyproject.toml"
        if not pyproject.is_file():
            continue
        cfg = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        included = cfg.get("tool", {}).get("hatch", {}).get("build", {}).get("only-include", [])
        expected = _runtime_files(root, rel, package, assets)
        if sorted(included) != expected:
            missing = sorted(set(expected) - set(included))
            extra = sorted(set(included) - set(expected))
            errors.append(f"{rel}/pyproject.toml only-include mismatch (missing={missing}, extra={extra})")
    return errors


def sync_allowlists(root: Path = ROOT) -> list[str]:
    """追跡中のランタイムファイルから pyproject.toml の only-include 配列を自動同期する。"""
    updated: list[str] = []
    pattern = re.compile(r"(only-include\s*=\s*\[)(.*?)(\n\])", re.DOTALL)
    for rel, package, assets in ALLOWLIST_TARGETS:
        pyproject = root / rel / "pyproject.toml"
        if not pyproject.is_file():
            continue
        expected = _runtime_files(root, rel, package, assets)
        body = "\n" + "\n".join(f'    "{item}",' for item in expected)
        text = pyproject.read_text(encoding="utf-8")
        new_text, count = pattern.subn(rf"\1{body}\3", text, count=1)
        if count == 1 and new_text != text:
            pyproject.write_text(new_text, encoding="utf-8", newline="\n")
            updated.append(f"{rel}/pyproject.toml")
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-allowlists", action="store_true", help="only-include を追跡ファイルから自動更新する")
    args = parser.parse_args(argv)
    if args.sync_allowlists:
        for path in sync_allowlists(ROOT):
            print(f"synced: {path}")
    errors = [*check_pins(ROOT), *check_allowlists(ROOT)]
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1
    print("Ecosystem pins and package allowlists are consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
