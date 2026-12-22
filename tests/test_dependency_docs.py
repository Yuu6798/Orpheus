"""docs/dependencies.md の固定版の表が lock とずれないようにする（版を上げた PR で表も直す）。"""
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_version_table_matches_the_locks():
    text = (ROOT / "docs/dependencies.md").read_text(encoding="utf-8")
    table = text.split("| --- | --- |\n", 1)[1].split("\n\n", 1)[0]
    rows = dict(line.strip("| ").split(" | ", 1) for line in table.splitlines())
    locked = {p["name"]: p.get("version") for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]}
    node = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    packages = {**node["dependencies"], **node["devDependencies"], "pnpm": node["packageManager"].partition("@")[2]}
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["required-version"]
    wanted = {
        "uv": [uv.lstrip(">=")], "pnpm": [packages["pnpm"]], "Remotion関連": [packages["remotion"]],
        "React / React DOM": [packages["react"]], "TypeScript": [packages["typescript"]], "librosa": [locked["librosa"]],
        "numba / llvmlite": [locked["numba"], locked["llvmlite"]], "imageio-ffmpeg": [locked["imageio-ffmpeg"]], "Pillow": [locked["pillow"]],
        "opencv-python-headless（fx extra）": [locked["opencv-python-headless"]], "pytest（dev）": [locked["pytest"]],
        "Ruff / ty（dev）": [locked["ruff"], locked["ty"]], "pip-audit（audit group）": [locked["pip-audit"]],
        "JSON Schema": [locked["jsonschema"]],
    }
    assert set(rows) == {*wanted, "Python", "Node.js"}
    for name, versions in wanted.items():
        assert re.findall(r"\d+(?:\.\d+)+", rows[name])[:len(versions)] == versions, name
    assert len({packages[name] for name in packages if name == "remotion" or name.startswith("@remotion/")}) == 1
