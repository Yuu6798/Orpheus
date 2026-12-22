"""いまの入れ方で使えるもの・使えないものの一覧。Python の配布物（wheel）に入らない道具の、場所と足し方も示す。"""

import importlib.util
from pathlib import Path

from . import __version__, i18n
from .io import REPO

# (id, 名前, wheel に入るか, 調べ方, 使えないときの足し方)
_TABLE = (
    ("song", "歌詞付き動画・時刻と発音の編集・ワークベンチ", True, ("module", "cv2"),
     "fx の部品が要ります。ソース版は uv sync --locked --extra fx、配布版は orpheus-mv-pipeline[fx] を入れます。"),
    ("audio", "拍・打点・構成などの音の解析", True, ("module", "librosa"),
     "analysis の部品が要ります。ソース版は uv sync --locked --extra analysis、配布版は orpheus-mv-pipeline[analysis] を入れます。"),
    ("kanji", "歌詞の日本語表記の候補", True, ("module", "janome"),
     "japanese の部品が要ります。ソース版は uv sync --locked --extra japanese を実行します。"),
    ("remotion", "Remotion の描画（render・preview・layer render）", False, ("file", "node_modules/remotion/package.json"),
     "ソース一式と Node.js が要ります。リポジトリを取り、pnpm install --frozen-lockfile を実行します。"),
    ("model3d", "自作 3D ツール（コマンド名 model3d）", False, ("module", "model3d"),
     "別の配布物 orpheus-model3d です。リポジトリで uv sync --locked --extra model3d を実行します。"),
    ("terpsichore", "振付と動きの比較（コマンド名 terpsichore）", False, ("module", "terpsichore"),
     "別の道具です。リポジトリの tools/terpsichore で uv sync --locked を実行し、そこから使います。"),
    ("gpu-job", "GPU の計算機へ渡す仕事の一式", False, ("file", "tools/gpu_job/run.py"), "リポジトリの tools/gpu_job にあります。"),
    ("scripts", "外部の道具や API への橋渡し（scripts/）", False, ("file", "scripts/external_api.py"), "リポジトリの scripts にあります。"),
    ("examples", "見本の入力（examples/）", False, ("file", "examples/fx_mv/run.py"), "リポジトリの examples にあります。"),
    ("preview-kit", "Windows 用の持ち運べる一式を作る道具", False, ("file", "tools/preview/windows.py"), "リポジトリの tools/preview にあります。"),
)


def _present(how, name):
    if how == "module":
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False
    return (REPO / name).is_file()


def report():
    source = (REPO / "pyproject.toml").is_file()
    rows = []
    for identifier, title, packaged, check, missing in _TABLE:
        ready = _present(*check)
        rows.append({"id": identifier, "title": i18n.t(title), "in_wheel": packaged, "available": ready,
                     "needs": None if ready else i18n.t(missing)})
    return {"version": __version__, "installed_from": "repository" if source else "package",
            "package_folder": str(Path(__file__).resolve().parent), "features": rows}


def table(data):
    origin = i18n.t("ソース一式から" if data["installed_from"] == "repository" else "Python の配布物から")
    lines = [i18n.t("Orpheus {version}（{origin}使っています）", version=data["version"], origin=origin), ""]
    for row in data["features"]:
        lines.append(f"{i18n.t('使える') if row['available'] else i18n.t('まだ使えない')}  {row['id']:<12} {row['title']}"
                     + ("" if row["in_wheel"] else i18n.t("　※Python の配布物には入りません")))
        if row["needs"]:
            lines.append(f"            {row['needs']}")
    return "\n".join(lines)
