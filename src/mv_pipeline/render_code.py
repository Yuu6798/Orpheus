"""Remotion の描画（mv render）の結果を決めるコードの一覧。キャッシュの鍵に使う。

以前はリポジトリの src/mv_pipeline の全部と uv.lock から作っていたので、ダンスや検品のコードを直しても描き直しになった。ここでは入口の
ファイルから import を静的にたどり（関数の中の import も含む）、届いたものだけを数える。依存の版は、lock の全体ではなく、この経路の
Python が使うパッケージの、いま入っている版で見る（JavaScript 側は推移依存まで動画に関わるので pnpm-lock.yaml の全体のまま）。
"""
import ast
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .import_reach import PACKAGE, imports, module_file

PYTHON_ENTRY = "pipeline"
SCRIPT_ENTRIES = ("renderer/render.mjs", "renderer/src/index.tsx")
# 名前が import 名と違うもの。標準ライブラリはここに無く、版も調べない
DISTRIBUTIONS = {"PIL": "pillow", "jsonschema": "jsonschema", "imageio_ffmpeg": "imageio-ffmpeg", "numpy": "numpy"}


def python_files(package, entry=PYTHON_ENTRY):
    """(entry から届く .py, 使う外のパッケージ)。モジュールの名前のほか、途中のパッケージの __init__ も数える。"""
    seen, stack, found, outside = set(), [entry], {package / "__init__.py"}, set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        path = module_file(package, name)
        if path is None:
            continue                              # モジュールではなく、関数や定数の名前
        found.add(path)
        inside, other = imports(ast.parse(path.read_bytes()), name, path.name == "__init__.py")
        outside |= other
        stack += [*inside, *([name.rpartition(".")[0]] if "." in name else [])]
    return found, outside


def script_files(root, entries=SCRIPT_ENTRIES):
    """入口から相対パスの import をたどった .ts・.tsx・.mjs など。行き先の分からない import があれば、そのフォルダーの全部を数える。"""
    stack, found = [root / entry for entry in entries], set()
    while stack:
        path = stack.pop()
        if path in found:
            continue
        found.add(path)
        if path.suffix not in {".ts", ".tsx", ".mjs", ".js", ".jsx"}:
            continue
        for target in re.findall(r"""(?:from|import|require)\s*\(?\s*['"](\.{1,2}/[^'"]+)['"]""", path.read_text(encoding="utf-8")):
            base = (path.parent / target).resolve()
            hit = next((p for p in (base, *(base.with_name(base.name + s) for s in (".ts", ".tsx", ".mjs", ".js", ".jsx", ".json")),
                                    base / "index.ts", base / "index.tsx") if p.is_file()), None)
            stack += [hit] if hit else [p for p in base.parent.glob("*") if p.is_file()]
    return found


def installed(names):
    out = {}
    for name in sorted(names & set(DISTRIBUTIONS)):
        try:
            out[f"python:{DISTRIBUTIONS[name]}"] = version(DISTRIBUTIONS[name])
        except PackageNotFoundError:
            out[f"python:{DISTRIBUTIONS[name]}"] = "missing"
    return out


def inputs(root):
    """(数えるファイル, パッケージの版)。root はソース一式のルート。"""
    root = Path(root).resolve()
    modules, outside = python_files(root / "src" / PACKAGE)
    files = {root / "package.json", root / "pnpm-lock.yaml", *(root / "contracts").glob("*.json"), *modules, *script_files(root)}
    return sorted(files), installed(outside)
