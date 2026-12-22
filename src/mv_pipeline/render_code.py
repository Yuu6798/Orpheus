"""Remotion の描画（mv render）の結果を決めるコードの一覧。キャッシュの鍵に使う。

以前はリポジトリの src/mv_pipeline の全部と uv.lock から作っていたので、ダンスや検品のコードを直しても描き直しになった。ここでは入口の
ファイルから import を静的にたどり（関数の中の import も含む）、届いたものだけを数える。依存の版は、lock の全体ではなく、この経路の
Python が使うパッケージの、いま入っている版で見る（JavaScript 側は推移依存まで動画に関わるので pnpm-lock.yaml の全体のまま）。
"""
import ast
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE = "mv_pipeline"
PYTHON_ENTRY = "pipeline"
SCRIPT_ENTRIES = ("renderer/render.mjs", "renderer/src/index.tsx")
# 名前が import 名と違うもの。標準ライブラリはここに無く、版も調べない
DISTRIBUTIONS = {"PIL": "pillow", "jsonschema": "jsonschema", "imageio_ffmpeg": "imageio-ffmpeg", "numpy": "numpy"}


def _module(package, name):
    base = package.joinpath(*name.split("."))
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if path.is_file()), None)


def _imports(path, name):
    """(同じパッケージの中の名前, 外のパッケージの名前)。"""
    here = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    inside, outside = set(), set()
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            for item in node.names:
                head, _, rest = item.name.partition(".")
                (inside if head == PACKAGE else outside).add(rest if head == PACKAGE else head)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                base = [*here[:len(here) - node.level + 1], *filter(None, module.split("."))]
            elif module.split(".")[0] == PACKAGE:
                base = module.split(".")[1:]
            else:
                outside.add(module.split(".")[0])
                continue
            inside.add(".".join(base))
            inside |= {".".join([*base, item.name]) for item in node.names}
    return inside - {""}, outside


def python_files(package, entry=PYTHON_ENTRY):
    """(entry から届く .py, 使う外のパッケージ)。モジュールの名前のほか、途中のパッケージの __init__ も数える。"""
    seen, stack, found, outside = set(), [entry], {package / "__init__.py"}, set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module(package, name)
        if path is None:
            continue                              # モジュールではなく、関数や定数の名前
        found.add(path)
        inside, other = _imports(path, name)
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
