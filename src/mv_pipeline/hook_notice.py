"""--hooks で渡された Python を実行する前に、どのファイルの何を動かすかを stderr へ 1 度だけ出す。

hooks は利用者の権限でそのまま動く（隔離も制限もしない）。ここは中身を実行せずに読むだけで、安全かどうかは判定しない。
構文の誤りやファイルの不在は、これまでどおり hooks を読み込む側が説明するので、ここでは何も出さない。"""
import ast
import hashlib
import sys
from collections.abc import Iterable
from pathlib import Path


def describe(path: str | Path, names: Iterable[str]) -> str | None:
    path = Path(path)
    try:
        source = path.read_bytes()
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return None
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    imported = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    assigned = {target.id for node in tree.body if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
    called = [name for name in names if name in defined | imported | assigned]
    return (f"hooks: {path.resolve()} の Python を、いまの利用者の権限で実行します"
            f"（sha256 {hashlib.sha256(source).hexdigest()[:12]}、呼ぶ関数: {'・'.join(called) or '読み込み時の処理だけ'}）")


def announce(path: str | Path | None, names: Iterable[str]) -> None:
    message = None if path is None else describe(path, names)
    if message:
        print(message, file=sys.stderr, flush=True)
