"""フック（利用者の Python の台本）を動かす前に、どのファイルの何を動かすかを 1 行で示す。標準ライブラリだけ（Blender の中でも外でも使う）。

フックは、利用者の権限でそのまま動く（隔離も制限もしない）。ここは中身を実行せずに読むだけで、安全かどうかは判定しない。
読めない・構文の誤りがあるファイルでは None を返す（わけは、フックを読み込む側が説明する）。
"""
import ast
import hashlib
import os
import sys


def describe(path, names):
    """実行の前に見せる文。names は、台本にあれば呼ぶ関数の名前。"""
    try:
        with open(path, "rb") as stream:
            source = stream.read()
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return None
    there = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    there |= {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    there |= {target.id for node in tree.body if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
    called = "・".join(name for name in names if name in there) or "読み込み時の処理だけ"
    return (f"hooks: {os.path.abspath(path)} の Python を、いまの利用者の権限で実行します"
            f"（sha256 {hashlib.sha256(source).hexdigest()[:12]}、呼ぶ関数: {called}）")


def announce(path, names):
    """describe の文を stderr へ出す。"""
    message = describe(path, names)
    if message:
        print(message, file=sys.stderr, flush=True)
