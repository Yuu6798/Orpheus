"""mv_pipeline の中の import を、実行せずに読む（描画のキャッシュの鍵に入れるコードを選ぶ render_code と fx.codeprint が使う）。

どこまでたどるか・何を数えないかは、使う側が決める。"""
import ast
from pathlib import Path

PACKAGE = "mv_pipeline"


def module_file(package: Path, name: str) -> Path | None:
    """パッケージの中の名前（例 fx.render）の .py。モジュールでない名前（関数や定数）は None。"""
    base = package.joinpath(*name.split("."))
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if path.is_file()), None)


def imports(tree: ast.AST, name: str, is_package: bool) -> tuple[set[str], set[str]]:
    """name の構文木が import する (同じパッケージの中の名前, 外のパッケージの名前)。関数の中の import も含む。"""
    here = name.split(".") if is_package else name.split(".")[:-1]
    inside, outside = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                head, _, rest = item.name.partition(".")
                (inside if head == PACKAGE else outside).add(rest if head == PACKAGE else head)
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".") if node.module else []
            if node.level:
                base = [*here[:len(here) - node.level + 1], *module]
            elif module[0] == PACKAGE:
                base = module[1:]
            else:
                outside.add(module[0])
                continue
            inside.add(".".join(base))
            inside |= {".".join([*base, item.name]) for item in node.names}
    return inside - {""}, outside
