"""描画に使うコードだけから作る指紋（キャッシュの key 用）。

fx.fingerprint() は fx の全ファイルから作るので、下書き・マスク作り・取り込みなど、その描画が読まないファイルを直しても全部の run が
描き直しになり、逆に fx の外の読み手（動画のショットを読む dance/clips.py など）を直しても変わらなかった。ここでは入口のモジュールから
import を静的にたどり（関数の中の import も含む）、届いた .py と、そこに名前が書いてある隣の .json だけを混ぜる。

    drawing("timeline")   → 16 進 64 桁。種類は KINDS（render・timeline・overlay・dance・dance-passes・clips）

manifest の engine.fingerprint（記録用。どの版の fx で描いたか）は fx.fingerprint() のまま。
NEUTRAL は画素を決めない共通の入出力（JSON・ロック・子プロセス）で、数えない。数えないものを増やすときは、画素に関わらないことを確かめる。
"""
import ast
import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # src/mv_pipeline
PACKAGE = "mv_pipeline"
KINDS = {"render": ("fx.render", "encode"), "timeline": ("fx.sequence_render", "fx.render", "encode"),
         "overlay": ("fx.overlay", "encode"), "dance": ("dance.compose", "dance.hooks", "encode"),
         "dance-passes": ("dance.passes", "dance.finish_frames", "encode"), "clips": ("fx.clipprep", "encode")}
NEUTRAL = frozenset({"io", "process", "windows_job", "runner", "validate", "fx.runs", "fx.outputs", "fx.segments", "fx.codeprint",
                     "fx.sequence_segments", "fx.render_segments", "fx.overlay_segments", "dance.segments", "dance.runs"})


def _file(name):
    base = ROOT.joinpath(*name.split(".")) if name else ROOT
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    path = base.with_suffix(".py")
    return path if path.is_file() else None


def _imports(name, tree, is_package):
    """name（パッケージの中の名前。例 fx.render）が import する、同じパッケージの中の名前。"""
    parts = name.split(".") if name else []
    here = parts if is_package else parts[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.startswith(PACKAGE + "."):
                    yield item.name[len(PACKAGE) + 1:]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = here[:len(here) - (node.level - 1)]
            elif node.module and (node.module == PACKAGE or node.module.startswith(PACKAGE + ".")):
                base = []
            else:
                continue
            module = node.module or ""
            if not node.level:
                module = module[len(PACKAGE):].lstrip(".")
            base = base + (module.split(".") if module else [])
            if base:
                yield ".".join(base)
            for item in node.names:
                yield ".".join([*base, item.name])


@lru_cache(maxsize=None)
def _read(path):
    return ast.parse(path.read_bytes())


def files(entries, neutral=NEUTRAL):
    """entries から届く .py と、文字列で名前が出る隣の .json のパス（並べ替え済み）。"""
    seen, stack, out = set(), list(entries), set()
    while stack:
        name = stack.pop()
        if name in seen or name in neutral:
            continue
        seen.add(name)
        path = _file(name)
        if path is None:
            continue            # モジュールでなく属性の名前
        tree = _read(path)
        out.add(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".json"):
                beside = path.parent / node.value
                if "/" not in node.value and "\\" not in node.value and beside.is_file():
                    out.add(beside)
        if path.name != "__init__.py":        # パッケージの入口は、そこから先（説明や再輸出）をたどらない
            stack.extend(_imports(name, tree, False))
    return sorted(out)


@lru_cache(maxsize=16)
def drawing(kind, with_hooks=False):
    """種類 kind の描画に使うコードの指紋。with_hooks なら、hooks は fx・dance のどの部品も呼べるので、全体の指紋も混ぜる。"""
    digest = hashlib.sha256(kind.encode("ascii") + b"\0")
    if with_hooks:
        from .. import dance
        digest.update(dance.fingerprint().encode("ascii"))       # fx の指紋を含む
    for path in files(KINDS[kind]):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
