"""PR の変更ファイルから、実行が必要な CI ジョブとサブステップを決める。

方針:
- 本体のテスト（python ジョブ）は、資料・記録・画面・道具のどれも読む。判定せずに、いつも動かす。
- push（main）や schedule、または差分を取得できない・未分類のファイルを含む場合は、安全側（すべて true）へ倒す。
  差分を取得できないのは設定の誤りなので、警告も出す。
- サードパーティ Action を増やさず、標準ライブラリと git だけで判定し、tests/test_ci_helpers.py で単体テストする。
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FLAGS = (
    "distribution",
    "python_core_smokes",
    "python_terpsichore",
    "python_daedalus",
    "python_aether",
    "python_athena",
    "python_desktop",
    "node",
    "render_smoke",
    "dependency_audit",
    "blender_vrm",
    "blender_model3d",
    "blender_terpsichore",
    "blender_daedalus",
)

NODE_EXTENSIONS = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".css")
ROOT_ALL_FILES = {"pyproject.toml", "uv.lock", ".github/workflows/ci.yml", ".github/ci-scope.py"}
DOCS_ONLY_FILES = {"README.md", "AGENTS.md", "CLAUDE.md", ".env.example", ".gitignore"}
NODE_FILES = {"package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml", "tsconfig.json", "tsconfig.web.json"}
# 評価・成熟度・書式・入口の一覧などの記録。OS で結果が変わらないので、PR では Linux の本体テストだけで確かめる。
# Windows / macOS と配布物は、main への push で全部を動かすときに確かめる。
RECORD_FILES = {f"src/orpheus_catalog/{name}" for name in (
    "catalog_tools.py", "evaluations.json", "formats.json", "maturity_assessments.json", "promotion.json",
    "tool_parameters.json")}
RECORD_PREFIXES = ("src/orpheus_catalog/evaluations_d/", "src/orpheus_catalog/maturity_d/")
LAUNCHER_FILES = {"Start-Orpheus.cmd", "Start-Orpheus.command", "Start-Orpheus.sh", "Windows-Help.html", "LICENSE", ".gitattributes"}
DIST_HELPERS = {
    ".github/check-distribution.py",
    ".github/check-posix-start.py",
    ".github/check-start-window.py",
    ".github/check-windows-preview.py",
    ".github/check-windows-start.py",
}


def all_flags(value: bool = True) -> dict[str, bool]:
    return dict.fromkeys(FLAGS, value)


def _enable(result: dict[str, bool], *names: str) -> None:
    for name in names:
        result[name] = True


def _apply_github(path: str, result: dict[str, bool]) -> bool:
    if path in DIST_HELPERS:
        _enable(result, "distribution")
        return True
    if path in {".github/check-quality-limits.py", ".github/quality-limits.json", ".github/dependabot.yml",
                ".github/check-ecosystem-pins.py"}:
        _enable(result, "python_desktop")
        return True
    if path == ".github/check-dependency-audit.py":
        _enable(result, "python_desktop", "dependency_audit")
        return True
    if path == ".github/check-terpsichore.py":
        _enable(result, "python_terpsichore")
        return True
    if path == ".github/check-daedalus.py":
        _enable(result, "python_daedalus")
        return True
    if path == ".github/check-aether.py":
        _enable(result, "python_aether")
        return True
    if path == ".github/check-athena.py":
        _enable(result, "python_athena")
        return True
    if path == ".github/list-tests.py":
        _enable(result, "python_desktop")
        return True
    if path == ".github/assert-no-pytest-skips.py":
        _enable(result, "python_desktop", "python_daedalus", "python_aether", "python_athena",
                "blender_vrm", "blender_model3d")
        return True
    if path in {".github/install-ubuntu-packages.sh", ".github/prepare-golden-references.sh"}:
        _enable(result, "render_smoke", "blender_vrm", "blender_model3d", "blender_terpsichore", "blender_daedalus")
        return True
    return False


def _apply_tools(path: str, result: dict[str, bool]) -> bool:
    if path.startswith("tools/terpsichore/"):
        _enable(result, "python_terpsichore", "blender_vrm", "blender_terpsichore", "blender_daedalus")
        if path == "tools/terpsichore/src/terpsichore/comparison.html":
            _enable(result, "node", "render_smoke")
        if path.startswith("tools/terpsichore/src/") or path in {"tools/terpsichore/pyproject.toml", "tools/terpsichore/LICENSE"}:
            _enable(result, "distribution")
        if path in {"tools/terpsichore/pyproject.toml", "tools/terpsichore/uv.lock"}:
            _enable(result, "dependency_audit")
        return True
    if path.startswith("tools/daedalus/"):
        _enable(result, "python_daedalus", "blender_vrm", "blender_daedalus")
        if path in {"tools/daedalus/pyproject.toml", "tools/daedalus/uv.lock"}:
            _enable(result, "dependency_audit")
        return True
    if path.startswith("tools/aether/"):
        _enable(result, "python_aether")
        if path in {"tools/aether/pyproject.toml", "tools/aether/uv.lock"}:
            _enable(result, "dependency_audit")
        return True
    if path.startswith("tools/athena/"):
        _enable(result, "python_athena")
        if path in {"tools/athena/pyproject.toml", "tools/athena/uv.lock"}:
            _enable(result, "dependency_audit")
        return True
    if path.startswith("tools/model3d/"):
        _enable(result, "distribution", "python_core_smokes", "python_desktop",
                "blender_vrm", "blender_model3d", "blender_daedalus")
        if path == "tools/model3d/src/model3d/ffmpeg_tool.py":
            _enable(result, "python_terpsichore")
        if path == "tools/model3d/pyproject.toml":
            _enable(result, "dependency_audit")
        return True
    if path.startswith("tools/preview/"):
        _enable(result, "distribution", "python_desktop")
        return True
    if path.startswith("tools/gpu_job/") or (path.startswith("tools/") and path.endswith(".py") and path.count("/") == 1):
        _enable(result, "python_desktop")
        return True
    return False


def _apply_src_and_assets(path: str, result: dict[str, bool]) -> bool:
    if path.startswith("src/mv_pipeline/"):
        _enable(result, "distribution", "python_core_smokes", "python_desktop", "render_smoke")
        if path.endswith(NODE_EXTENSIONS):
            _enable(result, "node")
        if path == "src/mv_pipeline/story/terpsichore_contract.py":
            _enable(result, "python_terpsichore")
        return True
    if path in RECORD_FILES or (path.startswith(RECORD_PREFIXES) and path.endswith(".json")):
        return True
    if path.startswith("src/orpheus_catalog/"):
        _enable(result, "distribution", "python_core_smokes", "python_desktop")
        return True
    if path.startswith("contracts/"):
        _enable(result, "distribution", "python_core_smokes", "python_desktop", "node", "render_smoke")
        return True
    if path.startswith("prompts/"):
        _enable(result, "distribution", "python_core_smokes", "python_desktop", "render_smoke")
        return True
    if path.startswith("examples/"):
        _enable(result, "python_core_smokes", "python_desktop")
        if path.startswith(("examples/fx_mv/", "examples/lyric-motion/", "examples/story/")):
            _enable(result, "distribution")
        if path.startswith("examples/lyric-motion/"):
            _enable(result, "node", "render_smoke")
        if path.startswith("examples/workflow/"):
            _enable(result, "render_smoke")
        return True
    if path.startswith("scripts/"):
        _enable(result, "python_core_smokes", "python_desktop")
        return True
    return False


def _apply_tests_docs_node(path: str, result: dict[str, bool]) -> bool:
    if path == "docs/terpsichore-dance.md":  # tools/terpsichore/tests/test_dance_sheet.py が、使える語の説明と照合する
        _enable(result, "python_terpsichore")
        return True
    if path.startswith(("docs/", ".claude/")) or path in DOCS_ONLY_FILES:
        return True
    if path in LAUNCHER_FILES:
        _enable(result, "distribution", "python_desktop")
        return True
    if path in NODE_FILES or path.startswith(("renderer/", "tests/ui/")):
        _enable(result, "node", "render_smoke")
        return True
    if path.startswith("tests/"):
        _enable(result, "python_desktop")
        return True
    return False


def classify(paths: list[str]) -> dict[str, bool]:
    """変更ファイルの一覧から、実行すべき CI フラグを返す。空または未分類を含む場合は全 true。"""
    cleaned = [p.strip().replace("\\", "/") for p in paths if p.strip()]
    if not cleaned:
        return all_flags(True)
    result = all_flags(False)
    for path in cleaned:
        if path in ROOT_ALL_FILES:
            return all_flags(True)
        matched = (
            _apply_src_and_assets(path, result)
            or _apply_tools(path, result)
            or _apply_tests_docs_node(path, result)
            or _apply_github(path, result)
        )
        if not matched:
            return all_flags(True)
        if path.endswith(".html"):
            _enable(result, "node")
    return result


def changed_files(base: str, head: str, cwd: Path = ROOT) -> list[str] | None:
    """base から head までに変わったファイルの一覧（移動は元と先の両方）。取得できなければ None（安全側へ倒す）。"""
    if not base or not head:
        return None
    done = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode != 0:
        return None
    return [name for name in done.stdout.split("\0") if name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT", ""))
    parser.add_argument("--paths", nargs="*", default=None, help="git の代わりに直接パスを渡す（テスト用）")
    args = parser.parse_args(argv)

    if args.paths is not None:
        flags = classify(args.paths)
    elif args.event != "pull_request":
        flags = all_flags(True)
    else:
        paths = changed_files(args.base, args.head)
        if paths is None:
            print("::warning title=ci-scope::変更の一覧を取れなかったので、全部の検査を動かします")
        flags = all_flags(True) if paths is None else classify(paths)

    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8", newline="\n") as stream:
            for key, value in flags.items():
                stream.write(f"{key}={'true' if value else 'false'}\n")
    print(json.dumps(flags, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
