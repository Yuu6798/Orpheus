"""既存の指摘が多く一度に 0 にできない検査で、件数が増えたら止める。

quality-limits.json に今の件数を書き、増えたら不合格、減ったら知らせる（下げるのは --update）。
対象は、ty の指摘（pyproject.toml の対象の外）、Ruff の B023（ループ変数を後で読む関数）と B905（zip の strict なし）、
複雑度が COMPLEXITY を超える関数。新しい関数はこの上限に収め、超えている既存の関数はそれ以上複雑にしない。
件数を増やす必要があるときは、理由を PR に書いて --update --allow-increase を使う。
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / ".github" / "quality-limits.json"
COMPLEXITY = 45
SCOPES = (".github", "examples", "scripts", "src", "tests", "tools/gpu_job", "tools/model3d", "tools/preview", "tools/terpsichore")
TYPED = {
    "tests": ["scripts", "tools/gpu_job"],
    "tools/model3d/src": ["tools/model3d/src/model3d/blender_adapter"],
    "tools/model3d/tests": ["tools/model3d/tests", "tools/model3d/src/model3d/blender_adapter"],
    "tools/terpsichore": ["tools/terpsichore/src"],
}
# どの PC でも同じ数になるように、OS と Python の版を決める。
PLATFORM = ["--python-platform", "linux", "--python-version", "3.13"]


def _tool(*args: str) -> str:
    done = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if done.returncode not in (0, 1):   # 1 は「指摘あり」
        raise SystemExit(f"{args[0]} を実行できません（終了コード {done.returncode}）\n{done.stderr[-2000:]}")
    return done.stdout


def _ruff(select: str, *config: str) -> list[dict]:
    found = json.loads(_tool("ruff", "check", "--isolated", "--no-cache", "--select", select, *config, "--output-format", "json", *SCOPES))
    for row in found:
        row["path"] = Path(row["filename"]).resolve().relative_to(ROOT).as_posix()
    return found


def measure() -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {"ty": {}}
    for scope, paths in TYPED.items():
        extra = [part for path in paths for part in ("--extra-search-path", path)]
        found = json.loads(_tool("ty", "check", *PLATFORM, *extra, "--config", f'src.include=["{scope}"]', "--output-format", "gitlab"))
        result["ty"][scope] = len(found)
    for code in ("B023", "B905"):
        counts = Counter(next(s for s in SCOPES if row["path"].startswith(s + "/")) for row in _ruff(code))
        result[code] = {scope: counts[scope] for scope in SCOPES if counts[scope]}
    complex_functions: dict[str, int] = {}
    for row in _ruff("C901", "--config", f"lint.mccabe.max-complexity={COMPLEXITY}"):
        name, value = re.findall(r"^`(.+)` is too complex \((\d+) > ", row["message"])[0]
        key = f"{row['path']}::{name}"
        complex_functions[key] = max(int(value), complex_functions.get(key, 0))
    result["complexity"] = dict(sorted(complex_functions.items()))
    return result


def compare(limits: dict[str, dict[str, int]], found: dict[str, dict[str, int]]) -> tuple[list[str], list[str]]:
    """(増えた分, 減った分)。上限の無い項目は、件数は 0、複雑度は COMPLEXITY を上限とみなす。"""
    more, less = [], []
    for kind in sorted(limits.keys() | found.keys()):
        old, new = limits.get(kind, {}), found.get(kind, {})
        base = COMPLEXITY if kind == "complexity" else 0
        for key in sorted(old.keys() | new.keys()):
            before, after = old.get(key, base), new.get(key, base)
            if after != before:
                (more if after > before else less).append(f"{kind} {key}: {before} -> {after}")
    return more, less


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update", action="store_true", help="今の件数を上限にする（減った分だけ）")
    parser.add_argument("--allow-increase", action="store_true", help="--update で増えた分も受け入れる")
    args = parser.parse_args(argv)
    found = measure()
    more, less = compare(json.loads(LIMITS.read_text(encoding="utf-8")) if LIMITS.is_file() else {}, found)
    for title, rows in (("増えました", more), ("減りました", less)):
        if rows:
            print(f"{title}:\n  " + "\n  ".join(rows))
    if more and not (args.update and args.allow_increase):
        print("指摘を直すか、理由を PR に書いて --update --allow-increase で上限を上げてください。")
        return 1
    if args.update:
        LIMITS.write_text(json.dumps(found, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"更新しました: {LIMITS.relative_to(ROOT).as_posix()}")
    elif less:
        print("::notice::python .github/check-quality-limits.py --update で上限を下げられます")
    else:
        print("件数は上限と同じです")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
