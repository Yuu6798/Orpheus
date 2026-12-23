"""受け渡しの片を元に戻すスクリプトの組み立て（`mv deliver split`）。ファイルは書かない。

ASCII の名前で行が cmd の上限に収まるときの bat は、これまでどおり `deliver.py` の雛形で作る。ここにあるのは次の 2 つ。

- `long_bat`: 名前に ASCII 以外の字や空白があるか、片が多くて 1 行に並ばないときの bat。UTF-8（BOM なし）で、先頭で `chcp 65001` に切り替える。
  片を何本かずつの行に分け、2 行目からは元に戻す先のファイルへ足す（`copy /b 先 + 片`）。
- `posix_sh`: macOS・Linux・Git Bash 用の sh。`sha256sum` か `shasum`、`base64 -d` か `-D` の、ある方を使う。
"""
from __future__ import annotations

GROUP_CHARS = 2000          # bat の 1 行に並べる片の名前の字数の目安（cmd の上限 8,191 字より十分に短く）
# Windows のファイル名に使えない字と、bat・sh の引用符の中でも意味を持つ字
_NAME_BAD = set('<>:"/\\|?*%!^&\'`$')


def name_problem(name: str) -> str | None:
    """結合のスクリプトに書けない名前なら、その理由を返す。"""
    bad = sorted({c for c in name if c in _NAME_BAD or not c.isprintable()})
    if bad:
        return f"使えない字 {' '.join(repr(c) for c in bad)} があります"
    if not name or name in (".", "..") or name != name.strip(" ") or name.endswith("."):
        return "空の名前・前後の空白・終わりの点は使えません"
    return None


def _groups(names: list[str]) -> list[list[str]]:
    groups: list[list[str]] = [[]]
    size = 0
    for name in names:
        if groups[-1] and size + len(name) + 5 > GROUP_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(name)
        size += len(name) + 5
    return groups


def long_bat(title: str, nbytes: int, pieces: list[str], parts: list[str], name: str, sha: str) -> str:
    """pieces は渡すファイル、parts はつなぐ片。先頭が違うとき（テキストの片）は、certutil で戻してからつなぐ。"""
    text_head = pieces[0] != parts[0]
    drop_head = f'del "{parts[0]}" & ' if text_head else ""
    lines = ["@echo off", "chcp 65001 >nul",
             f"rem {title} の元データ（{nbytes:,} バイト）を片から結合して SHA-256 を照合します（このフォルダで実行）", 'cd /d "%~dp0"']
    for group in _groups(pieces):
        quoted = " ".join(f'"{part}"' for part in group)
        lines.append(f"for %%F in ({quoted}) do if not exist %%F (echo 見つからない片があります: %%~F & pause & exit /b 1)")
    if text_head:
        lines += [f'certutil -f -decode "{pieces[0]}" "{parts[0]}" >nul',
                  "if errorlevel 1 (echo 先頭の片を base64 から戻せませんでした & pause & exit /b 1)"]
    for index, group in enumerate(_groups(parts)):
        joined = " + ".join(f'"{part}"' for part in group)
        lines += [f'copy /y /b {joined} "{name}" >nul' if index == 0 else f'copy /y /b "{name}" + {joined} >nul',
                  f'if errorlevel 1 (echo 片を結合できませんでした & {drop_head}pause & exit /b 1)']
    if text_head:
        lines.append(f'del "{parts[0]}"')
    lines += [f'certutil -hashfile "{name}" SHA256', f"echo 期待する SHA-256: {sha}",
              f'certutil -hashfile "{name}" SHA256 | findstr /i /c:"{sha}" >nul',
              "if errorlevel 1 (echo 【NG】一致しません。片がそろっているか確かめてください & pause & exit /b 1) "
              f'else (echo 【OK】一致しました。"{name}" が元の動画です)', "pause", ""]
    return "\n".join(lines)


def posix_sh(title: str, nbytes: int, pieces: list[str], parts: list[str], name: str, sha: str) -> str:
    """片をつないで照合する sh。合わなければ元に戻したファイルを残さず、終了コード 1 で終わる。

    macOS の sh（bash 3.2）は、`$want）` のように全角の字が続くと、その字まで変数の名前と読む。変数は `${want}` と書く。
    """
    text_head = pieces[0] != parts[0]
    listed = "\n".join("need " + " ".join(f"'./{part}'" for part in group) for group in _groups(pieces))
    joined = "\n".join("cat " + " ".join(f"'./{part}'" for part in group) + ' >> "$work"'
                       for group in _groups(pieces[1:] if text_head else pieces) if group)
    decode = ""
    if text_head:
        decode = """decode() { if printf 'QQ==' | base64 -d >/dev/null 2>&1; then base64 -d; else base64 -D; fi; }
"""
        joined = f"""sed -e '/^-----/d' './{pieces[0]}' | tr -d '\\r' | decode >> "$work"\n""" + joined
    return f"""#!/bin/sh
# {title} の元データ（{nbytes:,} バイト）を片から結合して SHA-256 を照合します（sh join_master.sh）
set -eu
cd "$(dirname "$0")"
name='{name}'
want={sha}
hash_of() {{ if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -d ' ' -f 1; }}
{decode}need() {{ for part in "$@"; do [ -f "$part" ] || {{ echo "見つからない片があります: $part" >&2; exit 1; }}; done; }}
{listed}
work="./.$name.joining"
trap 'code=$?; rm -f "$work"; exit "$code"' EXIT
: > "$work"
{joined}
got=$(hash_of "$work")
echo "SHA-256: $got"
if [ "$got" != "$want" ]; then
  echo "【NG】一致しません。片がそろっているか確かめてください（期待する SHA-256: ${{want}}）" >&2
  exit 1
fi
command -p mv -f "$work" "./$name"   # Orpheus の仮想環境では、mv が Orpheus の命令になる
echo "【OK】一致しました。$name が元の動画です"
"""
