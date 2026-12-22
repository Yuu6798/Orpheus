"""Local builders for the sample packages."""

import argparse
import json
import subprocess
from pathlib import Path
from zipfile import BadZipFile

from mv_pipeline.io import PipelineError

from . import archive, browser, windows


def main():
    parser = argparse.ArgumentParser(description="公開用の合成見本だけを使って Orpheus の体験版を作ります。")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="新しい ZIP のパス")
    action.add_argument("--verify", type=Path, help="配布ファイル一覧とチェックサムを照合する ZIP")
    parser.add_argument("--font", type=Path, help="見本の描画に使う日本語フォント")
    parser.add_argument("--windows", action="store_true", help="Windows の制作画面と見本の編集素材を追加")
    parser.add_argument("--wheels", type=Path, help="固定した依存関係の .whl を集めたフォルダー。入れると、初回の準備も通信なしで行える（--windows と使う）")
    args = parser.parse_args()
    if args.verify and (args.font or args.wheels):
        parser.error("検査に --font と --wheels は不要です")
    if args.wheels and not args.windows:
        parser.error("--wheels は --windows と一緒に使います")
    try:
        if args.verify:
            result = windows.verify(args.verify) if args.windows else archive.verify(args.verify, browser.ALLOWED)
        else:
            result = windows.build(args.out, args.font, args.wheels) if args.windows else browser.build(args.out, args.font)
    except (OSError, ValueError, BadZipFile, PipelineError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"体験版の作成・検査に失敗しました。{exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
