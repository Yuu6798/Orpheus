"""Workspace archive commands."""
from pathlib import Path


def _archive_parser(commands):
    parser = commands.add_parser("archive", help="作業データを整理し Google Drive へ退避・復元する")
    actions = parser.add_subparsers(dest="archive_action", required=True)

    def action(name, text):
        return actions.add_parser(name, help=text, description=text, allow_abbrev=False)

    plan = action("plan", "中間ファイルの整理候補を調べ、削除せずに計画を保存する")
    plan.add_argument("root", type=Path)
    plan.add_argument("--scope", action="append", default=[], help="作業元からの相対フォルダー（複数可）")
    plan.add_argument("--keep", action="append", default=[], help="退避のみ行う素材や資料（複数可）")
    plan.add_argument("--protect", action="append", default=[], help="除外する相対パス（複数可）")
    plan.add_argument("--hours", type=int, default=24, help="最終更新からの最低経過時間（既定24時間）")
    plan.add_argument("--out", required=True, type=Path, help="新規の計画 JSON")
    pack = action("pack", "計画を照合し重複をまとめて分割 ZIP と検索ページを作る")
    pack.add_argument("root", type=Path)
    pack.add_argument("plan", type=Path)
    pack.add_argument("--out", required=True, type=Path)
    pack.add_argument("--part-mib", type=int, default=1024, help="分割の目安（元サイズ、MiB）")
    for name, help_text in (("list", "元の相対パスまたは文字列から退避先を探す"),
                            ("restore", "選択したデータを新しいフォルダーに復元・照合する")):
        sub = action(name, help_text)
        sub.add_argument("folder", type=Path, help="ZIP があるフォルダー")
        sub.add_argument("--legacy-csv", type=Path, help="旧形式の「退避と整理の一覧.csv」")
        sub.add_argument("--path", help="復元対象のファイルまたはフォルダーの相対パス")
        if name == "list":
            sub.add_argument("--query", default="", help="元のパスの部分一致")
        else:
            sub.add_argument("--out", required=True, type=Path)
    verify = action("verify", "ローカルの索引と ZIP の全内容を照合する")
    verify.add_argument("folder", type=Path)
    bind = action("bind", "Google Drive の空の同期フォルダーに確認ファイルを置く")
    bind.add_argument("folder", type=Path)
    bind.add_argument("--allow-send", action="store_true", required=True)
    for name, help_text in (("send", "本人専用の同期先を照合してコピーする（同期完了は別途確認）"),
                            ("check-drive", "Drive 上の権限・親・容量・ハッシュと ZIP の内容を照合する"),
                            ("release", "Drive と原本を再照合し、承認した計画の中間ファイルを削除する")):
        sub = action(name, help_text)
        if name == "send":
            sub.add_argument("bundle", type=Path)
            sub.add_argument("--allow-send", action="store_true", required=True)
        sub.add_argument("folder", type=Path, help="Google Drive の同期フォルダー")
        sub.add_argument("--folder-id", required=True, help="Drive 側のフォルダー ID")
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--live", action="store_true", help="Drive API を読み取り専用で照会する")
        source.add_argument("--evidence", type=Path, help="信頼できる Drive コネクタの直近の照合 JSON")
        sub.add_argument("--wait", type=int, default=0, help="--live の同期待機上限（秒）")
        if name == "release":
            sub.add_argument("root", type=Path)
            sub.add_argument("--confirm", required=True, help="承認した pack の index_sha256")
            sub.add_argument("--receipt", type=Path, required=True, help="処理を記録する新規 JSONL")
            sub.add_argument("--drop-parts", type=Path, help="照合済みローカル ZIP も取り除く場合に pack の出力先を指定")


def archive_command(args):
    import zipfile

    from .. import archive, archive_drive, archive_paths
    from ..io import PipelineError

    name = args.archive_action
    try:
        if name == "plan":
            return archive_paths.plan(args.root, args.scope, args.keep, args.protect, args.hours, args.out)
        if name == "pack":
            return archive.pack(args.root, args.plan, args.out, args.part_mib)
        if name in {"list", "restore"}:
            return archive.select(args.folder, legacy_csv=args.legacy_csv, path=args.path,
                                  query=getattr(args, "query", ""), out=getattr(args, "out", None))
        if name == "verify":
            return archive.verify(args.folder, archive.load(args.folder))
        if name == "bind":
            return archive_drive.bind(args.folder)
        auth = {"folder_id": args.folder_id, "wait": args.wait, "evidence": args.evidence}
        if name == "send":
            return archive_drive.send(args.bundle, args.folder, **auth)
        if name == "check-drive":
            return archive_drive.verify_drive(args.folder, **auth)
        return archive_drive.release(args.folder, args.root, args.confirm, args.receipt,
                                     drop_parts=args.drop_parts, **auth)
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError, zipfile.BadZipFile, RuntimeError) as exc:
        raise PipelineError("退避データまたは照合情報が不正です。元の一覧・ZIP・権限を確認してください") from exc
