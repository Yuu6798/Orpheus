"""mv の入口（pyproject の `mv = "mv_pipeline.cli:main"` と `python -m mv_pipeline.cli`）。parser の組み立て（登録の順が help の
並び）・実行の共通部分（結果の出力と、例外の 1 行化）・MV のプロジェクトの命令を持つ。fx・dance などのまとまりの組み立てと処理は
mv_pipeline/cli_commands/ にあり、ここから以前の名前で読める。"""
import argparse
import json
import subprocess
import sys
import traceback
import wave
from contextlib import ExitStack
from pathlib import Path

from orpheus_catalog.console import configure_output, write_stdout

from . import __version__, cli_response
from .cli_commands import _progress, _require_fx  # noqa: F401  # （以前の名前。各まとまりの処理が使う）
from .cli_commands.archive import _archive_parser, archive_command
from .cli_commands.audio import _audio_parser, audio_command
from .cli_commands.cue_editor import _cue_editor_parser, cue_editor_command
from .cli_commands.cue_movie import _cue_movie_parser, cue_movie_command
from .cli_commands.dance import _dance_parser, dance_command
from .cli_commands.decompile import _decompile_parser, decompile_command, decompile_score_command, recast_command
from .cli_commands.deliver import _deliver_parser, deliver_command
from .cli_commands.export import _export_parser, export_command
from .cli_commands.formats import _formats_parser, formats_command
from .cli_commands.fx import _fx_parser, fx_command
from .cli_commands.gate import _gate_parser, gate_command
from .cli_commands.handoff import _handoff_parser, handoff_command
from .cli_commands.inspection import _inspect_parser, inspect_command
from .cli_commands.layer import _layer_parser, layer_command
from .cli_commands.lipsync import _lipsync_parser, lipsync_command
from .cli_commands.lyric_motion import _lyric_motion_parser, lyric_motion_command
from .cli_commands.lyrics import _lyrics_parser, lyrics_command
from .cli_commands.mora_draft import _mora_draft_parser, mora_draft_command
from .cli_commands.mouth_track import _mouth_track_parser, mouth_track_command
from .cli_commands.overlay import _overlay_parser, overlay_command
from .cli_commands.sheet import _sheet_parser, sheet_command
from .cli_commands.song import _song_parser, song_command
from .cli_commands.song_clip import _song_clip_parser, song_clip_command
from .cli_commands.song_history import _song_history_parser, song_history_command
from .cli_commands.story import _story_parser, story_command
from .cli_commands.workbench import _features_parser, _workbench_parser, features_command, workbench_command
from .cli_commands.workflow import _workflow_parser, workflow_command
from .i18n import message
from .io import PipelineError, RecoveryError, atomic_json
from .locks import describe, output_lock, project_lock, project_owner
from .locks import session as lock_session
from .runner import read_job_json


class _Version(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if isinstance(parser, cli_response.ArgumentParser):
            raise _VersionRequested
        print(f"mv {__version__}")
        parser.exit(0)


class _VersionRequested(Exception):
    pass


def parser(*, response_json=False, expand_story=True):
    parser_class = cli_response.ArgumentParser if response_json else argparse.ArgumentParser
    from . import i18n
    from .cli_help import OVERVIEW, OVERVIEW_EN

    p = parser_class(prog="mv", add_help=False, usage="%(prog)s [-h] [--version] [--response-json] [--lock-wait SECONDS] [--detailed-exit-codes] COMMAND ...",
                     description=OVERVIEW if i18n.language() == "ja" else OVERVIEW_EN, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-h", "--help", action="help", help="この案内を表示する")
    p.add_argument("--version", action=_Version, nargs=0, help="インストール済みの版を表示する")
    p.add_argument("--response-json", action="store_true",
                   help="コマンドの前に指定すると、結果を JSON で返す")
    p.add_argument("--lock-wait", type=float, metavar="SECONDS",
                   help="ほかの処理が同じプロジェクトや保存先を使用中なら、終わるまでこの秒数だけ待つ"
                        "（既定は待たない。環境変数 ORPHEUS_LOCK_WAIT_S でも指定できる）")
    p.add_argument("--detailed-exit-codes", action="store_true",
                   help="エラーの終了コードを原因ごとに分ける（既定はどれも 1。環境変数 ORPHEUS_EXIT_CODES=detailed でも同じ）")
    # The grouped overview replaces the two unbroken lists of all commands.
    # Keep subparser registration and individual help for the catalog and CLI.
    commands = p.add_subparsers(prog=p.prog, dest="command", required=True, help=argparse.SUPPRESS)
    init = commands.add_parser("init")
    init.add_argument("project", type=Path)
    init.add_argument("--audio", type=Path, required=True)
    init.add_argument("--lyrics", type=Path, required=True)
    init.add_argument("--start", type=float, default=0)
    init.add_argument("--duration", type=float)
    init.add_argument("--fps", type=int, default=30)
    init.add_argument("--width", type=int, default=1920)
    init.add_argument("--height", type=int, default=1080)
    for name in ["analyze", "export-brief", "verify", "resume", "status", "confirm-assets"]:
        sub = commands.add_parser(name)
        sub.add_argument("project", type=Path)
        if name == "analyze":
            sub.add_argument("--structure", action="store_true",
                             help="区切り・調・和音・小節の頭の候補も work/structure.json に書く（推定。analysis.json には入れない。実験的）")
        if name == "resume":
            sub.add_argument("--from", dest="start", choices=["analyze", "separation", "alignment", "render"],
                             help="この工程からやり直す（既定は描画だけ）。separation・alignment は、前に使った設定の外部プログラムを動かす")
    for name in ["import-storyboard", "import-assets", "import-alignment", "apply-edits", "update-lyrics"]:
        sub = commands.add_parser(name)
        sub.add_argument("project", type=Path)
        sub.add_argument("file", type=Path)
    rebase = commands.add_parser("rebase-storyboard", help="解析・歌詞の変更後に、絵コンテの結び付きだけを付け替える")
    rebase.add_argument("project", type=Path)
    rebase.add_argument("--drop-missing-lyrics", action="store_true", help="無くなった歌詞への参照をシーンから外す（既定は一覧を出して止まる）")
    for name in ["render", "preview", "validate"]:
        sub = commands.add_parser(name)
        sub.add_argument("project", type=Path)
        sub.add_argument("--profile", choices=["final", "preview"], default="preview" if name == "preview" else "final")
        if name != "validate":
            sub.add_argument("--share-inputs", action="store_true",
                             help="前の run と同じ中身の音源・画像を複製せず、run どうしのハードリンクで容量を節約する（既定は複製）")
        if name == "preview":
            sub.add_argument("--studio", action="store_true", help="Open the same composition in Remotion Studio")
    demo = commands.add_parser("demo")
    demo.add_argument("project", type=Path)
    demo.add_argument("--width", type=int, default=1920)
    demo.add_argument("--height", type=int, default=1080)
    adapter = commands.add_parser("run-adapter")
    adapter.add_argument("project", type=Path)
    adapter.add_argument("config", type=Path)
    adapter.add_argument("--kind", choices=["alignment", "separation"], required=True)
    _fx_parser(commands)
    _dance_parser(commands)
    _gate_parser(commands)
    _handoff_parser(commands)
    _inspect_parser(commands)
    _decompile_parser(commands)
    _workflow_parser(commands)
    _formats_parser(commands)
    _export_parser(commands)
    _sheet_parser(commands)
    _layer_parser(commands)
    _overlay_parser(commands)
    _deliver_parser(commands)
    _audio_parser(commands)
    _lyric_motion_parser(commands)
    _lyrics_parser(commands)
    _lipsync_parser(commands)
    _mouth_track_parser(commands)
    _mora_draft_parser(commands)
    _cue_editor_parser(commands)
    _cue_movie_parser(commands)
    _song_parser(commands)
    _archive_parser(commands)
    _song_clip_parser(commands)
    _song_history_parser(commands)
    _workbench_parser(commands)
    _features_parser(commands)
    _story_parser(commands, expand=expand_story)
    return i18n.translate_parser(p)


# ---- 実行 ------------------------------------------------------------------
#
# どのコマンドも「引数 → 結果（dict / list / str / Path / None）」の関数で、_run が stdout への出力と
# 例外の 1 行化を引き受ける。検査の不合格など「結果は出すが終了コードは 1」は args.failed で伝える。

CLI_ERRORS = (PipelineError, OSError, ValueError, KeyError, ImportError, wave.Error, subprocess.CalledProcessError)


def _print_result(result):
    """str はそのまま、dict / list / None は JSON、それ以外（Path など）は str で 1 つ出す。"""
    if result is None or isinstance(result, (dict, list)):
        return write_stdout(json.dumps(result, ensure_ascii=False, indent=2))
    return write_stdout(str(result))


def _run(function, args):
    """function(args) の結果を stdout に出して終了コードを返す。例外（出力の途中の OSError も）は stderr に出して 1（中断は 130）。"""
    detailed = cli_response.detailed_codes(args)
    try:
        if not _print_result(function(args)):
            return 1
    except CLI_ERRORS as error:
        print(f"Error: {message(str(error))}", file=sys.stderr)
        log = error.recovery_details.get("log") if isinstance(error, RecoveryError) else None
        if log and str(log) not in str(error):
            print(message(f"ログの全文  {log}"), file=sys.stderr)
        if cli_response.error_code(error) == "DEPENDENCY_ERROR":
            print(message("足りない部品と足し方の一覧  orpheus-mv features"), file=sys.stderr)
        return cli_response.exit_code(error, detailed)
    except KeyboardInterrupt as error:
        print(f"Error: {message('操作を中断しました。')}", file=sys.stderr)
        return cli_response.exit_code(error, detailed)
    except Exception as error:
        # 入力ではなくプログラムの誤り。直すための情報（呼び出しの跡）は残し、最後の行で何が起きたかを伝える
        traceback.print_exception(error)
        text = f"想定していない内部エラーです（{type(error).__name__}: {error}）。上の内容を添えて報告してください。"
        print(f"Error: {message(text)}", file=sys.stderr)
        return cli_response.exit_code(error, detailed)
    return getattr(args, "failed", 0)


# ---- 実験的なサブコマンド群（project_lock ではなく、保存先ごとの output_lock） -----
#
# まとまりごとの組み立て（_X_parser）と処理（X_command）は mv_pipeline/cli_commands/ にある（上で読み、ここから出し直す）。

GROUP_COMMANDS = {"fx": fx_command, "dance": dance_command, "gate": gate_command, "handoff": handoff_command,
                  "decompile": decompile_command,
                  "decompile-score": decompile_score_command,
                  "decompile-recast": recast_command,
                  "lyric-motion": lyric_motion_command,
                  "lyrics": lyrics_command,
                  "lipsync": lipsync_command,
                  "mouth-track": mouth_track_command,
                  "mora-draft": mora_draft_command,
                  "cue-editor": cue_editor_command,
                  "cue-movie": cue_movie_command,
                  "song": song_command,
                  "archive": archive_command,
                  "song-clip": song_clip_command,
                  "workbench": workbench_command, "features": features_command,
                  "song-history": song_history_command,
                  "story": story_command,
                  "inspect": inspect_command, "workflow": workflow_command, "formats": formats_command, "export": export_command, "overlay": overlay_command,
                  "sheet": sheet_command, "layer": layer_command, "deliver": deliver_command, "audio": audio_command}


# 保存先を省いたとき、入力の隣に決まった名前で書くコマンドの入力（引数の名前）。同じ入力の同時実行を断つ
DERIVED_OUTPUTS = {"audio grid": "source", "audio hits": "source", "audio keys": "spec", "audio end": "source", "audio lows": "source",
                   "audio features": "source", "gate check": "config", "gate flashes": "video", "gate tail": "video",
                   "gate final": "video", "gate preflight": "report"}
# --out ではなく、引数で受けた場所を書き換えるコマンド
WRITES_IN_PLACE = {"gate demo": ("dir",), "archive bind": ("folder",), "archive send": ("folder",), "archive check-drive": ("folder",),
                   "archive release": ("folder", "root"), "song-history pack": ("archive",), "workflow omit": ("plan",),
                   "workflow restore": ("plan",)}


def write_targets(args):
    """このコマンドが書く場所。読むだけなら空。fx・dance などは、これに加えて自分の出力先の project_lock も持つ。"""
    name = next((getattr(args, key) for key in (f"{args.command.replace('-', '_')}_command", "archive_action", "action")
                 if isinstance(getattr(args, key, None), str)), "")
    name = f"{args.command} {name}".strip()
    out = getattr(args, "out", None)
    if isinstance(out, Path):
        return [out]
    if name in DERIVED_OUTPUTS:
        source = getattr(args, DERIVED_OUTPUTS[name], None)
        return [] if source is None else [Path(f"{source}.{name.replace(' ', '-')}")]
    return [path for key in WRITES_IN_PLACE.get(name, ()) if isinstance(path := getattr(args, key, None), Path)]


def group_command(args):
    """まとまりのコマンドを、書く場所のロックの中で実行する。"""
    with ExitStack() as stack:
        for target in write_targets(args):
            stack.enter_context(output_lock(target))
        return GROUP_COMMANDS[args.command](args)


# ---- MV プロジェクトのコマンド（project_lock の中で動く） -----------------------

def _demo(root, args):
    from .demo import create
    return create(root, args.width, args.height)


def _validate(root, args):
    from . import validate
    *_, warnings = validate.bundle(root, args.profile)
    return {"valid": True, "warnings": warnings}


def _confirm_assets(root, args):
    result = {"changed": [], "review_required": []}
    atomic_json(root / "work/asset-review.json", result)
    return result


def _status(root):
    """job.json をそのまま返す。1 つのファイルを丸ごと置き換える記録なので、描画中でもロックを待たずに読める。"""
    job = read_job_json(root / "job.json")
    stages = job.get("stages") if isinstance(job, dict) else None
    running = [name for name, stage in stages.items() if isinstance(stage, dict) and stage.get("status") == "running"] \
        if isinstance(stages, dict) else []
    busy, owner = project_owner(root)
    if busy:
        print(f"実行中  {describe(owner) or '使用中の処理の記録はありません'}", file=sys.stderr)
    elif running:
        print(f"{'、'.join(running)} は途中で止まっています。動かしている処理はありません。", file=sys.stderr)
    return job


def _rebase_storyboard(root, args):
    from .lyric_changes import rebase_storyboard
    return rebase_storyboard(root, args.drop_missing_lyrics)


def _pipeline():
    from . import pipeline
    return pipeline


PROJECT_COMMANDS = {
    "init": lambda root, a: _pipeline().initialize(root, a.audio, a.lyrics, a.start, a.duration, a.fps, a.width, a.height),
    "demo": _demo,
    "analyze": lambda root, a: _pipeline().analyze(root, a.structure),
    "export-brief": lambda root, a: _pipeline().export_brief(root),
    "import-storyboard": lambda root, a: _pipeline().import_storyboard(root, a.file),
    "rebase-storyboard": _rebase_storyboard,
    "import-assets": lambda root, a: _pipeline().import_assets(root, a.file),
    "import-alignment": lambda root, a: _pipeline().import_alignment(root, a.file),
    "apply-edits": lambda root, a: _pipeline().import_edits(root, a.file),
    "update-lyrics": lambda root, a: _pipeline().update_lyrics(root, a.file),
    "render": lambda root, a: _pipeline().render(root, a.profile, share_inputs=a.share_inputs),
    "preview": lambda root, a: _pipeline().render(root, a.profile, a.studio, share_inputs=a.share_inputs,
                                                  **({"studio_stdout": sys.stderr} if getattr(a, "response_json", False) else {})),
    "validate": _validate,
    "verify": lambda root, a: _pipeline().verify(root),
    "resume": lambda root, a: _pipeline().resume(root, a.start),
    "status": lambda root, a: _status(root),
    "confirm-assets": _confirm_assets,
    "run-adapter": lambda root, a: _pipeline().run_adapter(root, a.config, a.kind),
}


def project_command(args):
    """`mv <command> PROJECT` を project_lock の中で実行し、結果を返す。結果の無いコマンドは "OK"。"""
    function = PROJECT_COMMANDS.get(args.command)
    if function is None:
        raise PipelineError(f"Unsupported command: {args.command}")
    root = args.project.resolve()
    if args.command == "demo":
        # Avoid even adding a lock file to an unrelated, nonempty directory.
        from .creation import demo_directory
        demo_directory(args.project, project=True)
    if args.command == "status":
        return function(root, args)
    with project_lock(root) as leftover:
        if leftover:
            print(f"前の処理（{describe(leftover)}）は途中で止まっています。保存済みの記録から続けます。", file=sys.stderr)
        result = function(root, args)
    return "OK" if result is None else result


def main(argv=None):
    if argv is None:
        configure_output()
    raw = list(sys.argv[1:] if argv is None else argv)
    actual_argv = cli_response.recovery.invocation(None if argv is None else raw)
    invocation_cwd = str(Path.cwd())
    # The catalog uses parser() to inspect the entire tree. Other commands only
    # need the group name in the choice list, never its nested parsers.
    json_mode = cli_response.requested(raw)
    command_parser = parser(response_json=json_mode, expand_story="story" in raw)
    try:
        args = command_parser.parse_args(raw)
    except _VersionRequested:
        return cli_response.emit(cli_response.success("mv", {"version": __version__}))
    except cli_response.ArgumentError as error:
        return cli_response.emit(cli_response.failure(error.command, error, 2, argv=actual_argv, cwd=invocation_cwd))
    except cli_response.HelpRequested as help_request:
        return cli_response.emit(cli_response.success(help_request.command, {"help": help_request.text}))
    if json_mode:
        args.response_json = True
    function = group_command if args.command in GROUP_COMMANDS else project_command
    name = cli_response.command_name(command_parser, args)
    try:
        cli_response.detailed_codes(args)
        locks = lock_session(name, args.lock_wait)
        with locks:
            if args.response_json:
                return cli_response.run(function, args, name, argv=actual_argv, cwd=invocation_cwd)
            return _run(function, args)
    except RecoveryError as error:     # --lock-wait などの値の誤り。命令はまだ始まっていない
        if args.response_json:
            return cli_response.emit(cli_response.failure(name, error, 2, argv=actual_argv, cwd=invocation_cwd))
        print(f"Error: {message(str(error))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
