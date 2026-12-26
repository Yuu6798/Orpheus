"""Small desktop entry point for mv song. Import Tk only when opening the window."""
from __future__ import annotations

import argparse
import re
import secrets
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from orpheus_catalog.console import configure_output

from . import __version__
from .i18n import message
from .io import PipelineError


@dataclass(frozen=True)
class Request:
    destination: Path
    mode: str = "demo"
    audio: str = ""
    lyrics: str = ""
    images: tuple[str, ...] = ()
    previous: str = ""
    font: str = ""
    size: str = ""
    motion: str = ""
    anchor: str = ""
    bpm: str = ""
    reviewed: bool = False
    fps: str = "24"
    base: str = ""
    mouth: tuple[str, str, str] = ("", "", "")
    track: str = ""
    silent: bool = False
    frames: str = ""
    strength: str = ""
    prepare_base: bool = True

    def _movie(self, project, fps):
        if not self.base:
            raise PipelineError("口や文字を描く背景の画像か動画を選んでください。")
        command = ["cue-movie", str(Path(self.lyrics).absolute()), "--base", str(Path(self.base).absolute()),
                   "--fps", str(fps), "--out", str(project.absolute())]
        if self.silent:
            command.append("--silent")
        elif self.audio:
            command.extend(("--audio", str(Path(self.audio).absolute())))
        else:
            raise PipelineError("音源（WAV・MP3・FLAC など）を選ぶか「音声なし」を選んでください。")
        if self.prepare_base:
            command.append("--prepare-base")
        if self.font:
            command.extend(("--font", str(Path(self.font).absolute())))
        if self.track:
            if any(v.strip() for v in self.mouth):
                raise PipelineError("固定位置と移動台本のどちらか一方を指定してください。")
            command.extend(("--mouth-track", str(Path(self.track).absolute())))
        elif any(v.strip() for v in self.mouth):
            try:
                x, y, width = map(int, self.mouth)
            except ValueError as exc:
                raise PipelineError("口の位置 X、Y と幅をすべて整数で指定してください。") from exc
            command.extend(("--mouth", str(x), str(y), str(width)))
        if self.frames.strip():
            try:
                frames = int(self.frames)
            except ValueError as exc:
                raise PipelineError("長さはコマ数を整数で指定するか、空欄にしてください。") from exc
            if frames < 1:
                raise PipelineError("コマ数は 1 以上にしてください。")
            command.extend(("--frames", str(frames)))
        if self.strength.strip():
            try:
                value = float(self.strength)
            except ValueError:
                value = -1
            if not 0 <= value <= 1:
                raise PipelineError("発音の強さは 0〜1 の数値にしてください。")
            command.extend(("--strength", str(value)))
        return command

    def _cue_arguments(self, project: Path) -> list[str]:
        if not self.lyrics:
            raise PipelineError("発音の mora または文字の glyphs がある台本 JSON を選んでください。")
        try:
            fps = float(self.fps)
        except ValueError:
            fps = 0.0
        if not 1 <= fps <= 240:
            raise PipelineError("1 コマの基準には 1〜240 の数値を指定してください。通常は 24 fps です。")
        if self.mode == "movie":
            return self._movie(project, fps)
        cues = ["cue-editor", str(Path(self.lyrics).absolute()), "--fps", str(fps), "--out", str(project.absolute())]
        if self.audio:
            cues.extend(("--audio", str(Path(self.audio).absolute())))
        return cues

    def _append_song_inputs(self, command: list[str]) -> None:
        if self.lyrics:
            command.extend(("--lyrics", self.lyrics))
        for image in self.images:
            command.extend(("--image", image))
        if self.bpm.strip():
            try:
                bpm = float(self.bpm)
            except ValueError:
                bpm = 0
            if not 0 < bpm <= 600:
                raise PipelineError("BPM は 0 より大きく 600 以下の数値にしてください。分からなければ空欄で進めます。")
            command.extend(("--bpm", str(bpm)))
        if self.reviewed:
            if Path(self.lyrics).suffix.lower() == ".txt":
                raise PipelineError("テキストの歌詞は試写用です。試写して時刻を確認し、保存した JSON を選んでください。")
            command.append("--reviewed")

    def arguments(self, project: Path) -> list[str]:
        if self.mode in ("cues", "movie"):
            return self._cue_arguments(project)
        command = ["song", str(project.absolute())]
        if self.mode == "demo":
            command.append("--demo")
        elif self.mode == "new":
            if not (self.audio and self.lyrics and self.images):
                raise PipelineError("音源と歌詞、1枚以上の画像を選んでください。")
            command.extend(("--audio", self.audio))
        elif self.mode == "revise":
            if not self.previous:
                raise PipelineError("前回の result.json が入った出力フォルダーを選んでください。")
            command.extend(("--from", self.previous))
        else:
            raise PipelineError("制作方法を選んでください。")
        if self.mode != "demo":
            self._append_song_inputs(command)
        for flag, value in (("--size", self.size), ("--motion", self.motion), ("--anchor", self.anchor), ("--font", self.font)):
            if value:
                command.extend((flag, value))
        return command


def describe_progress(message):
    """工程の区切りと処理済みの枚数を表示する。残り時間は推定しない。"""
    if message.startswith("[editor] "):
        return 1, message.removeprefix("[editor] ")
    step = re.match(r"([1-5])/5  ", message)
    if step:
        return int(step[1]) - 1, message
    frames = re.match(r"\[(stills|lyrics|lyrics check|fx timeline|overlay|cue movie)] (\d+)/(\d+) (コマ|枚)(.*)", message)
    if frames and int(frames[3]):
        name, done, total, unit, tail = frames.groups()
        phase, action, base, span = {
            "stills": (1, "画像を準備", 0, 1),
            "lyrics": (2, "歌詞を描画", 1, .5),
            "lyrics check": (2, "歌詞を読み取り、時刻と照合", 1.5, .5),
            "fx timeline": (3, "背景を描画", 2, 1),
            "overlay": (4, "歌詞を合成", 3, .75),
            "cue movie": (4, "台本を映像に合成", 3, 1),
        }[name]
        value = base + span * min(1, int(done) / int(total))
        return value, f"{phase}/5  {action}    {done}/{total} {unit}{tail}"
    stage = re.match(r"\[(deliver|finish)] (\d+)/(\d+) (.+)", message)
    if stage and 1 <= int(stage[2]) <= int(stage[3]):
        name, index, total, action = stage.groups()
        phase, base, span = (4, 3.75, .25) if name == "deliver" else (5, 4, 1)
        return base + span * (int(index) - 1) / int(total), f"{phase}/5  {action}"
    return None, message


class Cancelled(PipelineError):
    pass


def run(request, notify, stopped):
    """Run in a worker. Only the UI thread may touch Tk widgets."""
    from . import process
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    project = request.destination / f"Orpheus-{stamp}-{secrets.token_hex(2)}"
    try:
        with process.cancellable(stopped):
            return _run(request, notify, stopped, project)
    except Cancelled:
        raise
    except Exception as exc:
        # The stop button ends FFmpeg at once, so the caller sees a broken pipe or a nonzero exit code.
        if stopped.is_set():
            raise _cancelled(request, project) from exc
        raise


def _cancelled(request, project):
    if request.mode == "movie":
        return Cancelled("台本の試写を中止しました。")
    if request.mode == "cues":
        return Cancelled("編集画面の作成を中止しました。")
    return Cancelled(f"処理を中止しました。途中までのファイルがある場合は次の場所に残っています。\n{project}")


def _run(request, notify, stopped, project):
    from .cli import parser
    from .cli_commands.song import render_song
    args = parser().parse_args(request.arguments(project))

    def progress(message):
        if stopped.is_set():
            raise _cancelled(request, project)
        notify(message)

    progress("準備しています")
    if request.mode == "movie":
        from .cli_commands.cue_movie import cue_movie_command
        return cue_movie_command(args, progress=progress)
    if request.mode == "cues":
        from .cli_commands.cue_editor import cue_editor_command

        def checkpoint():
            if stopped.is_set():
                raise _cancelled(request, project)

        progress("[editor] 台本を読み、編集画面を準備しています")
        result = cue_editor_command(args, checkpoint=checkpoint)
        return {**result, "project": str(args.out), "review_page": result["editor"]}
    return render_song(args, progress)


def cancel(stopped):
    """中止。実行中の FFmpeg は次の進捗を待たずに止める。"""
    from . import process
    process.cancel(stopped)


def explain(error):
    """画面に出す失敗の記録。CLI の --response-json と同じ分類・直す入力・次の手順を使う。"""
    from .cli_response import failure
    detail = failure("orpheus-start", error)["error"]
    recover = detail["recovery"]
    fixes = []
    for item in recover["required_inputs"]:
        where = "  ".join(str(item[key]) for key in ("path", "field") if item.get(key))
        fixes.append(item["reason"] + (f"\n    {where}" if where and where not in item["reason"] else ""))
    return {"code": detail["code"], "message": detail["message"] or type(error).__name__,
            "fixes": [text for text in dict.fromkeys(fixes) if text.strip() != detail["message"].strip()],
            "steps": [item["description"] for item in recover["next_actions"]],
            "log": detail["details"].get("log"), "cancelled": isinstance(error, Cancelled),
            "unexpected": detail["code"] == "INTERNAL_ERROR",
            "trace": "".join(traceback.format_exception(error)) if detail["code"] == "INTERNAL_ERROR" else ""}


def explanation(record):
    """explain の内容を、読む順に並べた文にする。コピーして問い合わせに使える。"""
    parts = [message(record["message"])]
    if record["fixes"]:
        parts.append(message("直す所") + "\n" + "\n".join("・" + message(text) for text in record["fixes"]))
    if record["steps"]:
        parts.append(message("次にすること") + "\n" + "\n".join("・" + message(text) for text in record["steps"]))
    if record["unexpected"]:
        parts.append(message("想定していない内部エラーです。下の記録を添えて報告してください。") + "\n" + record["trace"])
    if record["log"]:
        parts.append(message("ログ") + f"  {record['log']}")
    return "\n\n".join(parts) + f"\n\n{message('分類')}  {record['code']}"


def main(argv=None):
    if argv is None:
        configure_output()
    parser = argparse.ArgumentParser(prog="orpheus-start", description="ファイルを選んで歌詞付き MV を作る")
    parser.add_argument("--version", action="version", version=f"orpheus-start {__version__}")
    parser.add_argument("--check", action="store_true", help="ウィンドウを表示せずに起動環境を確認")
    args = parser.parse_args(argv)
    try:
        import tkinter as tk

        from .start_ui import Window
    except ImportError:
        print(message("この Python では Tk を使えません。Tk 付きの Python か、画面を使わない orpheus-mv song を利用してください。"),
              file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
        root.withdraw()
        Window(root)
        if args.check:
            from .cli_commands import _require_fx
            from .song_runtime import require_ffmpeg
            _require_fx()
            require_ffmpeg(finishing=True, strict=True)
            root.update_idletasks()
            root.destroy()
            print(f"Orpheus {__version__} / Tk {tk.TkVersion} / fx OK")
        else:
            root.deiconify()
            root.mainloop()
        return 0
    except tk.TclError as exc:
        print(message("画面を開けません。端末では orpheus-mv song を使えます。") + f"\n{exc}", file=sys.stderr)
    except PipelineError as exc:
        print(message(str(exc)), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
