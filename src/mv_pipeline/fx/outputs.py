"""run の動画 1 本の書き出しと技術検査をまとめる部品（fx render・fx timeline render・overlay・dance render が共通で使う）。

    item, path = write(run, "timeline", frames, size, fps, crf, n_frames, audio, output)

item は manifest の variants の 1 つ（path・frames・sha256・technical_pass・checks・render_seconds）。output が None（既定）なら、
これまでと同じ H.264 8 bit BT.709 の MP4 と同じ検査。既定以外（encode_formats.resolve の結果）なら拡張子・画素の形・色のタグを
その形式のものとして書いて確かめ、item に encoding を残す。exr は連番のフォルダなので、各コマの sha256 の一覧（<name>.frames.json）を
item の path にする（再利用のとき runs.reusable が一覧とコマを照合する）。
"""
import json
import os

from .. import encode_formats
from ..io import PipelineError, same_file, sha256
from . import probe

LIST_SCHEMA = "fx-frames/0.1"


def refuse_overlap(written, inputs):
    """書くファイル [(名前, パス)] が、入力 [(名前, パス)] かほかの書くファイルと同じファイルなら、何も書く前に止める。
    綴り・大文字小文字・短い名前・リンク（ハードリンクも）が違っても、同じファイルなら同じ。"""
    def same(a, b):
        try:
            return same_file(a) == same_file(b) or os.path.samefile(a, b)
        except OSError:            # まだ無いファイル
            return False

    for index, (name, path) in enumerate(written):
        for other, source in [*inputs, *written[:index]]:
            if same(path, source):
                raise PipelineError(f"{name}（{path}）が{other}と同じファイルになります。別の名前か場所を指定してください")


def write(run, name, frames, size, fps, crf, n_frames, audio=None, output=None):
    path = run.dir / f"{name}.mp4"
    if output is not None:
        path = output.target(path)
    from . import (
        render,  # 書き出しは fx.render.write_video の 1 か所を通す（出力の金型のテストが、ここでコマと引数を集める）
    )
    result = render.write_video(path, frames, size, fps, crf, n_frames, audio, run.log_path, **({} if output is None else {"output": output}))
    if output is not None and output.name == "exr":
        listed, checks = _sequence(path, size, n_frames)
        item = {"path": listed.name, "folder": path.name, "sha256": sha256(listed)}
    else:
        checks = probe.check_video(path, width=size[0], height=size[1], fps=fps, frames=n_frames, audio=audio is not None,
                                   audio_s=n_frames / fps if audio else None, bt709=output is None, color=encode_formats.expected(output))
        item = {"path": path.name, "sha256": sha256(path)}
    item.update(frames=checks["frames"], technical_pass=checks["pass"], checks=checks, render_seconds=result["seconds"])
    if output is not None:
        item["encoding"] = output.record()
    return item, path


def _sequence(folder, size, n_frames):
    """exr の連番の一覧を隣に書き、枚数・番号・寸法を確かめる。"""
    files = sorted(folder.iterdir())
    failures = []
    if [p.name for p in files] != [f"{i:06d}.exr" for i in range(1, n_frames + 1)]:
        failures.append(f"連番の枚数か番号が違います: {len(files)} 枚（期待 {n_frames} 枚）")
    video = None
    for path in files[:1] + files[-1:]:
        try:
            video = probe.inspect(path)["video"]
        except PipelineError as error:
            failures.append(str(error)[:400])
            continue
        if (video["width"], video["height"]) != tuple(size):
            failures.append(f"寸法が違います: {path.name} {video['width']}x{video['height']}（期待 {size[0]}x{size[1]}）")
    listed = folder.with_name(f"{folder.name}.frames.json")
    listed.write_text(json.dumps({"schema_version": LIST_SCHEMA, "folder": folder.name, "color": "linear-bt709",
                                  "files": [{"name": p.name, "sha256": sha256(p)} for p in files]}, indent=1) + "\n", encoding="utf-8")
    return listed, {"pass": not failures, "failures": failures, "decode_ok": not failures, "frames": len(files), "video": video, "audio": None}


def sequence_intact(run_dir, item):
    """item が連番のフォルダなら、一覧にあるコマがすべて同じ中身で残っているか（動画なら True）。"""
    if "folder" not in item:
        return True
    record = json.loads((run_dir / item["path"]).read_text(encoding="utf-8"))
    folder = run_dir / record["folder"]
    return all((folder / f["name"]).is_file() and sha256(folder / f["name"]) == f["sha256"] for f in record["files"])
