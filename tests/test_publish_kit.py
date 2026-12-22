"""公開用の一式（`mv deliver kit`）: 公開先の決まりとの照合・同梱物・作った後の変更の検出。送信はしない。"""
import json
import os
import subprocess
import sys

import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import publish, publish_kit
from mv_pipeline.ffmpeg_runtime import resolve_ffmpeg
from mv_pipeline.io import PipelineError, run_captured, sha256

META = {"schema_version": "publish-kit/0.1", "platform": "youtube-shorts", "title": "題名", "description": "曲: Someone\n",
        "tags": ["歌", "music video"], "category_id": "10", "language": "ja", "made_for_kids": False, "synthetic_media": False,
        "credits": [{"name": "Someone", "license": "CC BY 4.0"}]}


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kit")
    for name, size in (("tall.mp4", "90x160"), ("wide.mp4", "160x90")):
        done = run_captured([resolve_ffmpeg()["path"], "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=10:d=2", "-f", "lavfi",
                             "-i", "sine=d=2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-movflags", "+faststart",
                             str(folder / name)])
        assert done.returncode == 0, done.stderr
    return folder


def _meta(tmp_path, **changes):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({k: v for k, v in {**META, **changes}.items() if v is not None}, ensure_ascii=False), encoding="utf-8")
    return path


def _captions(tmp_path, end="00:00:01,900"):
    path = tmp_path / "ja.srt"
    path.write_text(f"1\n00:00:00,500 --> {end}\n歌詞\n", encoding="utf-8")
    return path


def test_kit_through_the_cli_then_changed_files_are_found(movie, tmp_path):
    Image.new("RGB", (64, 36), (9, 9, 9)).save(tmp_path / "thumb.PNG")
    out = tmp_path / "kit"
    args = ["deliver", "kit", movie / "tall.mp4", "--meta", _meta(tmp_path), "--out", out, "--thumbnail", tmp_path / "thumb.PNG",
            "--captions", _captions(tmp_path)]
    code, shown, _ = run_cli(*args)
    assert code == 0 and shown["sent"] is False
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == {
        "video.mp4", "thumbnail.png", "captions/ja.srt", "description.txt", "youtube.json", "SHA256SUMS.txt", "kit.json"}
    assert sha256(out / "video.mp4") == sha256(movie / "tall.mp4")
    body = json.loads((out / "youtube.json").read_text(encoding="utf-8"))
    assert body["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False}
    result = publish_kit.check(out)
    assert result["confirm"] == [] and result["sent"] is False
    assert run_cli("deliver", "kit-check", out)[0] == 0
    with pytest.raises(PipelineError, match="--force"):
        publish_kit.build(movie / "tall.mp4", _meta(tmp_path), out)
    for change in ("description.txt", "stray.txt", "SHA256SUMS.txt"):
        old = (out / change).read_bytes() if (out / change).exists() else None
        (out / change).write_text("changed", encoding="utf-8")
        with pytest.raises(PipelineError, match=change):
            publish_kit.check(out)
        (out / change).unlink() if old is None else (out / change).write_bytes(old)
    assert run_cli(*args, "--force")[0] == 0


@pytest.mark.parametrize("movie_name, changes, end, found", [
    ("wide.mp4", {}, None, "shorts.shape"),
    ("tall.mp4", {"title": "あ" * 101}, None, "title.length"),
    ("tall.mp4", {"description": "a < b"}, None, "description.characters"),
    ("tall.mp4", {"tags": ["ab cd"] * 63}, None, "tags.length"),          # 63 × 7 + 62 = 503 字
    ("tall.mp4", {"publish_at": "2099-01-01T00:00:00"}, None, "publish_at"),
    ("tall.mp4", {"publish_at": "2099-01-01T00:00:00+09:00", "privacy": "public"}, None, "publish_at"),
    ("tall.mp4", {}, "00:00:09,000", "captions.ja.srt"),
    ("tall.mp4", {}, "later", "captions.ja.srt"),
    ("tall.mp4", {"platform": "other", "limits": {"max_seconds": 1}}, None, "video.seconds"),
])
def test_problems_stop_before_anything_is_written(movie, tmp_path, movie_name, changes, end, found):
    captions = [_captions(tmp_path, end)] if end else []
    with pytest.raises(PipelineError, match=found.replace(".", r"\.")):
        publish_kit.build(movie / movie_name, _meta(tmp_path, **changes), tmp_path / "kit", captions=captions)
    assert not (tmp_path / "kit").exists()


def test_tags_at_the_limit_and_unanswered_questions(movie, tmp_path):
    tags = ["ab cd"] * 62 + ["abcd"]                                      # 62 × 7 + 4 + 62 = 500 字
    result = publish_kit.build(movie / "tall.mp4", _meta(tmp_path, platform="youtube", tags=tags, made_for_kids=None, synthetic_media=None,
                                                         credits=None), tmp_path / "kit")
    assert {row.split(":")[0] for row in result["confirm"]} == {"shorts.shape", "made_for_kids", "synthetic_media", "credits", "thumbnail"}


def test_input_folder_and_unknown_fields_are_refused(movie, tmp_path):
    with pytest.raises(PipelineError, match="別のフォルダ"):
        publish_kit.build(movie / "tall.mp4", _meta(tmp_path), movie)
    with pytest.raises(PipelineError, match="made_for_kid"):
        publish_kit.build(movie / "tall.mp4", _meta(tmp_path, made_for_kid=True), tmp_path / "kit")


KILLED = """
import os, sys
from pathlib import Path
from mv_pipeline import publish, publish_kit
stop, real, count = int(sys.argv[1]), os.replace, 0
def replace(a, b):
    global count
    if Path(b).name != "journal.json" and Path(b).parent.name != "new":
        if count == stop:
            os._exit(9)
        count += 1
    real(a, b)
if stop < 0:
    publish_kit._sums = lambda files: os._exit(9)          # 書き終える前（控えも記録も無い）
publish.os.replace = replace
publish_kit.build(sys.argv[2], sys.argv[3], sys.argv[4], force=True)
"""


@pytest.mark.parametrize("stop", [-1, 0, 2])
@pytest.mark.parametrize("existing", [True, False])
def test_a_kit_interrupted_by_a_kill_is_made_again(movie, tmp_path, stop, existing):
    """途中で落ちた作成の作業フォルダーを「別のファイル」と間違えず、前の一式へ戻してから作り直す。"""
    out, meta = tmp_path / "kit", _meta(tmp_path)
    if existing:
        publish_kit.build(movie / "tall.mp4", meta, out)
    before = {p.name: sha256(p) for p in out.glob("*")}
    meta = _meta(tmp_path, title="別の題名", description="別の説明")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    assert subprocess.run([sys.executable, "-c", KILLED, str(stop), str(movie / "tall.mp4"), str(meta), str(out)], env=env).returncode == 9
    assert list(out.glob(".publish-kit-*"))
    if existing:                                                       # 作り直しを断るときも、前の一式には戻っている
        with pytest.raises(PipelineError, match="--force"):
            publish_kit.build(movie / "tall.mp4", meta, out)
        assert {p.name: sha256(p) for p in out.glob("*")} == before and publish_kit.check(out)
    publish_kit.build(movie / "tall.mp4", meta, out, force=existing)
    assert publish_kit.check(out) and (out / "description.txt").read_text(encoding="utf-8") == "別の説明"


def test_a_running_kit_and_kept_backups_are_not_removed(movie, tmp_path):
    out, meta = tmp_path / "kit", _meta(tmp_path)
    with publish.stage_outputs([out / "x"], prefix=publish_kit.STAGING, root=out) as new:
        with pytest.raises(PipelineError, match="書き出し中"):
            publish_kit.build(movie / "tall.mp4", meta, out)
        (new / "x").write_text("x")
    (out / "x").unlink()
    kept = out / f"{publish_kit.STAGING}old"
    kept.mkdir()
    (kept / "journal.skipped.json").write_text("{}")
    with pytest.raises(PipelineError, match="前の版"):
        publish_kit.build(movie / "tall.mp4", meta, out, force=True)
    assert kept.is_dir()
