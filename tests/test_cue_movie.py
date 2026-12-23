"""Cues from the browser go straight to one checked, unreviewed movie."""

import json
import wave
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline import cli, cue_movie
from mv_pipeline.cli_commands.cue_movie import cue_movie_command
from mv_pipeline.fx import probe
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256
from orpheus_catalog.capability_catalog import build_catalog, search_catalog

VOICE = {"mora": [["a", .05, .4], ["mi", .4, .8]]}
WORDS = {"text": "Hi", "glyphs": [.05, .45], "end": .9, "x": 54, "y": 48, "size": 30}


def inputs(folder, rows, count=8000):
    cue = folder / "cues.edited.json"
    atomic_json(cue, rows)
    base = folder / "face.png"
    Image.new("RGB", (192, 108), "#253041").save(base)
    sound = folder / "phrase.wav"
    with wave.open(str(sound), "wb") as track:
        track.setparams((1, 2, 8000, 0, "NONE", ""))
        track.writeframes(bytes(2 * count))
    return cue, base, sound


def arguments(folder, rows, *options, count=8000):
    cue, base, _ = inputs(folder, rows, count=count)
    return cli.parser().parse_args(["cue-movie", str(cue), "--base", str(base), "--fps", "12",
                                    "--out", str(folder / "result"), *map(str, options)])


def test_cli_includes_voice_and_glyphs_without_storing_any_frames(tmp_path, capsys):
    out = tmp_path / "発音 & 文字"
    rows = [VOICE, WORDS]
    cue, base, sound = inputs(tmp_path, rows, count=8001)
    args = ["--response-json", "cue-movie", str(cue), "--base", str(base), "--audio", str(sound),
            "--mouth", "142", "58", "26", "--quiet", "--out", str(out)]
    assert cli.main(args) == 0
    response = capsys.readouterr()
    assert not response.err
    result = json.loads(response.out)["result"]
    assert read_json(out / "result.json") == result
    assert (result["fps"], result["frames"], result["audio_seconds"]) == (24, 25, 8001 / 8000)
    assert (result["rows"], result["mora"], result["glyphs"]) == (2, 2, 2)
    assert result["audio"] and result["technical_pass"] and not result["accepted"]
    assert result["review"] == "unreviewed"
    assert {p.name for p in out.iterdir()} == {"preview.mp4", "result.json", "cues.json"}
    assert read_json(out / "cues.json") == read_json(cue) == rows
    video = Path(result["video"])
    assert video == out / "preview.mp4"
    assert result["sha256"] == sha256(video)
    assert probe.inspect(video)["audio"]
    assert cli.main(args) != 0
    assert sha256(video) == result["sha256"]


def test_video_base_and_moving_mouth_without_inheriting_sound(tmp_path):
    first = arguments(tmp_path, [WORDS], "--audio", tmp_path / "phrase.wav")
    original = cue_movie_command(first)
    assert original["glyphs"] == 2 and original["mora"] == 0
    track = tmp_path / "movement.json"
    atomic_json(track, {"size": [192, 108], "fps": 12, "keys": [[0, 91, 70, 15, 4], [11, 140, 85, 26, -6]]})
    second = arguments(tmp_path, [VOICE], "--mouth-track", track, "--silent")
    second.base = Path(original["video"])
    second.fps = None
    second.out = tmp_path / "second"
    copy = cue_movie_command(second)
    assert copy["mora"] == 2 and copy["glyphs"] == 0 and copy["mouth_track"]
    assert copy["frames"] == 12 and copy["fps"] == 12
    assert copy["technical_pass"] and not copy["audio"] and not probe.inspect(copy["video"])["audio"]
    assert sha256(second.base) == original["sha256"]
    second.out = tmp_path / "other"
    second.frames = 13
    with pytest.raises(PipelineError, match="コマ数"):
        cue_movie_command(second)
    assert not second.out.exists()


def test_same_images_as_lipsync_lyric_motion_and_overlay(tmp_path, capsys):
    """Both layers overlap. Check the independent alpha blends and final H.264 bytes."""
    pytest.importorskip("cv2")
    cue, base, _ = inputs(tmp_path, [{**VOICE, **WORDS}])
    voice, words = tmp_path / "song", tmp_path / "letters"
    timing = [str(cue), "--fps", "12", "--frames", "12"]
    assert cli.main(["lipsync", *timing, "--out", str(voice), "--mouth", "192", "108", "64", "48", "28"]) == 0
    assert cli.main(["lyric-motion", *timing, "--out", str(words), "--size", "192", "108"]) == 0
    assert cli.main(["overlay", "--base", str(base), "--layer", str(voice / "mouth"), "--layer", str(words),
                     "--fps", "12", "--out", str(tmp_path / "old")]) == 0
    old, = (tmp_path / "old").glob("*/overlay.mp4")
    args = cli.parser().parse_args(["cue-movie", *timing, "--base", str(base), "--mouth", "64", "48", "28",
                                    "--out", str(tmp_path / "direct"), "--silent"])
    assert cue_movie_command(args)["sha256"] == sha256(old)


@pytest.mark.parametrize(("rows", "options", "message"), [
    ([VOICE], [], "口の位置"), ([WORDS], ["--mouth", 20, 2, 8], "発音のない"),
    ([VOICE], ["--mouth", 192, 4, 6], "中点"), ([VOICE], ["--mouth", 0, 0, 1], "幅"),
    ([VOICE], ["--mouth", 0, 0, 8, "--strength", "nan"], "強さ"),
    ([WORDS], ["--fps", "nan"], "コマ数"), ([WORDS], ["--fps", 241], "コマ数"),
    ([WORDS], ["--frames", 10], "終わり"), ([WORDS], ["--frames", 0], "コマ数"),
    ([{"text": "a", "start": .1, "end": .4}], [], "cues.edited.json"),
    ([{"mora": [["a", 0, .7], ["n", .6, 1]]}], [], "mora"),
    ([dict(WORDS, x=990)], [], "描画範囲"),
])
def test_invalid_input_is_never_published(tmp_path, rows, options, message):
    args = arguments(tmp_path, rows, "--silent", *options)
    with pytest.raises((PipelineError, ValueError), match=message):
        cue_movie_command(args)
    assert not args.out.exists()
    assert not list(tmp_path.glob(".render-*"))


@pytest.mark.parametrize("kind", ["short", "long", "damaged", "late", "odd", "transparent", "track"])
def test_mismatched_media_fails_before_encoding(tmp_path, kind, monkeypatch):
    args = arguments(tmp_path, [{**WORDS, **VOICE}], "--mouth", 10, 10, 8, "--audio", tmp_path / "phrase.wav")
    if kind == "damaged":
        args.audio.write_bytes(args.audio.read_bytes()[:-2])
    elif kind == "odd":
        Image.new("RGB", (81, 100)).save(args.base)
    elif kind == "transparent":
        Image.new("RGBA", (192, 108), (240, 160, 90, 0)).save(args.base)
    elif kind == "late":
        atomic_json(args.timing, [{**WORDS, "mora": [["a", 0, 1.01]]}])
    elif kind == "track":
        args.mouth = None
        args.mouth_track = tmp_path / "track.json"
        atomic_json(args.mouth_track, {"size": [96, 54], "fps": 12, "keys": [[0, 30, 12, 8, 0], [11, 42, 30, 8, 0]]})
    else:
        args.frames = 11 if kind == "short" else 13
    monkeypatch.setattr(cue_movie.encode, "write_video", lambda *a, **kw: pytest.fail("started encoding"))
    with pytest.raises(PipelineError):
        cue_movie_command(args)
    assert not args.out.exists()


def test_cancellation_midway_can_retry_in_same_folder(tmp_path):
    args = arguments(tmp_path, [WORDS], "--silent")

    def cancel(message):
        if message.startswith("[cue movie] 4/"):
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        cue_movie_command(args, progress=cancel)
    assert not args.out.exists() and not list(tmp_path.glob(".render-*"))
    assert cue_movie_command(args)["frames"] == 11


def test_one_frame_audio_overhang_holds_last_video_frame(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline import encode

    cue, _, sound = inputs(tmp_path, [WORDS], count=8000)
    frames = [np_frame(i) for i in range(12)]
    video = tmp_path / "base.mp4"
    encode.write_video(video, iter(frames), (192, 108), 12, 18, 12)
    # 12 frames at 12 fps = 1.0 s. Add just under one extra frame of audio.
    with wave.open(str(sound), "wb") as track:
        track.setparams((1, 2, 8000, 0, "NONE", ""))
        track.writeframes(bytes(2 * 8600))
    args = cli.parser().parse_args(["cue-movie", str(cue), "--base", str(video), "--audio", str(sound),
                                    "--out", str(tmp_path / "held"), "--quiet"])
    result = cue_movie_command(args)
    assert result["frames"] == 13
    assert result["length_adjust"]["held_frames"] == 1
    assert result["length_adjust"]["video_frames"] == 12
    assert result["length_adjust"]["tolerance_frames"] == 1
    assert result["length_adjust"]["method"] == "hold_last_frame"
    assert result["technical_pass"] and not result["accepted"]
    info = probe.inspect(result["video"])
    assert info["video"]["fps"] == 12


def test_two_frame_mismatch_still_fails(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from mv_pipeline import encode

    cue, _, sound = inputs(tmp_path, [WORDS], count=8000)
    video = tmp_path / "base.mp4"
    encode.write_video(video, iter(np_frame(i) for i in range(12)), (192, 108), 12, 18, 12)
    with wave.open(str(sound), "wb") as track:
        track.setparams((1, 2, 8000, 0, "NONE", ""))
        track.writeframes(bytes(2 * 9800))
    args = cli.parser().parse_args(["cue-movie", str(cue), "--base", str(video), "--audio", str(sound),
                                    "--out", str(tmp_path / "bad"), "--quiet"])
    monkeypatch.setattr(cue_movie.encode, "write_video", lambda *a, **kw: pytest.fail("started encoding"))
    with pytest.raises(PipelineError, match="音源"):
        cue_movie_command(args)
    assert not args.out.exists()


def np_frame(index):
    import numpy as np
    frame = np.zeros((108, 192, 3), np.uint8)
    frame[:] = (20 + index, 40, 80)
    return frame


def test_cue_movie_in_catalog():
    catalog = build_catalog(runtime=False)
    item = search_catalog(catalog, "編集した台本からMP4", limit=1)["results"][0]["item"]
    assert item["id"] == "mv.cue-movie" and item["maturity"] == "verified"
    assert item["requires"]["tools"] == ["ffmpeg"]


def _captured(monkeypatch):
    """圧縮の前のコマと音の指定を残し、書き出しはそのまま行う。"""
    import numpy as np
    calls = []
    original = cue_movie.encode.write_video

    def write(out, frames, *args, **kwargs):
        kept = [np.array(frame) for frame in frames]
        calls.append((kept, args[4]))
        return original(out, iter(kept), *args, **kwargs)

    monkeypatch.setattr(cue_movie.encode, "write_video", write)
    return calls


@pytest.mark.parametrize("moving", [False, True])
def test_range_has_the_same_frames_as_the_full_movie(tmp_path, monkeypatch, moving):
    import numpy as np

    from mv_pipeline import encode
    rows = [VOICE, WORDS]
    base = []
    if moving:
        clip = tmp_path / "base.mp4"
        frames = (np.full((108, 192, 3), 40 + 8 * i, np.uint8) for i in range(12))
        encode.write_video(clip, frames, (192, 108), 12, 12, 12)
        base = ["--base", clip]
    calls = _captured(monkeypatch)
    options = ["--audio", tmp_path / "phrase.wav", "--mouth", 142, 58, 26, "--quiet", *base]
    cue_movie_command(arguments(tmp_path, rows, *options))
    part = cue_movie_command(arguments(tmp_path, rows, *options, "--range", .3, .75, "--out", tmp_path / "part"))
    (full, _), (some, sound) = calls
    assert part["range"] == {"first_frame": 3, "start_s": .25, "seconds": .5, "total_frames": 12}
    assert len(full) == 12 and len(some) == part["frames"] == 6 and part["technical_pass"]
    assert all(np.array_equal(a, b) for a, b in zip(full[3:9], some, strict=True))
    assert len({f.tobytes() for f in some}) > 1
    assert (sound["start"], sound["length"], sound["duration"]) == (.25, .5, .5)


@pytest.mark.parametrize("bounds", [(2, 3), (.5, .5), (-1, .2), (float("nan"), 1)])
def test_range_outside_the_movie_is_refused(tmp_path, bounds):
    args = arguments(tmp_path, [WORDS], "--silent", "--quiet")
    args.range = bounds
    with pytest.raises(PipelineError, match="range"):
        cue_movie_command(args)
    assert not (tmp_path / "result").exists()


def test_prepare_base_turns_a_rotated_odd_photo_without_touching_it(tmp_path):
    args = arguments(tmp_path, [VOICE], "--silent", "--quiet", "--mouth", 50, 90, 26, "--prepare-base")
    photo = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[274] = 6                                  # 右へ 90 度回して見る写真
    image = Image.new("RGB", (193, 109), "#253041")
    image.paste("#ff0000", (0, 0, 40, 109))        # 記録上の左端。正しい向きでは上端に来る
    image.save(photo, exif=exif, quality=95)
    before = sha256(photo)
    args.base = photo
    result = cue_movie_command(args)
    assert result["size"] == [108, 192] and sha256(photo) == before
    assert result["base_adjust"] == {"rotated": True, "cropped": [1, 1], "original_size": [193, 109], "size": [108, 192]}
    with Image.open(tmp_path / "result/base.png") as ready:
        assert ready.getpixel((54, 5))[0] > 200 and ready.getpixel((54, 150))[0] < 80
    args.prepare_base, args.out = False, tmp_path / "strict"
    with pytest.raises(PipelineError, match="偶数"):
        cue_movie_command(args)


def test_prepare_base_does_not_shrink_under_positioned_words(tmp_path, monkeypatch):
    from mv_pipeline import cue_base
    monkeypatch.setattr(cue_base, "LIMIT", 96)
    args = arguments(tmp_path, [WORDS], "--silent", "--quiet", "--prepare-base")
    with pytest.raises(PipelineError, match="台本の文字の位置"):
        cue_movie_command(args)
    args = arguments(tmp_path, [VOICE], "--silent", "--quiet", "--prepare-base", "--mouth", 48, 27, 12)
    result = cue_movie_command(args)
    assert result["size"] == [96, 54] and result["base_adjust"]["scale"] == [.5, .5]


def test_a_video_frame_is_the_requested_one(tmp_path):
    import numpy as np

    from mv_pipeline import cue_base, encode
    clip = tmp_path / "steps.mp4"
    encode.write_video(clip, (np.full((108, 192, 3), 20 + 18 * i, np.uint8) for i in range(12)), (192, 108), 12, 10, 12)
    info = cue_base.video_info(clip)
    assert info["size"] == (192, 108) and info["fps"] == 12 and info["frames"] == 12
    for index in (0, 5, 11):
        assert abs(cue_base.video_frame(clip, index, info).getpixel((90, 50))[1] - (20 + 18 * index)) <= 3


def test_a_turned_video_keeps_its_picture(tmp_path):
    """縦に撮った動画は、記録された寸法と、回転を反映した寸法が違う。画素の数は同じなので、読み違えても失敗しない。"""
    import subprocess

    import numpy as np

    from mv_pipeline import cue_base, encode, media
    left = np.zeros((108, 192, 3), np.uint8)
    left[:, :96] = 220
    encode.write_video(tmp_path / "flat.mp4", (left for _ in range(12)), (192, 108), 12, 10, 12)
    clip = tmp_path / "turned.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-display_rotation", "90", "-i", str(tmp_path / "flat.mp4"), "-c", "copy", str(clip)], check=True)
    info = cue_base.video_info(clip)
    frame = np.asarray(cue_base.video_frame(clip, 5, info)).astype(int)
    assert info["size"] == (108, 192) and abs(frame[10:80].mean() - frame[110:180].mean()) > 200 and frame[10:80].std() < 5
    args = cli.parser().parse_args(["cue-movie", str(inputs(tmp_path, [VOICE])[0]), "--base", str(clip), "--mouth", "90", "90", "8", "--silent",
                                    "--quiet", "--out", str(tmp_path / "result")])
    result = cue_movie_command(args)
    drawn = np.asarray(cue_base.video_frame(result["video"], 5, cue_base.video_info(result["video"]))).astype(int)
    assert result["size"] == [108, 192] and abs(drawn - frame)[:, :70].max() < 12


def test_a_picture_with_too_many_pixels_is_refused_in_words(tmp_path, monkeypatch):
    from mv_pipeline import cue_base
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5000)
    Image.new("RGB", (200, 100)).save(tmp_path / "large.png")
    with pytest.raises(PipelineError, match="画素数"):
        cue_base.upright(tmp_path / "large.png")
