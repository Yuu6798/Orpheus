"""Video cut backgrounds and automatic protection estimates for mv fx draft."""
import json
import subprocess
import wave

import numpy as np
import pytest
from PIL import Image, ImageFont

pytest.importorskip("cv2")

from mv_pipeline import encode, media
from mv_pipeline.fx import draft
from mv_pipeline.io import PipelineError, atomic_json, sha256


def _write_audio(path, rate=48_000, channels=2, seconds=2):
    samples = (np.sin(np.arange(rate * seconds) * (2 * np.pi * 308 / rate)) * 4_000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.repeat(samples, channels).tobytes())


def _video(path, frames, size=(144, 96), fps=10):
    encode.write_video(path, iter(frames), size, fps, 18, len(frames))


def _color_frames(count, color):
    frames = []
    for i in range(count):
        frame = np.zeros((96, 144, 3), np.uint8)
        frame[:] = color
        frame[10:20, 10 + i] = (255, 255, 255)
        frames.append(frame)
    return frames


def _skin_frames(count):
    frames = []
    yy, xx = np.ogrid[:96, :144]
    mask = ((yy - 40) / 22) ** 2 + ((xx - 72) / 18) ** 2 <= 1
    for i in range(count):
        frame = np.full((96, 144, 3), (18, 22, 36), np.uint8)
        frame[mask] = (210, 160, 130)
        frame[8:12, 8 + i] = (255, 255, 0)
        frames.append(frame)
    return frames


@pytest.fixture
def video_material(tmp_path):
    material = tmp_path / "material"
    clips = material / "clips"
    clips.mkdir(parents=True)
    _video(clips / "singer.mp4", _color_frames(20, (40, 80, 120)))
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "shot", "image": "clips/singer.mp4", "start_s": 0, "move": "hold", "in": "cut"}]}
    lyrics = {"lines": [{"id": "line", "text": "Draft", "start_s": 0.15, "end_s": 1.4, "section": "chorus"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", lyrics)
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    return material, tmp_path / "out", font


def test_video_background_sheet_review_and_hash(video_material):
    material, out, font = video_material
    sheet = draft.render(material, out, font=font, sheet_only=True)
    assert sheet["encoded"] is False and sheet["frames"] == 20
    plan = draft.prepare(material, font=font)
    assert plan.cuts[0].kind == "video" and plan.cuts[0].source_frames == 20
    frames = list(draft._frame_stream(plan, None, {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None}}, False))
    assert len(frames) == 20
    assert not np.array_equal(frames[0], frames[8])
    rendered = draft.render(material, out.with_name("video"), font=font, review=True)
    assert rendered["technical_pass"] and rendered["verification"]["decode_ok"]
    assert rendered["human_review"] == "pending"
    evidence = json.loads((out.with_name("video") / draft.EVIDENCE).read_text(encoding="utf-8"))
    assert evidence["cuts"][0]["kind"] == "video"
    assert evidence["inputs"][str((material / "clips/singer.mp4").resolve())] == sha256(material / "clips/singer.mp4")
    assert (out.with_name("video") / "draft.mp4").is_file()


def test_still_image_draft_behavior_is_unchanged(tmp_path):
    material = tmp_path / "material"
    images = material / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (150, 100), (145, 25, 25)).save(images / "red.png")
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "first", "image": "images/red.png", "start_s": 0, "move": "hold", "in": "cut"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "Draft", "start_s": 0.15, "end_s": 1.4}]})
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    plan = draft.prepare(material, font=font)
    assert plan.cuts[0].kind == "image"
    frames = list(draft._frame_stream(plan, None, {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None}}, False))
    assert len(frames) == 20
    assert np.array_equal(frames[0][0, 0], frames[5][0, 0])


def test_auto_place_estimates_source_avoid_and_selects_a_side(tmp_path):
    material = tmp_path / "material"
    images = material / "images"
    images.mkdir(parents=True)
    yy, xx = np.ogrid[:96, :144]
    plate = np.full((96, 144, 3), (18, 22, 36), np.uint8)
    plate[((yy - 48) / 28) ** 2 + ((xx - 72) / 22) ** 2 <= 1] = (210, 160, 130)
    Image.fromarray(plate).save(images / "singer.png")
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "shot", "image": "images/singer.png", "start_s": 0, "move": "hold", "in": "cut"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json",
                {"lines": [{"id": "line", "text": "Draft", "start_s": 0.2, "end_s": 1.5, "section": "chorus"}]})
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    out = tmp_path / "auto"
    result = draft.render(material, out, font=font, auto_place=True, sheet_only=True, caption_rescue="fit-panel")
    report = json.loads((out / "placement.json").read_text("utf-8"))
    layout = json.loads((out / "auto-layout.json").read_text("utf-8"))
    assert report["estimated_source_avoid"]["shot"]["kind"] == "automatic_estimate"
    assert report["estimated_source_avoid"]["shot"]["confirmed"] is False
    assert report["estimated_source_avoid"]["shot"]["boxes"]
    assert layout["source_avoid"]["shot"]
    assert result["auto_placement"]["estimated_cuts"] == ["shot"]
    assert result["auto_placement"]["review"] == 0
    assert result["auto_placement"]["selected"] == 1
    assert report["lines"][0]["reason"] != "missing_geometry"


def test_saved_layout_retains_only_unchanged_estimates(video_material, tmp_path):
    material, out, font = video_material
    _video(material / "clips/singer.mp4", _skin_frames(20))
    draft.render(material, out, font=font, auto_place=True, sheet_only=True)
    layout = json.loads((out / "auto-layout.json").read_text("utf-8"))

    # A standalone copy must work without placement.json or the original filename.
    saved = tmp_path / "saved.json"
    atomic_json(saved, layout)
    video = draft.render(material, tmp_path / "reuse", font=font, layout=saved, review=True)
    evidence = json.loads((tmp_path / "reuse" / draft.EVIDENCE).read_text("utf-8"))
    assert evidence["cuts"][0]["source_avoid_origin"] == "automatic_estimate"
    estimate = layout["estimated_source_avoid"]["shot"]
    assert estimate["confirmed"] is False and estimate["kind"] == "automatic_estimate"
    assert estimate["boxes"] == layout["source_avoid"]["shot"]
    assert evidence["cuts"][0]["estimated_source_avoid"] == estimate
    assert video["warnings"] == evidence["warnings"]
    assert sum("人の確認前" in w for w in video["warnings"]) == 1
    assert video["technical_pass"] and video["human_review"] == "pending"

    # New manual boxes must survive a second automatic pass alongside estimates.
    manual = [0.01, 0.02, 0.05, 0.06]
    layout["source_avoid"]["shot"].append(manual)
    atomic_json(saved, layout)
    again = tmp_path / "again"
    draft.render(material, again, font=font, layout=saved, sheet_only=True, auto_place=True)
    second = json.loads((again / "auto-layout.json").read_text("utf-8"))
    assert second["source_avoid"] == layout["source_avoid"]
    assert second["estimated_source_avoid"] == layout["estimated_source_avoid"]
    assert draft.prepare(material, font=font, layout=saved).cuts[0].source_avoid_origin == "mixed"

    # Replacing all estimated coordinates must not mislabel the editor's own box.
    layout["source_avoid"]["shot"] = [manual]
    atomic_json(saved, layout)
    assert draft.prepare(material, font=font, layout=saved).cuts[0].source_avoid_origin == "input"
    edited = draft.render(material, tmp_path / "edited", font=font, layout=saved, sheet_only=True)
    assert not any("人の確認前" in w for w in edited["warnings"])

    estimate["confirmed"] = True
    atomic_json(saved, layout)
    with pytest.raises(PipelineError, match="estimated_source_avoid"):
        draft.prepare(material, font=font, layout=saved)


def test_estimate_warning_stays_with_its_layout_candidate(video_material, tmp_path):
    material, out, font = video_material
    box = [0.25, 0.2, 0.75, 0.7]
    saved = tmp_path / "saved.json"
    atomic_json(saved, {
        "source_avoid": {"shot": [box]},
        "estimated_source_avoid": {"shot": {"kind": "automatic_estimate", "confirmed": False, "boxes": [box]}},
    })
    preview = draft.render(material, out, font=font, sheet_only=True, compare_layouts=[saved, "flow"])
    assert [any("人の確認前" in w for w in c["warnings"]) for c in preview["candidates"]] == [True, False]


def test_auto_place_video_estimates_and_keeps_manual_boxes(tmp_path):
    material = tmp_path / "material"
    clips = material / "clips"
    clips.mkdir(parents=True)
    _video(clips / "singer.mp4", _skin_frames(20))
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "shot", "image": "clips/singer.mp4", "start_s": 0, "move": "hold", "in": "cut"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json",
                {"lines": [{"id": "line", "text": "Draft", "start_s": 0.2, "end_s": 1.5, "section": "chorus"}]})
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    out = tmp_path / "auto-video"
    result = draft.render(material, out, font=font, auto_place=True, sheet_only=True, caption_rescue="fit-panel")
    report = json.loads((out / "placement.json").read_text("utf-8"))
    assert report["estimated_source_avoid"]["shot"]["confirmed"] is False
    assert result["auto_placement"]["selected"] == 1

    layout = tmp_path / "manual.json"
    atomic_json(layout, {"source_avoid": {"shot": [[0.3, 0.2, 0.7, 0.8]]}})
    manual = draft.render(material, tmp_path / "manual-out", font=font, auto_place=True, sheet_only=True, layout=layout)
    manual_report = json.loads((tmp_path / "manual-out" / "placement.json").read_text("utf-8"))
    assert "estimated_source_avoid" not in manual_report
    assert manual["auto_placement"].get("estimated_cuts") in (None, [])


def test_held_video_frames_reuse_the_last_decoded_plate(video_material, monkeypatch):
    from mv_pipeline.fx import draft_media

    material, _, font = video_material
    plan = draft.prepare(material, font=font)
    opens = []
    original = draft_media._VideoCursor._open

    def count(self, start):
        opens.append(start)
        return original(self, start)

    monkeypatch.setattr(draft_media._VideoCursor, "_open", count)
    cursor = draft_media._VideoCursor(plan.cuts[0].image, plan.cuts[0].source_size, plan.cuts[0].matrix, 20)
    try:
        first = cursor.get(19)
        again = cursor.get(19)
        assert np.array_equal(first, again)
        assert opens == [19]
    finally:
        cursor.close()


def test_streaming_releases_finished_cut_media(tmp_path, monkeypatch):
    from mv_pipeline.fx.draft_media import MediaBank

    material = tmp_path / "material"
    images = material / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (150, 100), (145, 25, 25)).save(images / "red.png")
    Image.new("RGB", (150, 100), (25, 25, 145)).save(images / "blue.png")
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "first", "image": "images/red.png", "start_s": 0, "move": "hold", "in": "cut"},
                     {"id": "second", "image": "images/blue.png", "start_s": 1, "move": "hold", "in": "cut"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "Draft", "start_s": 0.15, "end_s": 1.4}]})
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    plan = draft.prepare(material, font=font)
    seen = []
    original = MediaBank.retain

    def record(self, paths):
        seen.append({path.name for path in paths})
        return original(self, paths)

    monkeypatch.setattr(MediaBank, "retain", record)
    drawn = {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None}}
    frames = list(draft._frame_stream(plan, None, drawn, False))
    assert len(frames) == 20
    assert seen[0] == {"red.png"}
    assert seen[-1] == {"blue.png"}
    assert {"red.png", "blue.png"} not in seen


def test_auto_place_releases_finished_cut_media(video_material, monkeypatch):
    from mv_pipeline.fx import draft_placement
    from mv_pipeline.fx.draft_media import MediaBank

    material, _, font = video_material
    Image.new("RGB", (144, 96), (18, 22, 36)).save(material / "still.png")
    cuts = json.loads((material / "cuts.json").read_text())
    cuts["cuts"] = [
        {"id": "first", "image": "clips/singer.mp4", "start_s": 0},
        {"id": "middle", "image": "still.png", "start_s": 0.5},
        {"id": "last", "image": "clips/singer.mp4", "start_s": 1},
    ]
    atomic_json(material / "cuts.json", cuts)
    plan = draft.prepare(material, font=font)
    seen = set()
    original = MediaBank.frame

    def check_cache(self, cut, index):
        frame = original(self, cut, index)
        assert set(self.stills) | set(self.videos) == {cut.image}
        seen.add(cut.id)
        return frame

    monkeypatch.setattr(MediaBank, "frame", check_cache)
    draft_placement._estimate_missing(plan)
    assert seen == {"first", "middle", "last"}


@pytest.mark.parametrize("angle", [90, 270])
def test_video_background_uses_displayed_pixels(video_material, angle):
    from mv_pipeline.fx import probe

    material, out, font = video_material
    plain = material / "clips/singer.mp4"
    rotated = material / "clips/upright.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-display_rotation", str(angle), "-i", str(plain),
                    "-c", "copy", str(rotated)], check=True)
    cuts = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    cuts["size"] = [96, 144]
    cuts["cuts"][0]["image"] = "clips/upright.mp4"
    atomic_json(material / "cuts.json", cuts)
    plan = draft.prepare(material, font=font)
    assert probe.inspect(rotated)["video"]["width"] == 144  # Header dimensions remain available.
    assert plan.cuts[0].source_size == (96, 144)
    plate = draft._plate(plan.cuts[0], plan.inputs[rotated])
    assert plate.shape == (144, 96, 3)
    # The white mark on the left of the top edge rotates with the pixels.
    y, x = np.where(plate.min(axis=2) > 200)
    assert len(y) > 0
    assert (y.mean() > 120 and x.mean() < 25) if angle == 90 else (y.mean() < 25 and x.mean() > 70)
    result = draft.render(material, out, font=font, review=True)
    assert result["technical_pass"] and result["size"] == [96, 144]


def test_video_fps_allows_probe_rounding_but_not_a_different_clock(video_material):
    material, out, font = video_material
    rate = 24000 / 1001
    _video(material / "clips/singer.mp4", _color_frames(48, (40, 80, 120)), fps=rate)
    cuts = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    cuts.update(fps=rate, frames=48)
    atomic_json(material / "cuts.json", cuts)
    result = draft.render(material, out, font=font)
    assert result["technical_pass"] and result["frames"] == 48
    assert result["fps"] == rate

    cuts["fps"] = 24
    atomic_json(material / "cuts.json", cuts)
    with pytest.raises(PipelineError, match="fps"):
        draft.prepare(material, font=font)


def test_video_fps_mismatch_is_rejected(video_material):
    material, _, font = video_material
    cuts = json.loads((material / "cuts.json").read_text())
    cuts["fps"] = 12
    cuts["frames"] = 24
    atomic_json(material / "cuts.json", cuts)
    with pytest.raises(PipelineError, match="fps"):
        draft.prepare(material, font=font)
