"""`mv fx timeline new`（ショットの spec と始まりの秒から fx-timeline/0.3 を書く）と、静止画から歌詞付きの縦の短い動画を作る
道筋（docs/recipes/stills-shorts.md）。合成の絵と合成の音だけで確かめる（実作品の素材は使わない）。

歌詞の層は Remotion（mv layer render）の代わりに、合成の透過連番で通す（CI には Remotion のブラウザーが無いため）。
ショットの spec は `mv fx quick` で作るので、cv2（fx extra）が要る。
"""
import json
import math
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).parent))
from fx_synth import run_cli  # noqa: E402

from mv_pipeline.fx import sequence_new  # noqa: E402
from mv_pipeline.fx.sequence_spec import load_timeline  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402
from orpheus_catalog import capabilities_cli  # noqa: E402
from orpheus_catalog.capability_catalog import build_catalog, get_item  # noqa: E402
from orpheus_catalog.capability_workflows import WORKFLOWS  # noqa: E402

SIZE, FPS = "180x320", 12
STARTS, DURATION = "0,1.2,2.4", 3.6
FACES = ("0.30,0.40", "0.70,0.35", "0.50,0.30")


def _still(path, face, color):
    image = Image.new("RGB", (640, 360), color)
    draw = ImageDraw.Draw(image)
    for x in range(0, 640, 24):
        draw.line([(x, 0), (x + 80, 360)], fill=tuple(min(255, c + 30) for c in color), width=2)
    fx_, fy = (float(v) for v in face.split(","))
    cx, cy = int(fx_ * 640), int(fy * 360)
    draw.ellipse([cx - 36, cy - 44, cx + 36, cy + 44], fill=(235, 200, 175))
    image.save(path)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """P/images の 3 枚から、P/shots/NN/shot.json を mv fx quick で作ったプロジェクトのフォルダ。"""
    root = tmp_path_factory.mktemp("stills")
    (root / "images").mkdir()
    for number, (face, color) in enumerate(zip(FACES, [(40, 60, 100), (90, 50, 70), (30, 80, 70)]), 1):
        _still(root / "images" / f"still_{number:02d}.png", face, color)
        code, _, err = run_cli("fx", "quick", root / "images" / f"still_{number:02d}.png", root / "shots" / f"{number:02d}",
                               "--size", SIZE, "--fps", FPS, "--seconds", 4, "--focus", face, "--json")
        assert code == 0, err
    return root


def specs(root):
    return [root / "shots" / f"{n:02d}" / "shot.json" for n in (1, 2, 3)]


def new(root, out, *extra):
    return run_cli("fx", "timeline", "new", *specs(root), "--starts", STARTS, "--duration", DURATION, "--out", out, "--json", *extra)


def test_new_writes_a_timeline_that_render_reads(project, tmp_path):
    out = project / "timeline.json"
    code, summary, err = new(project, out, "--first", "black:0.4", "--transition", "xfade:0.3", "--crf", "10", "--force")
    assert code == 0, err
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "fx-timeline/0.3" and raw["duration_s"] == DURATION
    assert raw["output"] == {"width": 180, "height": 320, "fps": FPS, "crf": 10}             # 大きさ・fps は最初の spec から
    assert [s["spec"] for s in raw["shots"]] == ["shots/01/shot.json", "shots/02/shot.json", "shots/03/shot.json"]
    assert [s["start"] for s in raw["shots"]] == [0, 1.2, 2.4]
    assert raw["shots"][0]["transition_in"] == {"type": "black", "duration_s": 0.4}
    assert all(s["transition_in"] == {"type": "xfade", "duration_s": 0.3} for s in raw["shots"][1:])
    assert "audio" not in raw                                                                  # 音は後で deliver join が付ける
    timeline = load_timeline(out)                                                             # render と同じ読み方で読める
    assert [round(s["end"], 6) for s in timeline.data["shots"]] == [1.2, 2.4, 3.6]
    assert summary["status"] in {"written", "overwritten"} and summary["warnings"] == []
    assert [s["length"] for s in summary["shots"]] == [1.2, 1.2, 1.2] and summary["shots"][0]["spec_duration_s"] == 4.0
    assert summary["next"][1] == f"uv run mv fx timeline render {out.as_posix()}"


def test_the_text_summary_is_short_and_the_plan_reads_the_file(project, tmp_path):
    import contextlib
    import io

    from mv_pipeline import cli
    out = project / "plain.json"
    text = io.StringIO()
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["fx", "timeline", "new", *map(str, specs(project)), "--starts", STARTS, "--duration", str(DURATION),
                         "--out", str(out)]) == 0
    lines = text.getvalue().strip().splitlines()
    assert lines[0].startswith("fx timeline new: written ") and len(lines) == 4
    assert lines[1] == "  180x320 12fps crf 18 3.6 秒・ショット 3（長さ 1.2〜1.2 秒・頭 cut・つなぎ cut）"
    text.getvalue().encode("cp932")                                                            # stdout が cp932 でも書ける字だけ
    table = io.StringIO()
    with contextlib.redirect_stdout(table), contextlib.redirect_stderr(io.StringIO()):
        assert cli.main(["fx", "timeline", "plan", str(out)]) == 0                             # 書いた timeline を plan が読む（表は文字）
    assert [row.split()[-1] for row in table.getvalue().splitlines() if row[:1].isdigit()] == \
        ["shots/01/shot.json", "shots/02/shot.json", "shots/03/shot.json"]


def test_new_keeps_a_hand_edited_timeline_unless_forced(project):
    out = project / "kept.json"
    assert new(project, out)[0] == 0
    code, summary, _ = new(project, out)
    assert code == 0 and summary["status"] == "unchanged"
    edited = json.loads(out.read_text(encoding="utf-8"))
    edited["look"] = {"vignette": {"amount": 0.2}}
    out.write_text(json.dumps(edited), encoding="utf-8")
    code, _, err = new(project, out)
    assert code == 1 and "--force" in err and "look" in json.loads(out.read_text(encoding="utf-8"))
    code, summary, _ = new(project, out, "--force")
    assert code == 0 and summary["status"] == "overwritten" and "look" not in json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("starts, duration, options, message", [
    ("0,1.2", DURATION, {}, "spec の数"),
    ("0.5,1.2,2.4", DURATION, {}, "0 秒から"),
    ("0,2.4,1.2", DURATION, {}, "小さい順"),
    ("0,1.2,2.4", 2.4, {}, "最後のショットの始まり"),
    (STARTS, DURATION, {"first": "xfade:0.3"}, "最初のショットは xfade"),
    (STARTS, DURATION, {"transition": "wipe:0.3"}, "cut・xfade:秒・black:秒"),
    (STARTS, DURATION, {"transition": "xfade:0"}, "0 より大きく"),
    (STARTS, DURATION, {"transition": "black:2"}, "ショットの長さ"),                  # render と同じ確かめ（つなぎがショットより長い）
    (STARTS, DURATION, {"size": "181x320"}, "偶数"),
])
def test_new_stops_on_timelines_it_cannot_write(project, starts, duration, options, message):
    out = project / "bad.json"
    with pytest.raises(PipelineError, match=message):
        sequence_new.create(specs(project), out, starts, duration, **options)
    assert not out.exists()


@pytest.mark.parametrize("filename", ["shot.json", "image.png", "music.wav"])
def test_force_does_not_replace_a_source(project, tmp_path, filename):
    root = tmp_path / "shot"
    shutil.copytree(specs(project)[0].parent, root)
    song = root / "music.wav"
    song.write_bytes(b"placeholder")
    out = root / filename
    before = out.read_bytes()
    with pytest.raises(PipelineError, match="--out"):
        sequence_new.create([root / "shot.json"], out, "0", 1.0, audio=song, force=True)
    assert out.read_bytes() == before


@pytest.mark.parametrize("starts, duration, options, option", [
    ("0,nan,2.4", DURATION, {}, "--starts"),
    (STARTS, float("inf"), {}, "--duration"),
    (STARTS, DURATION, {"fps": float("inf")}, "--fps"),
    (STARTS, DURATION, {"transition": "xfade:inf"}, "--transition"),
    (STARTS, DURATION, {"audio_offset": float("inf")}, "--audio-offset"),
])
def test_nonfinite_times_are_rejected_at_the_option(project, starts, duration, options, option):
    song = project / "placeholder.wav"
    song.write_bytes(b"placeholder")
    out = project / "nonfinite.json"
    with pytest.raises(PipelineError, match=option):
        sequence_new.create(specs(project), out, starts, duration, audio=song, **options)
    assert not out.exists()


def test_specs_and_audio_outside_the_folder_are_refused(project, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    copied = outside / "shot.json"
    shutil.copy(specs(project)[0], copied)
    with pytest.raises(PipelineError, match="フォルダ"):
        sequence_new.create([copied, *specs(project)[1:]], project / "bad.json", STARTS, DURATION)
    song = outside / "song.wav"
    song.write_bytes(b"RIFF")
    with pytest.raises(PipelineError, match="フォルダ"):
        sequence_new.create(specs(project), project / "bad.json", STARTS, DURATION, audio=song)
    with pytest.raises(PipelineError, match="見つかりません"):
        sequence_new.create([project / "shots" / "09" / "shot.json", *specs(project)[1:]], project / "bad.json", STARTS, DURATION)


def _song(path, seconds):
    rate = 48000
    t = np.arange(int(rate * seconds)) / rate
    tone = (0.2 * np.sin(2 * math.pi * 220 * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.stack([tone, tone], axis=1).tobytes())


def _lyric_frames(folder, count, lines):
    """歌詞の層の代わり: 行のコマ [start, end) だけ白い帯のある透過 PNG（element-<コマ>.png。mv layer render と同じ名前）。"""
    folder.mkdir(parents=True)
    for frame in range(count):
        image = Image.new("RGBA", (180, 320), (0, 0, 0, 0))
        if any(start <= frame < end for start, end in lines):
            ImageDraw.Draw(image).rectangle([40, 230, 140, 246], fill=(255, 255, 255, 255))
        image.save(folder / f"element-{frame}.png")


def test_the_recipe_runs_end_to_end_with_a_stand_in_lyric_layer(project):
    """timeline new → render → 重ね → 音 → 明滅 → 検品の設定（docs/recipes/stills-shorts.md の 3・5・6・7）。"""
    out = project / "recipe.json"
    assert new(project, out, "--first", "black:0.4", "--transition", "xfade:0.3", "--crf", "10", "--force")[0] == 0
    code, render, err = run_cli("fx", "timeline", "render", out, "--quiet")
    assert code == 0 and render["status"] == "succeeded" and render["technical_pass"] is True, err
    frames = round(DURATION * FPS)
    _lyric_frames(project / "lyrics_frames", frames, [(2, 12), (16, 28), (31, 42)])
    (project / "layers.json").write_text(json.dumps({"schema_version": "fx-overlay-layers/0.1", "layers": [
        {"path": "lyrics_frames", "first_frame": 0, "missing": "transparent", "style": {"shadow": {}, "backdrop": {}}}]}),
        encoding="utf-8")
    code, overlay, err = run_cli("overlay", "--base", render["video"], "--layers", project / "layers.json", "--crf", "16",
                                 "--out", project / "overlay_runs", "--quiet")
    assert code == 0 and overlay["technical_pass"] is True and overlay["frames"] == frames, err
    _song(project / "song.wav", DURATION)
    code, joined, err = run_cli("deliver", "join", overlay["output"], "--out", project / "master.mp4", "--audio", project / "song.wav")
    assert code == 0 and joined["technical_pass"] is True and joined["frames"] == frames, err
    code, flashes, err = run_cli("gate", "flashes", project / "master.mp4")
    assert code == 0, err
    code, config, err = run_cli("inspect", "init", project / "master.mp4", "--out", project / "inspect", "--cuts", "1.2,2.4")
    assert code == 0 and config["cuts_s"] == [1.2, 2.4], err


def test_the_catalog_lists_the_path_and_the_new_command():
    catalog = build_catalog()
    item = get_item(catalog, "mv.fx.timeline.new")
    assert item["requires"]["tools"] == [] and item["requires"]["external_process"]["mode"] == "never"
    assert item["availability"]["available"] is True                                           # fx extra は要らない
    flow = next(w for w in WORKFLOWS if w["id"] == "workflow.stills_lyric_shorts")
    ids = {entry["id"] for entry in catalog["capabilities"]}
    assert {step["capability"] for step in flow["steps"]} <= ids
    assert (Path(__file__).resolve().parents[1] / flow["docs"]).is_file()


def test_search_for_the_purpose_finds_the_recipe_first(capsys):
    assert capabilities_cli.main(["search", "複数の静止画から歌詞付きの縦の短い動画を作る", "--limit", "3", "--brief"]) == 0
    results = json.loads(capsys.readouterr().out)["result"]["results"]
    assert results[0]["id"] == "workflow.stills_lyric_shorts" and results[0]["docs"] == "docs/recipes/stills-shorts.md"
