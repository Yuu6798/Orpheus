"""Generate both public samples locally. No project folders or user media are accepted."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json, sha256
from mv_pipeline.media import ffmpeg
from mv_pipeline.sheet import find_font
from mv_pipeline.validate import require

from . import portrait, sound
from .archive import digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXAMPLE = REPO / "examples/lyric-motion/timing.json"
EXAMPLE_HASH = "180fe6bb6546d3716b10702c0b35bd2cc0713b9d0eb6010597c65be5f3730742"


def command(*params):
    args = cli.parser().parse_args(list(map(str, params)))
    return cli.GROUP_COMMANDS[args.command](args)


def example(path=EXAMPLE):
    data = path.read_text(encoding="utf-8").encode("utf-8")
    require(digest(data) == EXAMPLE_HASH, "公開サンプルの台本が異なります。内容を確認してください")
    return json.loads(data)


def variants(rows):
    # Move the start of 'ra', extending 'so' by the same amount. Keep '空' fixed.
    spoken = deepcopy(rows)
    mora = spoken[1]["mora"]
    mora[0][2] = mora[1][1] = round(mora[1][1] + 1 / 24, 9)
    visible = deepcopy(spoken)
    visible[1]["glyphs"][0] = round(spoken[1]["glyphs"][0] + 1 / 24, 9)
    return (rows, spoken, visible)


def poster(video, out, seconds):
    subprocess.run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-ss",
            str(seconds),
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-update",
            "1",
            str(out),
        ],
        check=True,
        timeout=60,
    )
    require(out.is_file() and out.stat().st_size, "見本の静止画を取り出せません")


def _hashes(directory):
    return [sha256(directory / f"{i:06d}.png") for i in range(60)]


def _variant(work, title, rows, font):
    root = work / title
    root.mkdir()
    timing = root / "timing.json"
    atomic_json(timing, rows)
    clock = [timing, "--fps", 24, "--frames", 60]
    command("lipsync", *clock, "--mouth", 640, 360, 481, 220, 70, "--out", root / "voice")
    command("lyric-motion", *clock, "--size", 640, 360, "--font", font, "--out", root / "letters")
    layers = [
        {"image": f"{name}.png", "start_s": a / 24, "end_s": b / 24}
        for name, a, b in (("half", 27, 28), ("blink", 28, 30), ("half", 30, 31))
    ]
    layers.extend([{"path": title + "/voice/mouth"}, {"path": title + "/letters"}])
    atomic_json(work / (title + "-layers.json"), {"schema_version": "fx-overlay-layers/0.1", "layers": layers})
    rendered = command(
        "overlay",
        "--base",
        work / "face.png",
        "--layers",
        work / (title + "-layers.json"),
        "--audio",
        work / "phrase.wav",
        "--fps",
        24,
        "--out",
        root / "runs",
        "--quiet",
    )
    require(rendered["technical_pass"] and rendered["frames"] == 60, "発音と文字の見本を照合できません")
    return {
        "video": Path(rendered["output"]),
        "voice": _hashes(root / "voice/mouth"),
        "words": _hashes(root / "letters"),
        "weights": read_json(root / "voice/weights.json")["frames"],
    }


def generate(work, font=None):
    rows = example()
    font = find_font(font)
    require(font, "見本を描ける日本語フォントを --font で指定してください")
    sound.synthesize(rows, work / "phrase.wav")
    portrait.render().save(work / "face.png")
    for name, blink in (("half", 0.5), ("blink", 1)):
        portrait.render(blink).convert("RGBA").save(work / (name + ".png"))
    takes = [
        _variant(work, name, variant, font)
        for name, variant in zip(("original", "voice", "both"), variants(rows), strict=True)
    ]
    raw, spoken, visible = takes
    mouth = sum(a != b for a, b in zip(raw["voice"], spoken["voice"], strict=True))
    glyphs = sum(a != b for a, b in zip(spoken["words"], visible["words"], strict=True))
    require(
        mouth and glyphs and raw["words"] == spoken["words"] and spoken["voice"] == visible["voice"],
        "台本を変更した範囲と、口または文字の変化が一致しません",
    )
    poster(raw["video"], work / "poster.png", 0.625)
    command("cue-editor", work / "original/timing.json", "--audio", work / "phrase.wav", "--out", work / "editor")
    song = work / "song"
    demo = command("song", song, "--demo", "--size", "1280x720", "--font", font, "--quiet", "--json")
    require(
        demo["technical_pass"]
        and demo["review"] == "synthetic_fixture"
        and demo["frames"] == 288
        and not demo["accepted"]
        and demo["workflow"] == "complete"
        and demo["sha256"] == sha256(song / "master.mp4"),
        "歌詞の見本を照合できません",
    )
    poster(song / "master.mp4", song / "poster.jpg", 1.8)
    return takes, mouth, glyphs
