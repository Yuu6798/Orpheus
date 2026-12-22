"""Build a throwaway eight-second example. Never read a user's projects."""

import argparse
import io
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mv_pipeline.audio import grid
from mv_pipeline.io import atomic_json
from mv_pipeline.story import boards, delivery, music, world
from mv_pipeline.story.common import load, new_directory


def sources(root):
    rate = 24000
    t = np.arange(rate * 8) / rate
    pulse = np.sin(2 * np.pi * 105 * t) * np.exp(-13 * (t % 0.5))
    sound = pulse * np.where(t < 4, 0.25, 0.70)
    with wave.open(str(root / "song.wav"), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes((sound * 32767).astype("<i2").tobytes())
    font = ImageFont.load_default()  # FreeType のある Pillow では、同梱の書体をメモリーから読む
    if not isinstance(font, ImageFont.FreeTypeFont) or not isinstance(font.path, io.BytesIO):
        raise SystemExit("Pillow に FreeType が必要です")
    (root / "caption.ttf").write_bytes(font.path.getvalue())
    assets = []
    for key, era, lit in [("night", "before", False), ("light", "after", True)]:
        bg, ink, gold = "#102337", "#506478", "#ffda8c"
        lamp = Image.new("RGB", (640, 360), bg)
        pen = ImageDraw.Draw(lamp)
        pen.line((320, 0, 320, 100), ink, 4)
        if lit:
            pen.ellipse((196, 48, 444, 296), "#3b3d45")
            pen.ellipse((224, 76, 416, 268), "#715847")
        pen.rounded_rectangle(
            (268, 100, 372, 244), 38, fill=gold if lit else bg, outline=gold if lit else ink, width=4
        )
        for y in (96, 236):
            pen.rounded_rectangle((280, y, 360, y + 12), 4, fill=ink)
        lamp.save(root / f"{key}.png")
        assets.append(
            {
                "id": key,
                "kind": "image",
                "path": f"{key}.png",
                "source": "合成作例",
                "eras": [era],
                "subjects": ["lamp"],
                "features": {"lamp": {"lit": lit}},
                "verified": True,
            }
        )
    return {
        "id": "station",
        "title": "夜の停留所",
        "source": "動作確認用の合成例",
        "entities": [
            {
                "id": "lamp",
                "kind": "item",
                "name": "灯り",
                "description": "合図で点灯する",
                "source": "作例の台本",
                "status": "confirmed",
            }
        ],
        "rules": [
            {
                "id": era,
                "subject": "lamp",
                "field": "lit",
                "era": era,
                "op": "is",
                "value": lit,
                "source": "作例の台本",
            }
            for era, lit in [("before", False), ("after", True)]
        ],
        "assets": assets,
    }


def brief():
    return {
        "id": "evening",
        "title": "合図を待つ",
        "world_id": "station",
        "size": [640, 360],
        "cadence_s": 1.4,
        "panels": [
            {
                "id": "wait",
                "intent": "灯りがつく前に寄る",
                "era": "before",
                "subjects": ["lamp"],
                "required": ["lamp"],
                "assets": ["night"],
                "tags": ["寄り", "無発光"],
            },
            {
                "id": "answer",
                "intent": "合図で灯りをつける",
                "era": "after",
                "start": 120,
                "subjects": ["lamp"],
                "assets": ["light"],
                "tags": ["引き", "発光"],
            },
        ],
        "lyrics": [
            {"id": "a", "text": "Wait", "start_s": 0.5, "end_s": 2.75},
            {"id": "b", "text": "The light", "start_s": 4, "end_s": 7.75},
        ],
        "ranges": [
            {
                "id": "pause",
                "panel": "wait",
                "kind": "still",
                "start": 90,
                "end": 120,
                "intent": "点灯の直前に一秒止める",
            }
        ],
        "anchors": [
            {
                "id": "switch",
                "frame": 120,
                "intent": "点灯",
                "panel": "answer",
                "asset": "light",
                "expect": {"lamp": {"lit": True}},
            }
        ],
    }


def adaptive(tmp, ledger, wav):
    """Use the same eight seconds to compare automatic clocks without changing the example's manual grid."""
    from pulse_compare import save

    from mv_pipeline.story import pulse, pulse_review
    from mv_pipeline.validate import require

    path = tmp / "adaptive"
    path.mkdir()
    music.analyze(wav, path / "analysis.json", structure=True)
    raw = load(path / "analysis.json")
    data = brief()
    data.update(pacing="adaptive", shot_count=6, importance_mode="accent", section_cues=True)
    for p, label, strength in zip(data["panels"], ["A1", "サビ1"], [2, 4], strict=True):
        p["intent"] += "\n楽節　" + label
        p["importance"] = strength
    for line, name in zip(data["lyrics"], ["Verse 1", "Chorus 1"], strict=True):
        line["section"] = name
    atomic_json(path / "brief.json", data)
    local = pulse.local(raw, wav)
    guided = pulse.local(raw, wav, bpm_hint=120, downbeat_s=2)
    require(local and guided, "合成例の推定拍を確認してください")
    atomic_json(path / "local.json", local)
    atomic_json(path / "guided.json", guided)
    report, outputs = pulse_review.compare(ledger, data, raw, [local, guided])
    save(path, report, outputs)
    boards.plan(ledger, data, pulse.apply(raw, guided), path / "board", profile="balanced")


def run(out, compare=False):
    with new_directory(out) as tmp:
        atomic_json(tmp / "world.json", sources(tmp))
        atomic_json(tmp / "brief.json", brief())
        root = tmp / "ledger"
        event = world.propose(root, tmp / "world.json", "合成例の初期データ")
        world.decide(root, event["event"], "accept", "作例専用の台帳に登録")
        ledger = world.Ledger(root)
        wav = tmp / "song.wav"
        atomic_json(tmp / "grid.json", grid.estimate(wav, bpm=120, phase=0))
        music.analyze(wav, tmp / "music.json", grid_path=tmp / "grid.json")
        boards.plan(ledger, load(tmp / "brief.json"), load(tmp / "music.json"), tmp / "board")
        board = boards.read_board(tmp / "board")
        bad = {"base": board["digest"], "changes": [{"id": board["shots"][0]["id"], "asset": "light"}]}
        atomic_json(tmp / "wrong.json", bad)
        delivery.draft(ledger, board, wav, tmp / "material", tmp / "caption.ttf", provisional=True)
        if compare:
            adaptive(tmp, ledger, wav)
    print(
        json.dumps(
            {
                "board": str(out / "board/index.html"),
                "material": str(out / "material"),
                **({"compare": str(out / "adaptive/index.html")} if compare else {}),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="新しい出力先")
    parser.add_argument("--adaptive", action="store_true", help="別フォルダーで拍と同じ本数の候補を比較")
    args = parser.parse_args()
    run(args.out, compare=args.adaptive)
