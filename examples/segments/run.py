"""合成素材で、区間ごとの描画からつなぎ・確認・受け渡しまでを通す。

    uv run --no-sync python examples/segments/run.py shorts projects/shorts-example       # 本編の一部を縦で描き直し、同じ秒の音と字を付ける
    uv run --no-sync python examples/segments/run.py narration projects/narration-example # 章ごとに描き、直した章だけ描き直してつなぐ
    uv run --no-sync python examples/segments/run.py delivery projects/delivery-example   # 完成動画の確認版と分割納品を作る

ブラウザー・通信・外部モデルは使わない。音は発振音で、朗読や歌は入っていない。
"""
import argparse
import contextlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mv_pipeline import cli

FPS, RATE = 12, 48000
COLORS = ((36, 62, 88), (92, 54, 70), (48, 84, 60))


class ExampleError(Exception):
    pass


def mv(root, *args):
    """公開の命令をそのまま動かし、実行した引数を控える。返り値は --response-json の中身。"""
    argv = [str(arg) for arg in args]
    print("mv " + " ".join(argv[:3]), file=sys.stderr, flush=True)
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main(["--response-json", *argv])
    log = root / "commands.json"
    rows = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []
    log.write_text(json.dumps([*rows, {"argv": ["mv", *argv], "exit_code": code}], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        answer = json.loads(stdout.getvalue())
    except ValueError as error:
        raise ExampleError(f"mv {argv[0]} の返答を読めません: {stderr.getvalue()[-500:]}") from error
    if code or not answer["ok"]:
        raise ExampleError(f"mv {' '.join(argv[:3])} が失敗しました: {json.dumps(answer.get('error', answer), ensure_ascii=False)[:800]}")
    return answer["result"]


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def tone(path, seconds):
    """曲や朗読の代わりの音。1 秒ごとに高さを変え、ずれを聞き分けられるようにする。"""
    t = np.arange(seconds * RATE) / RATE
    signal = 0.2 * np.sin(2 * np.pi * (220 + 55 * np.floor(t)) * t)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes((signal * 32767).astype("<i2").tobytes())


def picture(path, size, index, mark="", extra=False):
    image = Image.new("RGB", size, COLORS[index])
    draw = ImageDraw.Draw(image)
    w, h = size
    draw.ellipse((w * .3, h * .2, w * .7, h * .2 + w * .4), fill=tuple(value + 90 for value in COLORS[index]))
    draw.text((w * .06, h * .05), mark, font=ImageFont.load_default(size=max(10, h // 12)), fill=(240, 240, 240))
    if extra:
        draw.rectangle((w * .1, h * .8, w * .9, h * .9), fill=(230, 200, 90))
    image.save(path)


def shots(root, name, size, count):
    specs = []
    for index in range(count):
        out = root / "shots" / f"{name}-{index + 1}"
        mv(root, "fx", "quick", root / "images" / f"{name}-{index + 1}.png", out, "--size", f"{size[0]}x{size[1]}", "--seconds", 4, "--fps", FPS)
        specs.append(out / "shot.json")
    return specs


def timeline(root, name, size, count, seconds):
    """画ごとのショットを作り、1 本の時間軸に並べる。"""
    specs = shots(root, name, size, count)
    starts = ",".join(str(index * seconds) for index in range(count))
    path = root / f"{name}.json"
    mv(root, "fx", "timeline", "new", *specs, "--starts", starts, "--duration", count * seconds, "--out", path)
    return path


def segment(root, path, start, seconds, out):
    return Path(mv(root, "fx", "timeline", "render", path, "--start", start, "--duration", seconds, "--out", root / out, "--quiet")["run_dir"])


def confirm(root, target, records, *options):
    """記録をつなげて確かめる。検査の設定（gate）を渡していないので、見ていない検査が残ることも控えに書く。"""
    args = [value for record in records for value in ("--record", record)]
    prepared = mv(root, "workflow", "prepare", target, "--purpose", "fx-segments", "--no-lyrics", "--out", root / "check", *args, *options)
    report = mv(root, "workflow", "check", prepared["plan"], "--out", root / "check/report")
    if report["overall"] != "complete":
        raise ExampleError(f"記録の確認が {report['overall']} です: {root / 'check/report/workflow_report.md'}")
    return {"workflow": report["overall"], "unperformed_checks": [row["check"] for row in report["unperformed_checks"]]}


def shorts(root):
    """8 秒の本編の 3〜5 秒を、縦の画と本編の秒のままの字・音で描く。"""
    tone(root / "song.wav", 8)
    for index in range(2):
        picture(root / "images" / f"main-{index + 1}.png", (256, 144), index)
        picture(root / "images" / f"vertical-{index + 1}.png", (144, 256), index)
    main_cut = json.loads(timeline(root, "main", (128, 72), 2, 4).read_text(encoding="utf-8"))
    for row, spec in zip(main_cut["shots"], shots(root, "vertical", (72, 128), 2), strict=True):
        row["spec"] = spec.relative_to(root).as_posix()                   # 秒とつなぎは本編のまま、画だけを縦に差し替える
    main_cut["output"].update(width=72, height=128)
    path = root / "vertical.json"
    write(path, main_cut)
    run = segment(root, path, 3, 2, "runs")
    words = root / "words"
    words.mkdir()
    for frame in range(3 * FPS, 5 * FPS):                                 # 番号は本編のコマ。区間の頭は first_frame で合わせる
        image = Image.new("RGBA", (72, 128), (0, 0, 0, 0))
        ImageDraw.Draw(image).text((36, 104), f"{frame / FPS:.1f}s", font=ImageFont.load_default(size=16), anchor="mm", fill=(255, 255, 255, 255))
        image.save(words / f"frame_{frame:04d}.png")
    write(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1", "layers": [{"path": "words", "first_frame": 3 * FPS}]})
    text = Path(mv(root, "overlay", "--base", run / "timeline.mp4", "--layers", root / "layers.json", "--out", root / "overlays", "--quiet")["run_dir"])
    mv(root, "deliver", "join", text / "overlay.mp4", "--audio", root / "song.wav", "--audio-start", 3, "--out", root / "master.mp4")
    mv(root, "sheet", root / "master.mp4", "--out", root / "sheet.jpg", "--at", 0.5, 1.5)
    return confirm(root, path, [root / "master.deliver.json", text, run], "--interval", 3, 2)


def narration(root):
    """3 章を別々に描き、2 章の画だけを直して、その章だけ描き直す。"""
    tone(root / "voice.wav", 6)
    for index in range(3):
        picture(root / "images" / f"chapter-{index + 1}.png", (256, 144), index, f"CHAPTER {index + 1}")
    path = timeline(root, "chapter", (128, 72), 3, 2)
    old = [segment(root, path, index * 2, 2, f"runs/{index + 1}") for index in range(3)]
    picture(root / "images/chapter-2.png", (256, 144), 1, "CHAPTER 2", extra=True)
    shot = json.loads((root / "shots/chapter-2/shot.json").read_text(encoding="utf-8"))
    base = (root / "shots/chapter-2" / shot["assets"]["base"]).resolve()
    if base != (root / "images/chapter-2.png").resolve():
        base.write_bytes((root / "images/chapter-2.png").read_bytes())
    fixed = segment(root, path, 2, 2, "runs/2-fixed")
    videos = [old[0] / "timeline.mp4", fixed / "timeline.mp4", old[2] / "timeline.mp4"]
    mv(root, "deliver", "join", *videos, "--audio", root / "voice.wav", "--out", root / "master.mp4")
    mv(root, "sheet", root / "master.mp4", "--out", root / "sheet.jpg", "--at", 1, 3, 5)
    kept = [value for video in (videos[0], videos[2]) for value in ("--kept", f"{video}=画を直していない章")]
    return confirm(root, path, [root / "master.deliver.json", fixed], *kept)


def delivery(root):
    result = narration(root)
    review = mv(root, "deliver", "review-copy", root / "master.mp4", "--out", root / "review.mp4", "--limit-bytes", 20_000, "--target-bytes", 300_000)
    mv(root, "deliver", "split", root / "master.mp4", "--out", root / "parts", "--part-bytes", 30_000, "--sh")
    joined = b"".join(path.read_bytes() for path in sorted((root / "parts").glob("*.part*")))
    if joined != (root / "master.mp4").read_bytes():
        raise ExampleError("分割片をつないでも元の動画と一致しません")
    return {**result, "review": review, "parts_match_master": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("shorts", "narration", "delivery"))
    parser.add_argument("project", type=Path, help="新規か空の出力フォルダー")
    args = parser.parse_args(argv)
    root = args.project.resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error("新規か空のフォルダーを指定してください")
    (root / "images").mkdir(parents=True)
    try:
        result = {"master": str(root / "master.mp4"), "synthetic": True, "accepted": False, **globals()[args.kind](root)}
    except ExampleError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    write(root / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
