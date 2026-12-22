"""`mv inspect repair` の、コマを作る・受け取る・動画に書く部品。どの関数も元の動画は読むだけ。"""
import itertools
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import encode
from ..fx import probe
from ..io import PipelineError, atomic_json, sha256
from . import external, video

REQUEST_SCHEMA = "inspect-repair-request/0.1"
SAME_MAX = 0.06             # 触っていないコマの、元との差（幅 160 の平均の差、0..1）がこれを超えたら、コマがずれたとみなして止める


def nearest(frame, sides):
    """前後のコマ (前, 後) のうち近い方。同じ距離なら前（dance の replace_frames の nearest と同じ）。"""
    before, after = sides
    if before is None or after is None:
        return after if before is None else before
    return before if frame - before <= after - frame else after


def _between(before, after, share):
    """前後のコマの動き（オプティカルフロー）を推定して、share（0..1）の時刻の絵を作る。動きの速い所・隠れた所は崩れる。"""
    height, width = before.shape[:2]
    small = min(1.0, 640 / max(height, width))
    size = (max(16, int(width * small)), max(16, int(height * small)))
    a, b = (cv2.cvtColor(cv2.resize(i, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for i in (before, after))
    grid = np.stack(np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)), axis=-1)
    total = np.zeros(before.shape, np.float32)
    for image, first, second, amount, weight in ((before, a, b, share, 1 - share), (after, b, a, 1 - share, share)):
        flow = cv2.calcOpticalFlowFarneback(first, second, np.zeros((*first.shape, 2), np.float32), 0.5, 5, 21, 3, 7, 1.5, 0)
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) * np.array([width / size[0], height / size[1]], np.float32)
        where = (grid - amount * flow).astype(np.float32)
        total += weight * cv2.remap(image, where[..., 0], where[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(total + 0.5, 0, 255).astype(np.uint8)


def fill(method, span, sides, grabbed):
    """区間のコマ {番号: 画}。前後の片側しか無ければ、混ぜずにその側を保つ。"""
    before, after = sides
    if before is None and after is None:
        raise PipelineError(f"コマ {span[0]}〜{span[1] - 1} の前にも後にもきれいなコマがありません")
    out = {}
    for frame in range(*span):
        if method == "hold" or before is None or after is None:
            out[frame] = grabbed[nearest(frame, sides)]
            continue
        share = (frame - before) / (after - before)
        if method == "flow":
            out[frame] = _between(grabbed[before], grabbed[after], share)
        else:
            out[frame] = np.clip(grabbed[before] * (1.0 - share) + grabbed[after] * share + 0.5, 0, 255).astype(np.uint8)
    return out


def read_given(path, clip, span, segment):
    """直したコマ（連番の画像のフォルダーか動画）→ {番号: 画}。枚数は区間と同じか、前後のコマ（始点と終点）も含む数。"""
    path = Path(path)
    (width, height), count = clip["size"], span[1] - span[0]
    if path.is_dir():
        files = video.sequence(path, "直したコマ", {0, 1, span[0], max(0, span[0] - 1)})
        total, images = len(files), [video.load_rgb(p) for p in files[:count + 2]]
    elif path.is_file() and video.is_image(path):
        total, images = 1, [video.load_rgb(path)]
    elif path.is_file():
        images = [image.copy() for _, image in video.frames(path, None, video.describe(path), 0, count + 3)]
        total = len(images)
    else:
        raise PipelineError(f"直したコマが見つかりません: {path}")
    lead, tail = (int(segment["anchors"][side] is not None) for side in ("before", "after"))
    if lead + tail and total == count + lead + tail:
        images = images[lead:lead + count]
    elif total != count:
        raise PipelineError(f"{segment['id']} の直したコマは {count} 枚（コマ {span[0]}〜{span[1] - 1}）か、前後のコマも含む {count + lead + tail} 枚にしてください"
                            f"（{path.name} は {total} 枚{'以上' if total > count + 2 else ''}）")
    wrong = next((i.shape for i in images if i.shape[:2] != (height, width)), None)
    if wrong:
        raise PipelineError(f"{segment['id']} の直したコマの寸法 {wrong[1]}x{wrong[0]} が、元の動画の {width}x{height} と違います")
    return dict(zip(range(*span), images, strict=True))


def png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path


def references(report):
    """検品に使った設定画 [(ファイル, 報告の項目)]。無いものや、検品した時と中身の違うものがあれば止める（黙って抜かない）。"""
    digests = {item["path"]: item["sha256"] for item in report["run"]["inputs"] if item.get("role") == "reference"}
    out = []
    for item in report.get("references", ()):
        source = Path(report["config"]).parent / item["path"]
        if not source.is_file() or sha256(source) != digests.get(item["path"]):
            raise PipelineError(f"設定画 {item['path']} が、検品した時と違うか、ありません。mv inspect check をやり直してください")
        out.append((source, item))
    return out


def run_program(adapter, folder, segment, clip, report, info, allow_send):
    """外部のプログラムに、区間の前後のコマ・元のコマ・設定画・素性を渡し、直したコマを受け取る → {番号: 画}。"""
    a, b = segment["source_frames"]
    sides = {side: anchor["frame"] for side, anchor in segment["anchors"].items() if anchor}
    grabbed = video.grab(clip["file"], [*range(a, b), *sides.values()], info, total=clip["frames_total"])
    for side, frame in sides.items():
        png(folder / f"{side}.png", grabbed[frame])
    for frame in range(a, b):
        png(folder / "source" / f"{frame:06d}.png", grabbed[frame])
    sheets = []
    for number, (source, item) in enumerate(references(report)):
        name = f"reference/{number:02d}{source.suffix}"
        (folder / "reference").mkdir(exist_ok=True)
        shutil.copyfile(source, folder / name)
        sheets.append({"file": name, "view": item.get("view"), "box": item.get("box")})
    events = [{k: event.get(k) for k in ("id", "frames", "category", "label")} for event in report["events"] if event["id"] in segment["events"]]
    atomic_json(folder / "request.json", {
        "schema_version": REQUEST_SCHEMA, "segment": segment["id"], "clip": clip["id"], "frames": [a, b], "count": b - a, "fps": clip["fps"],
        "size": clip["size"], "before": "before.png" if "before" in sides else None, "after": "after.png" if "after" in sides else None,
        "source_frames": [f"source/{frame:06d}.png" for frame in range(a, b)], "references": sheets, "origin": segment.get("origin"),
        "actions": [action["kind"] for action in segment["actions"]], "events": events})
    output = folder / "output"
    output.mkdir()
    external.require_send(adapter, allow_send, "補修のプログラム", "元のコマと設定画")
    external.run(adapter, {"request": folder / "request.json", "packet": folder, "output": output}, output, folder / "adapter.log", "補修のプログラム")
    movies = [p for p in output.iterdir() if p.is_file() and not video.is_image(p)]
    return read_given(movies[0] if len(movies) == 1 else output, clip, (a, b), segment)


def dropped(path, info, count, cycle, duplicates):
    """間引くコマの番号。検品が記録した重複コマ duplicates と、その間と端で周期の来る所の、同じくらい前のコマと同じ絵のコマ（検品は、
    動きの小さい所の重複を記録しない）。周期の来る所に重複の無い所が 1 つでもあれば、クリップ全体の周期ではないので止める
    （間引いて fps を下げると、違う絵のコマを消し、ほかの所の速さも変わる）。"""
    previous, changes = None, []
    for _, image in video.frames(path, video.even_size(info["width"], info["height"], 160), info):
        current = image.astype(np.int16)
        changes.append(np.inf if previous is None else float(np.abs(current - previous).mean()))
        previous = current
    if len(changes) != count:
        raise PipelineError(f"{Path(path).name}: 復号したコマ数 {len(changes)} が、検品した時の {count} と違います")
    known = sorted(duplicates)
    limit = max(changes[i] for i in known) + 0.1            # 記録した重複コマの差（圧縮の揺れ）まで。0.1 は 0〜255 の丸めの分
    out = set(known)

    def fill(start, stop, step):
        """start から step ずつ進み、stop の手前（1 コマの揺れまで）の重複を足す。"""
        here = start + step
        while (here < stop - 1) if step > 0 else (here > stop + 1):
            near = [i for i in (here - 1, here, here + 1) if 0 < i < count and i not in out]
            found = min(near, key=lambda i: (changes[i], abs(i - here)))
            if changes[found] > limit:
                raise PipelineError(f"重複の周期がクリップの一部だけです（コマ {here} の前後に重複がありません）")
            out.add(found)
            here = found + step

    for before, after in itertools.pairwise(known):
        fill(before, after, cycle)
    fill(known[0], 0, -cycle)
    fill(known[-1], count, cycle)
    return out


def require_writable(path, info):
    """そのまま書き直せる動画か（正方形の画素・偶数の寸法）。"""
    found = re.search(r"SAR (\d+):(\d+)", probe._ffmpeg(["-i", str(path)]).stderr)
    if found and found[1] != found[2] and "0" not in found.groups():
        raise PipelineError(f"{Path(path).name} は画素の縦横比が 1:1 ではありません（{found[1]}:{found[2]}）。先に正方形の画素へ書き直してください")
    if info["width"] % 2 or info["height"] % 2:
        raise PipelineError(f"{Path(path).name} の寸法が奇数です（{info['width']}x{info['height']}）。先に偶数の寸法へ書き直してください")


def write_clip(target, clip, info, images, keep, drop, crf):
    """直した動画を書き、触っていないコマが元と同じ絵かを確かめる → 記録。images は {元のコマ番号: 画}（元のコマの代わり）。"""
    path, (start, end) = clip["file"], keep
    count = end - start - len(drop)
    fps = clip["fps"] * count / (end - start) if drop else clip["fps"]

    def frames():
        for index, image in video.frames(path, None, info, start, end, strict=True):
            if index not in drop:
                yield images.get(index, image)

    has_audio = probe.inspect(path)["audio"] is not None
    audio = {"path": path, "start": start / clip["fps"], "duration": (end - start) / clip["fps"], "fade_in": 0.0, "fade_out": 0.0,
             "bitrate": "320k"} if has_audio else None
    encode.write_video(target, frames(), (info["width"], info["height"]), fps, crf, count, audio)
    size = video.even_size(info["width"], info["height"], 160)
    written, worst = video.frames(target, size, video.describe(target)), 0.0
    for index, image in video.frames(path, size, info, start, end):
        if index in drop:
            continue
        shown = next(written, None)
        if shown is None:
            raise PipelineError(f"{target.name}: 書いた動画のコマが足りません（元のコマ {index}）")
        if index not in images:
            worst = max(worst, float(np.abs(shown[1].astype(np.int16) - image).mean()) / 255)
    if next(written, None) is not None:
        raise PipelineError(f"{target.name}: 書いた動画のコマが多すぎます（{count} コマのはず）")
    if worst > SAME_MAX:
        raise PipelineError(f"{target.name}: 触っていないコマが元の絵と違います（差 {worst:.3f}）。書き出しを取り消しました")
    return {"path": target.name, "sha256": sha256(target), "frames": count, "fps": round(fps, 6), "crf": crf, "untouched_max_difference": round(worst, 4),
            "audio": "AAC 320k で書き直し" if has_audio else None, "kept": [start, end], "dropped": sorted(drop)}
