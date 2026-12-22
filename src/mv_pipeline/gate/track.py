"""動画の中の枠を追う・外の検出器の結果を受け取る（`mv gate track`・`mv gate detect`。実験的）。`mv gate check` の faces・tracks を作る。

    mv gate track  VIDEO --at 1.0 --box 0.4 0.1 0.6 0.3 --out DIR [--name face] [--role main] [--start S] [--end E] [--min-score 0.6]
    mv gate detect VIDEO --out DIR [--every 5] [--max-other 8] -- 検出器のコマンド …

顔検出器も人物の追跡モデルも内蔵していない（重みの配布と許諾が要るため）。代わりに、次の 2 つを使う。

- track: 人が 1 つのコマで枠を示すと、そこから前と後ろへ、絵の似かより（正規化した相互相関）で同じ物を追う。大きさの変化は 1 コマに ±4% まで。
  似かよりが min-score を下回ったら見失ったとして、その向きの追跡をやめる（推測で続けない）。カットをまたいでは追えない。
  tracks.json（`{"名前": [[秒, x, y], …]}`。枠の中心。元の画素）と faces.json（コマごとの枠）と track_report.json を書く。
- detect: 動画から every コマごとに PNG を取り出し、渡したコマンドの最後に「PNG のフォルダ」と「書く JSON のパス」を足して動かし、その JSON を
  faces.json に直す。検出器は利用者が用意した、このパソコンのプログラム（何を使うか・許諾・外への送信の有無は利用者が決める）。
  JSON の形: `{"schema_version": "gate-detections/0.1", "frames": {"000010.png": [{"box": [x0, y0, x1, y1], "score": 0.9}]}}`
  （box は画面の正規化座標）。1 コマの中でいちばん大きい枠を main、ほかを other にする。
  姿勢の推定器なら、枠に `"points": [[x, y], …]`（正規化座標。どのコマも同じ関節を同じ順に）を足すと、main の点を poses.json にも書く
  （`mv gate check` のつなぎ目の検査用。切れ目の前後 2 コマを見るので --every は 1 か 2）。

どちらの枠も推定なので `estimated: true` と書く。`mv gate check` は推定の枠との重なりを不合格にせず、要確認にする。
"""
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from ..inspection import video as reader
from ..io import PipelineError, atomic_json, run_captured, sha256
from .flashes import even_rate

TRACK_SCHEMA, DETECT_SCHEMA, DETECTIONS = "gate-track-report/0.1", "gate-detect-report/0.1", "gate-detections/0.1"
READ_WIDTH = 640
SCALES = (1.0, 0.96, 1.04)
REACH = 0.6              # 1 コマに動ける距離（枠の大きさに対する割合）
MIN_SCORE = 0.6
KEEP = 0.9               # 手本の絵を、追えたコマの絵へ少しずつ寄せる割合（1 なら寄せない）
MIN_PIXELS = 8
MAX_BYTES = 400_000_000  # 持っておく灰色のコマの上限（16:9 で約 1,700 コマ）


def _box(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
            or not (value[0] < value[2] and value[1] < value[3])):
        raise PipelineError(f"{where} は [左, 上, 右, 下]（画面の正規化座標）にしてください: {value!r}")
    return [float(v) for v in value]


def _gray(frame):
    return np.rint(frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8)


class _Follower:
    """手本の絵と、いちばん似た所を探す。枠は縮めたコマの画素 (中心 x, 中心 y, 幅, 高さ)。"""

    def __init__(self, image, box):
        self.template = self._cut(image, box)
        self.first = self.template
        self.box = box

    @staticmethod
    def _cut(image, box):
        import cv2
        x, y, w, h = box
        return cv2.getRectSubPix(image.astype(np.float32) if image.dtype != np.float32 else image, (max(2, int(round(w))), max(2, int(round(h)))), (float(x - 0.5), float(y - 0.5)))

    def step(self, image):
        """次のコマの (似かより, 枠)。手本は、始めの絵と、追いながら寄せた絵の両方を見て、よく似た方を採る。"""
        import cv2
        x, y, w, h = self.box
        best = (-1.0, self.box)
        for scale in SCALES:
            tw, th = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
            rx, ry = int(math.ceil(w * REACH)) + 2, int(math.ceil(h * REACH)) + 2
            x0, y0 = int(math.floor(x - tw / 2)) - rx, int(math.floor(y - th / 2)) - ry
            left, top = max(0, x0), max(0, y0)
            area = image[top:max(top, y0 + th + 2 * ry), left:max(left, x0 + tw + 2 * rx)].astype(np.float32)
            if area.shape[0] < th or area.shape[1] < tw:
                continue
            for model in (self.first, self.template):
                sized = cv2.resize(model, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                if float(sized.std()) < 1e-3:
                    continue
                scores = cv2.matchTemplate(area, sized, cv2.TM_CCOEFF_NORMED)
                _, value, _, (px, py) = cv2.minMaxLoc(scores)
                if value > best[0] + (0.002 if scale != 1.0 else 0.0):          # わずかな差では大きさを変えない
                    best = (float(value), (left + px + _peak(scores[py], px) + tw / 2, top + py + _peak(scores[:, px], py) + th / 2,
                                           w * scale, h * scale))
        return best

    def accept(self, image, box):
        import cv2
        self.box = box
        now = self._cut(image, box)
        self.template = KEEP * cv2.resize(self.template, (now.shape[1], now.shape[0]), interpolation=cv2.INTER_LINEAR) + (1 - KEEP) * now


def _peak(line, at):
    """山の両隣から放物線で求めた、画素未満のずれ。"""
    if not 0 < at < len(line) - 1:
        return 0.0
    a, b, c = (float(v) for v in line[at - 1:at + 2])
    bend = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) if bend < 0 else 0.0


def _describe(path):
    """動画の情報。fps は読むコマのもの。間隔が一定でない動画は rate（fps フィルタの式）を持ち、揃えて読むので、番号 / fps がコマの時刻になる。"""
    info = reader.describe(path)
    rate, fps, _ = even_rate(path, info)
    return {**info, "fps": fps, "rate": rate}


def _video_record(path, digest, info):
    return {"name": path.name, "sha256": digest, "fps": info["fps"], **({"resampled": True} if info["rate"] else {})}


def follow(path, at, box, start=None, end=None, min_score=MIN_SCORE):
    """枠を追う。(コマごとの (番号, 似かより, 正規化した枠), 動画の情報, 見失った所)。"""
    info = _describe(path)
    fps = info["fps"]
    first = 0 if start is None else max(0, int(math.floor(start * fps + 1e-6)))
    stop = None if end is None else int(math.ceil(end * fps - 1e-6))
    anchor = int(round(at * fps))
    if anchor < first or (stop is not None and anchor >= stop):
        raise PipelineError("--at は --start と --end の間にしてください")
    size = reader.even_size(info["width"], info["height"], READ_WIDTH)
    images = []                      # 前へも追うので、縮めた灰色のコマを全部持つ
    for _, frame in reader.frames(path, size, info, first, stop, info["rate"]):
        images.append(_gray(frame))
        if len(images) * images[0].nbytes > MAX_BYTES:
            raise PipelineError(f"区間が長すぎます（{len(images) / fps:.0f} 秒で上限）。--start と --end で区切ってください（カットごとが目安）")
    if anchor - first >= len(images):
        raise PipelineError(f"--at の {at:g} 秒に動画のコマがありません")
    x0, y0, x1, y1 = (v * s for v, s in zip(box, (size[0], size[1], size[0], size[1])))
    given = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
    if min(given[2:]) < MIN_PIXELS:
        raise PipelineError(f"枠が小さすぎます（幅 {READ_WIDTH} 画素に縮めたとき {MIN_PIXELS} 画素以上が要ります）")
    if float(_Follower(images[anchor - first], given).template.std()) < 1e-3:
        raise PipelineError("枠の中が 1 色なので追えません。模様のある所を囲んでください")
    rows, lost = {anchor: (1.0, given)}, []
    for order in (range(anchor + 1, first + len(images)), range(anchor - 1, first - 1, -1)):
        follower = _Follower(images[anchor - first], given)
        for index in order:
            score, found = follower.step(images[index - first])
            inside = 0 <= found[0] <= size[0] and 0 <= found[1] <= size[1]
            if score < min_score or not inside:
                lost.append({"frame": index, "t": round(index / fps, 6), "score": round(score, 4)})
                break
            follower.accept(images[index - first], found)
            rows[index] = (score, found)
    out = []
    for index in sorted(rows):
        score, (x, y, w, h) = rows[index]
        out.append((index, score, [(x - w / 2) / size[0], (y - h / 2) / size[1], (x + w / 2) / size[0], (y + h / 2) / size[1]]))
    return out, info, sorted(lost, key=lambda item: item["frame"])


def _face(start, end, box, role, label, score):
    clipped = [min(1.0, max(0.0, v)) for v in box]
    whole = (box[2] - box[0]) * (box[3] - box[1])
    visible = max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1]) / whole if whole > 0 else 0.0
    return {"start": round(start, 6), "end": round(end, 6), "role": role, **({"label": label} if label else {}), "estimated": True,
            "box": [round(v, 6) for v in clipped], "visible": round(visible, 4), "score": round(score, 4)}


def _folder(out, video, digest, own):
    """出力のフォルダー。track と detect は同じフォルダーに書けるが、残るファイルが別の動画のものになるときは止める。"""
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise PipelineError(f"--out はフォルダにしてください: {out}")
    if Path(video).resolve().parent == out.resolve() and Path(video).name in ("tracks.json", "faces.json"):
        raise PipelineError("--out が入力の動画を上書きします")
    for name in ("track_report.json", "detect_report.json"):
        try:
            known = json.loads((out / name).read_text(encoding="utf-8"))["video"]["sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if known != digest and name != own:
            raise PipelineError(f"--out に別の動画の {name} があります。混ざらないように、別のフォルダーにしてください: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _min_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise PipelineError(f"--min-score は 0 より大きく 1 以下にしてください: {value!r}")
    return float(value)


def track(path, out, at, box, name="face", role="main", start=None, end=None, min_score=MIN_SCORE):
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"動画が見つかりません: {path}")
    box, min_score = _box(box, "--box"), _min_score(min_score)
    if not 0 <= box[0] and box[2] <= 1:
        raise PipelineError(f"--box は 0〜1 の正規化座標にしてください: {box}")
    if role not in ("main", "other"):
        raise PipelineError(f"--role は main か other にしてください: {role!r}")
    digest = sha256(path)
    out = _folder(out, path, digest, "track_report.json")
    rows, info, lost = follow(path, at, box, start, end, min_score)
    fps = info["fps"]
    points = [[round(i / fps, 6), round((b[0] + b[2]) / 2 * info["width"], 3), round((b[1] + b[3]) / 2 * info["height"], 3)] for i, _, b in rows]
    faces = [_face(i / fps, (i + 1) / fps, b, role, name, score) for i, score, b in rows]
    report = {"schema_version": TRACK_SCHEMA, "estimated": True,
              "video": {**_video_record(path, digest, info), "size": [info["width"], info["height"]]},
              "given": {"t": at, "box": box, "name": name, "role": role},
              "settings": {"read_width": READ_WIDTH, "min_score": min_score, "reach": REACH, "scales": list(SCALES), "keep": KEEP},
              "frames": [rows[0][0], rows[-1][0]], "tracked": len(rows), "lowest_score": round(min(s for _, s, _ in rows), 4), "lost": lost}
    atomic_json(out / "tracks.json", {name: points})
    atomic_json(out / "faces.json", faces)
    atomic_json(out / "track_report.json", report)
    return {"out": str(out), **{k: report[k] for k in ("estimated", "frames", "tracked", "lowest_score", "lost")}}


def _points(value, name):
    """検出器が返した関節の点（無ければ None）。"""
    if value is None:
        return None
    ok = isinstance(value, list) and value and all(
        isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p) for p in value)
    if not ok:
        raise PipelineError(f"検出器の JSON の {name} の points は [[x, y], …] の形にしてください")
    return [[round(float(v), 6) for v in p] for p in value]


def _detections(path, names):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise PipelineError(f"検出器が JSON を書きませんでした: {error}") from error
    if not isinstance(data, dict) or data.get("schema_version") != DETECTIONS or not isinstance(data.get("frames"), dict):
        raise PipelineError(f"検出器の JSON は {{\"schema_version\": \"{DETECTIONS}\", \"frames\": {{…}}}} の形にしてください")
    unknown = sorted(set(data["frames"]) - set(names))
    if unknown:
        raise PipelineError(f"検出器の JSON に、渡していないコマがあります: {', '.join(unknown[:5])}")
    found = {}
    for name, items in data["frames"].items():
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise PipelineError(f"検出器の JSON の {name} は枠の並びにしてください")
        found[name] = [(_box(item.get("box"), f"{name} の box"), item.get("score", 1.0), item.get("label"),
                        _points(item.get("points"), name)) for item in items]
        for _, score, _, _ in found[name]:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
                raise PipelineError(f"検出器の JSON の {name} の score は 0〜1 の数にしてください: {score!r}")
    counts = {len(points) for items in found.values() for *_, points in items if points}
    if len(counts) > 1:
        raise PipelineError(f"検出器の JSON の points の数がそろっていません（{', '.join(map(str, sorted(counts)))}）。どのコマも同じ関節を同じ順に書いてください")
    return found


def detect(path, out, command, every=5, max_other=8):
    from PIL import Image
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"動画が見つかりません: {path}")
    if not command:
        raise PipelineError("検出器のコマンドを -- の後に書いてください（検出器は内蔵していません）")
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise PipelineError(f"--every は 1 以上の整数にしてください: {every!r}")
    digest = sha256(path)
    out = _folder(out, path, digest, "detect_report.json")
    info = _describe(path)
    fps = info["fps"]
    with tempfile.TemporaryDirectory(prefix="orpheus-gate-detect-") as temporary:
        folder, answer, names, total = Path(temporary) / "frames", Path(temporary) / "detections.json", {}, 0
        folder.mkdir()
        for index, frame in reader.frames(path, None, info, fps=info["rate"]):
            total = index + 1
            if index % every == 0:
                name = f"{index:06d}.png"
                Image.fromarray(frame).save(folder / name)
                names[name] = index
        try:
            done = run_captured([*command, folder, answer])
        except (FileNotFoundError, PermissionError, OSError) as error:
            raise PipelineError(f"検出器を起動できません（{command[0]}）: {error}") from error
        if done.returncode != 0:
            raise PipelineError(f"検出器が失敗しました（終了コード {done.returncode}）: {done.stderr.strip()[-300:]}")
        found = _detections(answer, names)
    faces, poses = [], []
    for name, index in names.items():
        items = sorted(found.get(name, []), key=lambda item: -(item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
        if items and items[0][3]:
            poses.append({"t": round(index / fps, 6), "points": items[0][3]})
        for rank, (box, score, label, _) in enumerate(items[:1 + max_other]):
            faces.append(_face(index / fps, min(total, index + every) / fps, box, "other" if rank else "main", label, score))
    report = {"schema_version": DETECT_SCHEMA, "estimated": True,
              "video": {**_video_record(path, digest, info), "frames": total},
              "detector": Path(str(command[0])).name, "every": every, "frames_checked": len(names),
              "frames_with_boxes": sum(1 for name in names if found.get(name)), "boxes": len(faces), **({"poses": len(poses)} if poses else {})}
    atomic_json(out / "faces.json", faces)
    if poses or (out / "poses.json").exists():      # 前回の姿勢を残さない（今回 1 つも無ければ空の一覧にする）
        atomic_json(out / "poses.json", poses)
    atomic_json(out / "detect_report.json", report)
    return {"out": str(out), **{k: report[k] for k in ("estimated", "frames_checked", "frames_with_boxes", "boxes", "poses") if k in report}}
