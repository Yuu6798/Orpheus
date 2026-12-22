"""自分の動画から検品の設定（inspect/0.1）を書く（`mv inspect init`）。

    mv inspect init VIDEO --out DIR [--cuts 2.5,6.1] [--cut-frames 75,183] [--frames START,END]
                    [--reference sheets/front.png@front] [--key green | --box x0,y0,x1,y1] [--checks continuity,motion]

書くのは DIR/inspect.json だけ（動画と設定画は読むだけ）。設定のパスは DIR からの相対（別のドライブなら絶対）。
書いた設定は `mv inspect check` と同じ検証（スキーマと config.load）を通してから返す。

- カット: `--cuts` は動画の頭からの秒、`--cut-frames` は新しいショットの最初のコマ（0 から）。どちらも cues.cuts（秒）に書く。
  検品の出来事のコマ番号は元動画の頭から数えるので、`--frames` で見る範囲を絞っても、カットは動画の頭からの秒のまま。
- 切り抜き: `--key`（緑抜き）・`--box`（固定の箱）・`--masks`（用意したマスク列）・`--estimate`（推定）。どちらも無ければ foreground "none"（形状・衣装・設定画との照合・位置の飛び・
  揺れは見ず、報告に未実施として残る。`mv fx quick` が書く設定と同じ扱い）。
- 手で直した設定は守る: 同じ中身なら unchanged、違えば止まる（`--force` で上書き）。
- 合否・採否は出さない（検品と同じ）。cv2 を使わない（動画の大きさ・fps・尺は ffmpeg で読む）。
"""
import json
import os
import re
from pathlib import Path

from ..fx import probe
from ..io import PipelineError, atomic_json, input_error, same_file
from . import SCHEMA_VERSION, config, cues, video

CONFIG_NAME = "inspect.json"
CHECKS = ("continuity", "motion", "shape", "costume")
KEY_NAMES = {"green": [0, 255, 0], "blue": [0, 0, 255]}
_VIEW = re.compile(r"^(?P<path>.+)@(?P<view>[A-Za-z0-9_-]{1,32})$")
_CLIP_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
NOT_RUN_WITHOUT_CUTOUT = "形状・衣装・設定画との照合・位置の飛び・揺れ"


def _numbers(text, what, kind=float):
    """'2.5,6.1' → [2.5, 6.1]。空なら []。"""
    if text is None or not str(text).strip():
        return []
    values = []
    for part in str(text).split(","):
        part = part.strip()
        try:
            value = kind(part)
        except ValueError:
            raise PipelineError(f"{what} は数をカンマで区切って書いてください: {text!r}") from None
        values.append(value)
    return values


def _relative(path, base):
    """設定のフォルダ base からの相対パス（/ 区切り）。別のドライブなどで相対にできなければ絶対パス。"""
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _reference(text, base):
    """'PATH' か 'PATH@VIEW' → {"path", "view"?}。PATH の全体がファイルなら @ を含んでも PATH として読む。"""
    whole = Path(text)
    match = None if whole.is_file() else _VIEW.match(text)
    path, view = (Path(match["path"]), match["view"]) if match else (whole, None)
    if not path.is_file():
        raise PipelineError(f"設定画が見つかりません: {text}")
    if not video.is_image(path):
        raise PipelineError(f"設定画は画像にしてください（png・jpg・webp など）: {text}")
    item = {"path": _relative(path.resolve(), base)}
    if view:
        item["view"] = view
    return item


def _foreground(key, box, masks=None, estimate=None, base=None):
    if key and box:
        raise PipelineError("切り抜きは --key か --box のどちらか 1 つにしてください")
    if sum(map(bool, (key, masks, estimate))) > 1 or (masks and box):
        raise PipelineError("切り抜きは --key・--masks・--estimate のどれか 1 つにしてください（--box を足せるのは --estimate grabcut だけ）")
    if masks:
        if not Path(masks).exists():
            raise PipelineError(f"マスクが見つかりません: {masks}")
        return {"masks": _relative(Path(masks).resolve(), base)}
    if estimate:
        if (estimate == "grabcut") != bool(box):
            raise PipelineError("--estimate grabcut には人物を囲む --box が要ります（motion では使いません）")
        return {"estimate": {"method": estimate, **(_foreground(None, box) if box else {})}}
    if key:
        name = str(key).strip().lower()
        color = KEY_NAMES.get(name) or _numbers(key, "--key", int)
        if len(color) != 3 or not all(0 <= c <= 255 for c in color):
            raise PipelineError(f"--key は R,G,B（0〜255）か green・blue にしてください: {key!r}")
        return {"key": {"color": [int(c) for c in color]}}
    if box:
        values = _numbers(box, "--box")
        if len(values) != 4 or not all(0.0 <= v <= 1.0 for v in values) or not (values[0] < values[2] and values[1] < values[3]):
            raise PipelineError(f"--box は x0,y0,x1,y1（0〜1、x0 < x1・y0 < y1）にしてください: {box!r}")
        return {"box": values}
    return "none"


def _checks(text):
    if text is None:
        return None
    chosen = [part.strip() for part in str(text).split(",") if part.strip()]
    unknown = [c for c in chosen if c not in CHECKS]
    if unknown or not chosen or len(set(chosen)) != len(chosen):
        raise PipelineError(f"--checks は {', '.join(CHECKS)} から重ならずに選んでください: {text!r}")
    return chosen


def _describe(path):
    """{"kind": "video"|"image", "width", "height", "fps", "seconds"}。動画は ffmpeg の情報の出力から読む。"""
    if video.is_image(path):
        image = video.image_info(path)
        return {"kind": "image", "width": image["width"], "height": image["height"], "fps": None, "seconds": None}
    info = video.describe(path)
    seconds = probe.media_seconds(path)
    return {"kind": "video", "width": info["width"], "height": info["height"], "fps": info["fps"],
            "seconds": round(seconds, 6) if seconds is not None else None}


def _cuts(cuts, cut_frames, info):
    """秒とコマ番号のカットを、動画の頭からの秒の昇順（重なりを除く）にする。"""
    seconds = _numbers(cuts, "--cuts")
    frames = _numbers(cut_frames, "--cut-frames", int)
    if (seconds or frames) and info["kind"] != "video":
        raise PipelineError("カットは動画のときだけ書けます（静止画にはコマの流れが無い）")
    if any(f <= 0 for f in frames):
        raise PipelineError(f"--cut-frames は新しいショットの最初のコマ（1 以上。0 は動画の頭）にしてください: {cut_frames!r}")
    if any(s <= 0 for s in seconds):
        raise PipelineError(f"--cuts は 0 秒より後の秒にしてください（0 秒は動画の頭）: {cuts!r}")
    values = seconds + [round(f / info["fps"], 6) for f in frames]
    end = info["seconds"]
    late = [v for v in values if end is not None and v > end]
    if late:
        raise PipelineError(f"動画の尺（{end:g} 秒）より後のカットがあります: {late}")
    return sorted(set(round(v, 6) for v in values))


def _frames(text):
    if text is None:
        return None
    values = _numbers(text, "--frames", int)
    if len(values) != 2 or values[0] < 0 or not values[0] < values[1]:
        raise PipelineError(f"--frames は START,END（0 以上、START < END。END のコマは含まない）にしてください: {text!r}")
    return values


def build(video_path, out_dir, *, cuts=None, cut_frames=None, frames=None, clip_id=None, references=(), key=None, box=None,
          checks=None, timeline=None, masks=None, estimate=None):
    """設定の dict と、要約に使う動画の情報を返す（書かない）。"""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise PipelineError(f"動画が見つかりません: {video_path}")
    if clip_id is not None and not _CLIP_ID.match(clip_id):
        raise PipelineError(f"--id は英数と _ . - の 64 字までにしてください: {clip_id!r}")
    base = Path(out_dir).resolve()
    info = _describe(video_path)
    if cuts is not None and str(cuts).lower().endswith(".json"):
        from .cuts import load
        if info["kind"] != "video" or same_file(cuts) == same_file(base / CONFIG_NAME):
            raise PipelineError("--cuts の JSON には動画が必要です。出力の inspect.json と別の名前にしてください")
        report = load(cuts, video_path)
        info["fps"] = report["video"]["fps"]  # --cut-frames と併用しても表示用に丸めた値で割らない
        cuts = ",".join(str(c["time_s"]) for c in report["cuts"]) or None
    cut_seconds = _cuts(cuts, cut_frames, info)
    window = _frames(frames)
    if window is not None and info["kind"] != "video":
        raise PipelineError("--frames は動画のときだけ書けます")
    clip = {"path": _relative(video_path.resolve(), base)}
    if clip_id:
        clip["id"] = clip_id
    if window is not None:
        clip["frames"] = window
    if cut_seconds:
        clip["cues"] = {"cuts": cut_seconds}
    if timeline is not None:
        cues.from_timeline(timeline, info)          # 設定を書く前に形式・fps・描画区間を確かめる
        clip.setdefault("cues", {})["timeline"] = _relative(Path(timeline).resolve(), base)
    raw = {"schema_version": SCHEMA_VERSION, "foreground": _foreground(key, box, masks, estimate, base), "clips": [clip]}
    refs = [_reference(text, base) for text in references]
    if refs:
        raw["reference"] = refs
    chosen = _checks(checks)
    if chosen is not None:
        raw["checks"] = chosen
    raw["x_init"] = {"tool": "mv inspect init", "video": info,
                     **({"cut_frames": _numbers(cut_frames, "--cut-frames", int)} if cut_frames else {}),
                     "note": "cues.cuts は動画の頭からの秒。カットに重なる出来事も消さず、要確認のまま重なりを書き添える"}
    config._validate(raw)
    return raw, info


def create(video_path, out_dir, *, force=False, **options):
    """DIR/inspect.json を書き、検証してから要約を返す。"""
    out_dir = Path(out_dir)
    raw, info = build(video_path, out_dir, **options)
    path = out_dir / CONFIG_NAME
    status = "written"
    if path.exists():
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = None
        if current == raw:
            status = "unchanged"
        elif not force:
            raise input_error(f"{path} はすでにあり、中身が違います（手で直した設定を守るため止めました。上書きするなら --force）",
                              id="output", kind="output", status="blocked", path=path, field="--out",
                              code="OUTPUT_CONFLICT", allow_resume=False)
        else:
            status = "overwritten"
    if status != "unchanged":
        atomic_json(path, raw)
    loaded = config.load(path)                      # check と同じ検証（動画・設定画があること、cues の読み）
    clip = raw["clips"][0]
    cutout = raw["foreground"] if raw["foreground"] == "none" else next(iter(raw["foreground"]))
    notes = []
    if cutout == "none":
        notes.append(f"切り抜き（--key・--box・--masks・--estimate）が無いので、{NOT_RUN_WITHOUT_CUTOUT}は見ません（報告に未実施として残る）")
        if raw.get("reference"):
            notes.append("設定画を書きましたが、切り抜きが無いので設定画との照合は未実施になります")
    return {"status": status, "config": str(path.resolve()), "clip_id": loaded.clips[0]["id"],
            "video": {"path": clip["path"], **info}, "frames": clip.get("frames"),
            "cuts_s": (loaded.clips[0].get("cues") or {}).get("cuts", []), "foreground": cutout,
            "timeline": clip.get("cues", {}).get("timeline"),
            "reference": [item["path"] + (f"@{item['view']}" if item.get("view") else "") for item in raw.get("reference", [])],
            "checks": list(loaded.checks), "notes": notes,
            "next": f"uv run mv inspect check {Path(path).as_posix()} --brief"}


def brief(summary):
    """2〜4 行の要約（stdout は cp932 でも書ける字だけ）。"""
    v = summary["video"]
    shape = f"{v['width']}x{v['height']}" + (f" {v['fps']:g}fps {v['seconds']:g}s" if v["kind"] == "video" and v["seconds"] else "")
    lines = [f"inspect init: {summary['status']} {summary['config']}",
             f"  clip {summary['clip_id']} ({shape}) cuts {len(summary['cuts_s'])} cutout {summary['foreground']}"
             + (f" reference {len(summary['reference'])}" if summary["reference"] else "")]
    lines += [f"  note: {note}" for note in summary["notes"]]
    lines.append(f"  next: {summary['next']}")
    return "\n".join(lines)
