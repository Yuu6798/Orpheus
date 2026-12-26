"""公開用の一式を 1 つのフォルダに作り、公開先の決まりと照らす（`mv deliver kit` / `kit-check`。実験的）。送信はしない。

題名・説明・設定の JSON（`publish-kit/0.1`）と、元データ・サムネイル・字幕から、手で公開するときに要るものをそろえる。
決まりに反するもの（`problem`）が 1 つでもあれば書かない。人が確かめること（`confirm`）は記録に残して書く。
出来の良し悪しや、権利の有無は判定しない。

YouTube の数字は公式文書（developers.google.com/youtube/v3/docs/videos・thumbnails/set、support.google.com の Shorts の説明）を
2026-12-22 に読んだもの。ほかの公開先は、利用者が `limits` で渡した上限だけを見る。
"""
from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

from .deliver import top_boxes, video_seconds
from .fx import probe
from .io import PipelineError, atomic_json, read_json, sha256
from .publish import clear_interrupted, stage_outputs

SCHEMA, RECORD_SCHEMA = "publish-kit/0.1", "publish-kit-record/0.1"
RECORD, SUMS = "kit.json", "SHA256SUMS.txt"
STAGING = ".publish-kit-"          # 作成中の作業フォルダーの名前の頭
PLATFORMS = ("youtube", "youtube-shorts", "other")
YOUTUBE = {"title_chars": 100, "description_chars": 5000, "tags_chars": 500, "thumbnail_bytes": 50 * 1024 * 1024}
LIMITS = ("title_chars", "description_chars", "tags_chars", "thumbnail_bytes", "max_seconds", "max_bytes")
_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")
_FIELDS = {"schema_version": str, "platform": str, "title": str, "description": str, "tags": list, "category_id": str, "language": str,
           "made_for_kids": bool, "synthetic_media": bool, "privacy": str, "publish_at": str, "credits": list, "limits": dict}


def _meta(value, label) -> dict:
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA:
        raise PipelineError(f"{label} は {SCHEMA} の JSON にしてください")
    for key, item in value.items():
        if key not in _FIELDS or not isinstance(item, _FIELDS[key]):
            raise PipelineError(f"{label} の {key} が不正です")
    if value.get("platform") not in PLATFORMS or not value.get("title", "").strip():
        raise PipelineError(f"{label} には title と platform（{'・'.join(PLATFORMS)}）が必要です")
    if value.get("privacy", "private") not in ("private", "unlisted", "public"):
        raise PipelineError(f"{label} の privacy は private・unlisted・public のどれかにしてください")
    if not all(isinstance(tag, str) and tag for tag in value.get("tags", [])):
        raise PipelineError(f"{label} の tags は文字列の並びにしてください")
    if not all(isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"] for row in value.get("credits", [])):
        raise PipelineError(f"{label} の credits には name が必要です")
    for key, limit in value.get("limits", {}).items():
        if key not in LIMITS or isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0:
            raise PipelineError(f"{label} の limits.{key} が不正です（使えるのは {'・'.join(LIMITS)}）")
    return value


def _caption_end(path: Path) -> float | None:
    """SRT・WebVTT の最後の時刻（秒）。読めなければ None。"""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    ends = [_TIME.search(line.split("-->", 1)[1]) for line in text.splitlines() if "-->" in line]
    if not ends or None in ends:
        return None
    return max(int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000 for m in ends if m)


def _tag_chars(tags: list[str]) -> int:
    """公式の数え方: 空白を含む語は引用符 2 字、語の間は 1 字。"""
    return sum(len(tag) + (2 if " " in tag else 0) for tag in tags) + max(0, len(tags) - 1)


def _check_video(meta: dict, video: Path, limits: dict, youtube: bool, problem, confirm) -> tuple[dict, float]:
    streams = probe.inspect(video, decoded_size=True)
    seconds = float(video_seconds(video))
    width, height = streams["video"]["width"], streams["video"]["height"]
    facts = {"bytes": video.stat().st_size, "seconds": round(seconds, 3), **streams}
    boxes = top_boxes(video)
    problem("video.faststart", "moov" not in boxes or "mdat" not in boxes or boxes.index("moov") > boxes.index("mdat"), "moov が mdat より前")
    decoded = probe.decode(video, "v")
    problem("video.decode", not decoded["ok"], f"全編を復号（{decoded['frames']} コマ）")
    if not streams["audio"]:
        confirm("video.audio", "音声トラックがありません")
    if "max_seconds" in limits:
        problem("video.seconds", seconds > limits["max_seconds"], f"{seconds:.2f} 秒 / 上限 {limits['max_seconds']}")
    if "max_bytes" in limits:
        problem("video.bytes", facts["bytes"] > limits["max_bytes"], f"{facts['bytes']:,} バイト / 上限 {limits['max_bytes']:,}")
    if meta["platform"] == "youtube-shorts":
        problem("shorts.shape", width > height or seconds > 180, f"{width}x{height}・{seconds:.2f} 秒（正方形か縦長で 3 分以内）")
    elif youtube and width <= height and seconds <= 180:
        confirm("shorts.shape", f"{width}x{height}・{seconds:.2f} 秒は Shorts として扱われます")
    return facts, seconds


def _check_metadata(meta: dict, limits: dict, youtube: bool, now: datetime, problem, confirm) -> None:
    title, text, tags = meta["title"], meta.get("description", ""), meta.get("tags", [])
    for name, value, count, key in (("title", title, len(title), "title_chars"), ("description", text, len(text), "description_chars"),
                                    ("tags", " ".join(tags), _tag_chars(tags), "tags_chars")):
        if key in limits:
            problem(f"{name}.length", count > limits[key], f"{count} 字 / 上限 {limits[key]}")
        if youtube:
            problem(f"{name}.characters", bool(set(value) & set("<>")), "< と > は使えない")
    missing = [row["name"] for row in meta.get("credits", []) if row["name"] not in text]
    if missing:
        confirm("credits.description", f"説明に無いクレジット: {'、'.join(missing)}")
    if not meta.get("credits"):
        confirm("credits", "使った素材・音源の権利とクレジットが書かれていません")
    if meta.get("publish_at"):
        try:
            when = datetime.fromisoformat(meta["publish_at"])
        except ValueError:
            when = None
        ready = when is not None and when.tzinfo is not None
        problem("publish_at", not ready or meta.get("privacy", "private") != "private", "時差つきの ISO 8601 で、privacy は private")
        if ready and when is not None and when <= now:
            confirm("publish_at.past", "過去の時刻です。設定するとすぐ公開されます")
    if youtube:
        for key, label in (("made_for_kids", "子ども向けか"), ("synthetic_media", "実在に見える合成・改変を含むか"),
                           ("category_id", "カテゴリ"), ("language", "題名と説明の言語")):
            if key not in meta:
                confirm(key, f"{label}が書かれていません")


def _checks(meta: dict, video: Path, thumbnail: Path | None, captions: list[Path], now: datetime) -> tuple[list[dict], dict]:
    from PIL import Image

    rows: list[dict] = []

    def problem(name, bad, detail):
        rows.append({"id": name, "status": "problem" if bad else "ok", "detail": detail})

    def confirm(name, detail):
        rows.append({"id": name, "status": "confirm", "detail": detail})

    youtube = meta["platform"] != "other"
    limits = {**(YOUTUBE if youtube else {}), **meta.get("limits", {})}
    facts, seconds = _check_video(meta, video, limits, youtube, problem, confirm)
    _check_metadata(meta, limits, youtube, now, problem, confirm)
    if thumbnail is not None:
        try:
            with Image.open(thumbnail) as image:
                image.load()
                kind, size = image.format, image.size
        except (OSError, ValueError, SyntaxError):
            kind, size = None, None
        problem("thumbnail.format", kind not in ("PNG", "JPEG"), f"{kind} {size}（PNG か JPEG）")
        if "thumbnail_bytes" in limits:
            count = thumbnail.stat().st_size
            problem("thumbnail.bytes", count > limits["thumbnail_bytes"], f"{count:,} バイト / 上限 {limits['thumbnail_bytes']:,}")
    elif youtube:
        confirm("thumbnail", "サムネイルがありません")
    for caption in captions:
        end = _caption_end(caption)
        problem(f"captions.{caption.name}", end is None or end > seconds + 0.5,
                "SRT・WebVTT として読めません" if end is None else f"最後の字幕 {end:.2f} 秒 / 動画 {seconds:.2f} 秒")
    return rows, facts


def _youtube_body(meta: dict) -> dict:
    """`videos.insert` の本文の形。手で入れるときの控えにもなる。書かれていない項目は入れない。"""
    snippet = {"title": meta["title"], "description": meta.get("description", ""), "tags": meta.get("tags", [])}
    status: dict = {"privacyStatus": meta.get("privacy", "private")}
    for source, table, key in (("category_id", snippet, "categoryId"), ("language", snippet, "defaultLanguage"),
                               ("publish_at", status, "publishAt"), ("made_for_kids", status, "selfDeclaredMadeForKids"),
                               ("synthetic_media", status, "containsSyntheticMedia")):
        if source in meta:
            table[key] = meta[source]
    return {"snippet": snippet, "status": status}


def _sums(files: list[dict]) -> bytes:
    return "".join(f"{row['sha256']}  {row['file']}\n" for row in files).encode("utf-8")


def _stop_on_problems(rows, message):
    bad = [f"{row['id']}（{row['detail']}）" for row in rows if row["status"] == "problem"]
    if bad:
        raise PipelineError(f"{message}: {'、'.join(bad)}")


def _summary(folder, record):
    return {"dir": str(folder), "platform": record["meta"]["platform"], "files": [row["file"] for row in record["files"]],
            "confirm": [f"{row['id']}: {row['detail']}" for row in record["checks"] if row["status"] == "confirm"],
            "record": str(folder / RECORD), "sent": False}


def build(master, meta_path, out, thumbnail=None, captions=(), force=False) -> dict:
    master, meta_path, out = Path(master), Path(meta_path), Path(out).resolve()
    thumbnail, captions = Path(thumbnail) if thumbnail else None, [Path(path) for path in captions]
    for path in [master, meta_path, *captions, *([thumbnail] if thumbnail else [])]:
        if not path.is_file():
            raise PipelineError(f"入力が見つかりません: {path}")
        if path.resolve().is_relative_to(out):
            raise PipelineError(f"--out には、入力の無い別のフォルダを指定してください: {path.name}")
    meta = _meta(read_json(meta_path), meta_path.name)
    sources = {"video.mp4": master, **({f"thumbnail{thumbnail.suffix.lower()}": thumbnail} if thumbnail else {})}
    for path in captions:
        name = f"captions/{path.name}"
        if name in sources:
            raise PipelineError(f"字幕の名前が重なっています: {path.name}")
        sources[name] = path
    before = {name: sha256(path) for name, path in sources.items()}
    rows, facts = _checks(meta, master, thumbnail, captions, datetime.now().astimezone())
    _stop_on_problems(rows, "公開先の決まりに合わないため、一式を書きませんでした")

    names = [*sources, "description.txt", *(["youtube.json"] if meta["platform"] != "other" else []), SUMS, RECORD]
    clear_interrupted(out, STAGING)      # 前の作成が途中で落ちていれば、先に元へ戻す。残った作業フォルダーを「別のファイル」と間違えない
    if not force and (out / RECORD).exists():
        raise PipelineError(f"{out} に一式があります（作り直すなら --force）")
    if out.exists():
        extra = [p.name for p in out.iterdir() if p.is_dir() and p.name != "captions" or p.is_file() and p.name not in names]
        extra += [p.name for p in (out / "captions").glob("*") if f"captions/{p.name}" not in names]
        if extra:
            raise PipelineError(f"{out} に別のファイルがあります。空のフォルダを指定してください: {', '.join(sorted(extra)[:5])}")
        if not force and any((out / name).exists() for name in names):
            raise PipelineError(f"{out} に同じ名前のファイルがあります。空のフォルダを指定してください")
    with stage_outputs([out / name for name in names], prefix=STAGING, root=out) as new:
        for name, path in sources.items():
            (new / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(path, new / name)
            if sha256(new / name) != before[name]:
                raise PipelineError(f"作成中に入力が変わりました: {path.name}")
        (new / "description.txt").write_text(meta.get("description", ""), encoding="utf-8", newline="\n")
        if "youtube.json" in names:
            atomic_json(new / "youtube.json", _youtube_body(meta))
        files = [{"file": name, "bytes": (new / name).stat().st_size, "sha256": sha256(new / name)} for name in names if name not in (SUMS, RECORD)]
        (new / SUMS).write_bytes(_sums(files))
        record = {"schema_version": RECORD_SCHEMA, "meta": meta, "video": facts, "files": files, "checks": rows, "sent": False}
        atomic_json(new / RECORD, record)
    return _summary(out, record)


def check(folder) -> dict:
    """作った一式を公開の直前にもう一度確かめる: ファイルが記録と同じか、足りない・余分なものが無いか、決まりに合うか。"""
    folder = Path(folder).resolve()
    if not (folder / RECORD).is_file():
        raise PipelineError(f"公開用の一式ではありません（{RECORD} がありません）: {folder}")
    record = read_json(folder / RECORD)
    if not isinstance(record, dict) or record.get("schema_version") != RECORD_SCHEMA:
        raise PipelineError(f"{RECORD} の形式に対応していません")
    meta, names = _meta(record["meta"], RECORD), [row["file"] for row in record["files"]]
    present = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    wrong = sorted(present ^ {*names, SUMS, RECORD})
    wrong += [row["file"] for row in record["files"] if row["file"] in present and sha256(folder / row["file"]) != row["sha256"]]
    if SUMS in present and (folder / SUMS).read_bytes() != _sums(record["files"]):
        wrong.append(SUMS)
    if wrong:
        raise PipelineError(f"一式が作ったときと違います（不足・余分・変更）: {', '.join(wrong)}")
    thumbnail = next((folder / name for name in names if name.startswith("thumbnail.")), None)
    rows, facts = _checks(meta, folder / "video.mp4", thumbnail, [folder / name for name in names if name.startswith("captions/")],
                          datetime.now().astimezone())
    _stop_on_problems(rows, "公開先の決まりに合いません")
    return _summary(folder, {**record, "checks": rows, "video": facts})
