"""歌詞の差し替えで時刻を引き継ぐ照合（mv update-lyrics）と、絵コンテの付け替え（mv rebase-storyboard）。

行は番号ではなく本文の並びで照合する。同じ本文が並びの順に残っていれば ID と時刻を引き継ぎ、行を足しても消しても後ろの時刻は消えない。
繰り返しの歌詞の数が変わったときは、どの回が増減したかを本文だけでは決められないので、確かめる行として知らせる。
"""
import copy
import difflib
import math
import re
import shutil
from collections import Counter

from . import validate
from .io import atomic_json, input_error, read_json, sha256
from .runner import Runner, run_id

SEEN = "work/storyboard.analysis.json"          # 絵コンテを取り込んだときの解析結果（付け替えで変わった所を示すため）


def _row(key, text):
    return {"id": key, "text": text, "alignment_text": text, "start_s": None, "end_s": None,
            "timing_source": "unknown", "review_status": "unreviewed", "confidence": None}


def _new_ids(reserved):
    """今までに使っていない lyric-NNN。消した行の番号も、手直しや絵コンテが指しているかもしれないので使い回さない。"""
    number = max((int(m[1]) for key in reserved if (m := re.fullmatch(r"lyric-(\d+)", key))), default=0)
    while True:
        number += 1
        yield f"lyric-{number:03d}"


def match(rows, texts, reserved=()):
    """(新しい行, 照合の記録)。本文が同じ行はそのまま、同じ数の行が書き換わった所は ID だけ、ほかは新しい ID にする。"""
    before = [row["text"] for row in rows]
    ids = _new_ids({row["id"] for row in rows} | set(reserved))
    out, kept, rewritten, added, removed = [], [], [], [], []
    for kind, a, b, c, d in difflib.SequenceMatcher(None, before, texts, autojunk=False).get_opcodes():
        if kind == "equal":
            out += rows[a:b]
            kept += [row["id"] for row in rows[a:b]]
        elif b - a == d - c:
            out += [_row(row["id"], text) for row, text in zip(rows[a:b], texts[c:d])]
            rewritten += [row["id"] for row in rows[a:b]]
        else:
            removed += [row["id"] for row in rows[a:b]]
            fresh = [_row(next(ids), text) for text in texts[c:d]]
            out += fresh
            added += [row["id"] for row in fresh]
    old, new = Counter(before), Counter(texts)
    check = [row["id"] for row in out if old[row["text"]] and old[row["text"]] != new[row["text"]]]
    return copy.deepcopy(out), {"kept": kept, "rewritten": rewritten, "added": added, "removed": removed, "check_repeats": check}


def scenes_using(root, lyric_ids):
    """現在の絵コンテで、これらの歌詞を指しているシーン {シーンの ID: [歌詞の ID]}。絵コンテが無い・読めないなら空。"""
    path = root / "storyboard.json"
    if not path.is_file():
        return {}
    data = read_json(path)
    wanted = set(lyric_ids)
    scenes = data.get("scenes", []) if isinstance(data, dict) else []
    return {scene["id"]: hit for scene in scenes
            if isinstance(scene, dict) and (hit := [key for key in scene.get("lyric_ids", []) if key in wanted])}


def _differences(before, after):
    """付け替えの前後の解析結果で、変わったものの名前と歌詞の ID。"""
    fields = [name for name in ("bpm", "beats_s", "sections") if before.get(name) != after.get(name)]
    keys = ("text", "start_s", "end_s")
    old = {row["id"]: [row[k] for k in keys] for row in before["lyrics"]}
    new = {row["id"]: [row[k] for k in keys] for row in after["lyrics"]}
    return fields, [key for key in new if key in old and new[key] != old[key]], [key for key in new if key not in old]


def rebase_storyboard(root, drop_missing=False):
    """今の解析結果に合わせて storyboard.json の analysis_sha256 を付け替える。シーンの区切り・絵・動きは変えない。

    音源・長さ・コマ数が違えば止まる（区切りから見直す必要がある）。無くなった歌詞を指すシーンがあれば一覧を出して止まり、
    drop_missing のときだけ、その参照を外す。元の絵コンテは edits/ に残す。
    """
    path = root / "storyboard.json"
    analysis_path = root / "analysis.json"
    a = read_json(analysis_path)
    validate.analysis(a, root)
    data = read_json(path)
    validate.schema("storyboard", data, path)
    present = {row["id"] for row in a["lyrics"]}
    missing = {scene["id"]: gone for scene in data["scenes"] if (gone := [key for key in scene["lyric_ids"] if key not in present])}
    if missing and not drop_missing:
        raise input_error("絵コンテのシーンが、無くなった歌詞を指しています: "
                          + "、".join(f"{scene}（{'・'.join(keys)}）" for scene, keys in missing.items())
                          + "。storyboard.json の lyric_ids を直すか、参照を外してよければ --drop-missing-lyrics を付けてください。",
                          id="storyboard", kind="json", path=path, field="/scenes", evidence={"missing": missing}, code="PIPELINE_ERROR")
    updated = copy.deepcopy(data)
    for scene in updated["scenes"]:
        scene["lyric_ids"] = [key for key in scene["lyric_ids"] if key in present]
    digest = sha256(analysis_path)
    seen = root / SEEN
    before = read_json(seen) if seen.is_file() and sha256(seen) == data["analysis_sha256"] else None
    updated["analysis_sha256"] = digest
    validate.storyboard(updated, a, digest, path=path)
    result = {"status": "unchanged" if updated == data else "rebased", "dropped": missing, "review_scenes": [],
              "changed": None, "lyrics_changed": None, "lyrics_added": None, "backup": None}
    if before is not None:
        result["changed"], changed, result["lyrics_added"] = _differences(before, a)
        result["lyrics_changed"] = changed
        fps = updated["render"]["fps"]
        moved = [row for row in a["lyrics"] if row["id"] in set(changed) | set(result["lyrics_added"]) and row["start_s"] is not None]
        result["review_scenes"] = [scene["id"] for scene in updated["scenes"]
                                   if scene["id"] in missing or set(scene["lyric_ids"]) & set(changed)
                                   or any(math.floor(row["start_s"] * fps) < scene["end_frame"]
                                          and row["end_s"] * fps > scene["start_frame"] for row in moved)]
    if updated == data:
        return result
    runner = Runner(root)
    backup = root / "edits" / f"storyboard-{run_id()}.json"
    backup.parent.mkdir(exist_ok=True)
    shutil.copy2(path, backup)
    atomic_json(path, updated)
    remember(root)
    runner.record_input("storyboard")
    runner.stale("render", "verify")
    result["backup"] = backup.relative_to(root).as_posix()
    return result


def remember(root):
    """絵コンテを合わせた時点の解析結果を残す（bytes のまま。sha256 で storyboard.json と結び付く）。"""
    target = root / SEEN
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(root / "analysis.json", target)
