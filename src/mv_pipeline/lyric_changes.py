"""歌詞の差し替えで時刻を引き継ぐ照合（mv update-lyrics）と、絵コンテの付け替え（mv rebase-storyboard）。

行は番号ではなく本文の並びで照合する。同じ本文が並びの順に残っていれば ID と時刻を引き継ぎ、行を足しても消しても後ろの時刻は消えない。
繰り返しの歌詞の数が変わったときは、どの回が増減したかを本文だけでは決められないので、確かめる行として知らせる。
"""
import copy
import difflib
import math
import re
import shutil
import sys
from collections import Counter

from . import validate
from .io import atomic_json, input_error, read_json, sha256
from .runner import Runner, run_id

REPORT = "work/lyrics-update.json"
SEEN = "work/storyboard.analysis.json"          # 絵コンテを取り込んだときの解析結果（付け替えで変わった所を示すため）


def _row(key, text):
    return {"id": key, "text": text, "alignment_text": text, "start_s": None, "end_s": None,
            "timing_source": "unknown", "review_status": "unreviewed", "confidence": None}


def _new_ids(rows, last):
    """今までに使っていない lyric-NNN。"""
    number = max((int(m[1]) for row in rows if (m := re.fullmatch(r"lyric-([0-9]+)", row["id"]))), default=0)
    number = max(number, last)
    while True:
        number += 1
        yield f"lyric-{number:03d}"


def last_number(root):
    """このプロジェクトで今までに使った lyric-NNN の最大の番号。

    消した行の番号を新しい行に使うと、前の行を指していた絵コンテや手直しが、黙って無関係な行を指す。前回の更新の記録があれば
    それと今の JSON から決める。記録の無い古いプロジェクトでは、残っている記録を全部見て大きい側に決める（番号は飛んでもよい）。
    """
    path = root / REPORT
    record = read_json(path) if path.is_file() else {}
    known = record.get("last_number") if isinstance(record, dict) else None
    known = known if type(known) is int and known >= 0 else None
    patterns = ["*.json", "edits/timings.json", "work/analysis.raw.json"]
    if known is None:
        patterns += ["edits/*.json", "work/*.json", "work/brief/*.json", "runs/*/*.json"]
    # 形式ごとに読まず、文字として探す。壊れた古い記録からも番号は拾える
    numbers = [int(m) for pattern in patterns for file in root.glob(pattern)
               for m in re.findall(rb"\blyric-([0-9]{1,9})\b", file.read_bytes())]
    if known is None:
        # 以前の版は行の番号をそのまま ID にしていたので、前の歌詞の行数までは使った番号とみなす
        numbers += [sum(1 for line in file.read_bytes().splitlines() if line.strip()) for file in root.glob("edits/lyrics-*.txt")]
    return max([known or 0, *numbers])


def match(rows, texts, last=0):
    """(新しい行, 照合の記録)。本文が同じ行はそのまま、同じ数の行が書き換わった所は ID だけ、ほかは last より後の新しい ID にする。"""
    before = [row["text"] for row in rows]
    ids = _new_ids(rows, last)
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


def scenes_to_review(root, rows, changed):
    """現在の絵コンテで、変わった歌詞か、もう無い歌詞を指しているシーン {シーンの ID: [歌詞の ID]}。絵コンテが無ければ空。"""
    path = root / "storyboard.json"
    if not path.is_file():
        return {}
    data = read_json(path)
    changed, present = set(changed), {row["id"] for row in rows}
    scenes = data.get("scenes", []) if isinstance(data, dict) else []
    return {scene["id"]: hit for scene in scenes
            if isinstance(scene, dict) and (hit := [key for key in scene.get("lyric_ids", []) if key in changed or key not in present])}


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
    before = (a if digest == data["analysis_sha256"] else
              read_json(seen) if seen.is_file() and sha256(seen) == data["analysis_sha256"] else None)
    updated["analysis_sha256"] = digest
    validate.storyboard(updated, a, digest, path=path)
    result = {"status": "unchanged" if updated == data else "rebased", "dropped": missing, "review_scenes": None,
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
    else:
        print("絵コンテを作ったときの解析結果が残っていないので、変わった所を示せません。すべてのシーンの歌詞を見直してください。", file=sys.stderr)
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
    """今の解析結果が絵コンテと結び付いていれば残す（bytes のまま。sha256 で storyboard.json と結び付く）。解析結果を書き換える前にも呼ぶ。"""
    target = root / SEEN
    path, current = root / "storyboard.json", root / "analysis.json"
    if not path.is_file() or not current.is_file():
        return
    data = read_json(path)
    if not isinstance(data, dict) or data.get("analysis_sha256") != sha256(current):
        return
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(current, target)
