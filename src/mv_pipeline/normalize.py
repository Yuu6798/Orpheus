"""Model-neutral alignment import and separately preserved manual edits."""
import copy

from .io import PipelineError


def alignment(base, imported):
    if imported["audio_sha256"] != base["audio"]["sha256"]:
        raise PipelineError("歌詞の同期結果は別の音源用です。現在の音源に対応する結果を指定してください。")
    offset = imported.get("offset_s")
    if not isinstance(offset, (int, float)):
        raise PipelineError("同期結果の時刻の補正量 offset_s を数値で指定してください（使用時刻 = モデルの時刻 + offset_s）。")
    tool = imported["tool"]
    if not tool.get("name") or not tool.get("version"):
        raise PipelineError("同期結果にツール名 tool.name と版 tool.version を記入してください。")
    result = copy.deepcopy(base)
    by_id = {x["id"]: x for x in result["lyrics"]}
    seen = set()
    for item in imported["lyrics"]:
        if item["id"] not in by_id or item["id"] in seen:
            raise PipelineError("同期結果に未登録または重複した歌詞 ID があります。")
        seen.add(item["id"])
        row = by_id[item["id"]]
        if item["text"] != row["text"]:
            raise PipelineError(f"歌詞 {item['id']} の本文が同期結果と一致しません。")
        source = item.get("timing_source", "model")
        if source not in {"model", "interpolated", "unknown"}:
            raise PipelineError("同期結果の timing_source には model、interpolated、unknown のいずれかを指定してください。")
        row.update(start_s=None if source == "unknown" else item["start_s"] + offset,
                   end_s=None if source == "unknown" else item["end_s"] + offset,
                   timing_source=source, review_status="unreviewed", confidence=None)
        if imported.get("confidence_definition") and source != "unknown":
            row["confidence"] = item.get("confidence")
    source = {"stage": "alignment", "tool": tool["name"], "version": tool["version"], "model": tool.get("model")}
    if source not in result["provenance"]:       # 同じ結果の取り込み直しで解析結果（とその sha256）を変えない
        result["provenance"].append(source)
    return result


def apply_edits(base, edits):
    result = copy.deepcopy(base)
    if edits["audio_sha256"] != base["audio"]["sha256"]:
        result["issues"].append({"code": "stale_edits", "target_id": None, "message": "別の音源に対する手直しです。現在の音源に合わせて編集し直してください。"})
        return result
    by_id = {x["id"]: x for x in result["lyrics"]}
    seen = set()
    for edit in edits.get("lyrics", []):
        key = edit["id"]
        if key in seen:
            raise PipelineError("手動編集した歌詞の ID が重複しています。")
        seen.add(key)
        if key not in by_id or by_id[key]["text"] != edit["text"]:
            result["issues"].append({"code": "stale_lyric_edit", "target_id": key, "message": f"歌詞 {key} が変わったため、手直しを適用しませんでした。"})
            continue
        by_id[key].update(start_s=edit["start_s"], end_s=edit["end_s"], timing_source="manual",
                          review_status="confirmed", confidence=None)
    if "sections" in edits:
        result["sections"] = copy.deepcopy(edits["sections"])
        for section in result["sections"]:
            section.update(source="manual", review_status="confirmed")
    return result
