"""どの検査を見て、どれを見ていないか（`mv gate check` の報告の `coverage`・`requirements`）。

検査は 2 種類ある。いつも行を出すもの（材料が無ければ「未実施」）と、gate.json に鍵を書いたときだけ行を出すもの。後者を書き忘れても
報告に何も出ないと、見ていないことに気づけないので、書いていない検査も「未記載」として必ず報告に載せる（合否は変えない）。

合否を厳しくするのは、頼んだときだけ:
- strict: 行のある検査に「未実施」が 1 つでもあれば不合格にする。
- require: 名指しした検査が「未実施」か「未記載」なら不合格にする。"all" は全部の検査。
- fail_on_warn: 名指しした検査の「要確認」を不合格にする。"all" は全部の検査。
名前は KEYS の鍵（lyric_time など）か、報告の検査の名前（歌詞の時刻 など）。
"""
from ..io import PipelineError

# 鍵: (検査の名前, gate.json のどの欄が要るか, 書いたときだけの検査か)
KEYS = {
    "lyric_time": ("歌詞の時刻", "measured_lines", False),
    "confirmed": ("確認済みの時刻", "confirmed", False),
    "faces": ("字と顔", "faces", False),
    "ui": ("UI 枠", "timeline", False),
    "jitter": ("揺れ", "tracks", False),
    "seams": ("つなぎ目", "poses", False),
    "overlap": ("字の重なり", "timeline", False),
    "beats": ("拍", "beats", False),
    "export": ("書き出し", "video", False),
    "flash": ("明滅", "flash", True),
    "tail": ("音の終わり", "tail", True),
    "face_cut": ("顔の見切れ", "face_cut", True),
    "overlay": ("重ねの字と顔", "overlay", True),
    "beat_sync": ("歌詞・明滅と拍", "beat_sync", True),
}
NAMES = {name: key for key, (name, _, _) in KEYS.items()}


def names(value, where):
    """名指しの並び（"all"・コンマ区切りの文字列・並び）を KEYS の鍵の並びにする。"""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) for v in value):
        raise PipelineError(f"{where} は検査の名前の並びか \"all\" にしてください: {value!r}")
    items = [part.strip() for v in value for part in v.split(",") if part.strip()]
    if "all" in items:
        return list(KEYS)
    found = [NAMES.get(item, item) for item in items]
    unknown = [item for item in found if item not in KEYS]
    if unknown:
        raise PipelineError(f"{where} に知らない検査があります: {', '.join(unknown)}（使えるのは all・{'・'.join(KEYS)}）")
    return list(dict.fromkeys(found))


def settings(config, strict=False, require=None, fail_on_warn=None):
    """gate.json の strict・require・fail_on_warn に、コマンドの指定を足したもの。何も無ければ None。"""
    written = config.get("strict", False)
    if not isinstance(written, bool):
        raise PipelineError("strict は true か false にしてください（引用符なし）")
    wanted = names(config.get("require"), "require") + names(require, "--require")
    warned = names(config.get("fail_on_warn"), "fail_on_warn") + names(fail_on_warn, "--fail-on-warn")
    if not (written or strict or wanted or warned):
        return None
    return {"strict": bool(written or strict), "require": list(dict.fromkeys(wanted)), "fail_on_warn": list(dict.fromkeys(warned))}


def coverage(checks):
    """見た検査・材料が無くて見ていない検査・gate.json に書いていない検査。"""
    status = {NAMES.get(c["check"], c["check"]): c["status"] for c in checks}
    return {"done": [key for key in KEYS if status.get(key) not in (None, "skip")],
            "skipped": [{"key": key, "check": KEYS[key][0], "needs": KEYS[key][1]} for key in KEYS if status.get(key) == "skip"],
            "not_configured": [{"key": key, "check": KEYS[key][0], "needs": KEYS[key][1]} for key in KEYS if key not in status]}


def unmet(checks, wanted):
    """求めた条件を満たさない検査 [{"key", "check", "reason"}]。"""
    status = {NAMES.get(c["check"], c["check"]): c["status"] for c in checks}
    out = []
    for key, (name, _, _) in KEYS.items():
        state = status.get(key)
        if state is None and key in wanted["require"]:
            out.append({"key": key, "check": name, "reason": "必須にした検査が gate.json に書かれていません"})
        elif state == "skip" and (wanted["strict"] or key in wanted["require"]):
            out.append({"key": key, "check": name, "reason": "材料が無く見ていません"})
        elif state == "warn" and key in wanted["fail_on_warn"]:
            out.append({"key": key, "check": name, "reason": "要確認を不合格にする指定です"})
    return out
