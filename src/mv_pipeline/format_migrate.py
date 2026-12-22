"""古い版の JSON を今の版へ、名乗る欄を `schema_version` へそろえた写しを作る（`mv formats migrate`。docs/formats.md）。

- 元のファイルは書き換えない。新しいファイルへ書く。
- 版を上げるときは、実際の読み込みを両方に通し、読んだ後の値が 1 つも変わらないことを確かめてから書く。変わる欄があれば、
  その欄を示して止める（黙って絵を変えない）。
- 写した先で失われる・変わるものは報告に書く。実行の記録や、SHA-256 で他のファイルと結び付いた記録は移さない。
"""
from __future__ import annotations

import copy
from pathlib import Path

from . import format_id
from .io import PipelineError, atomic_json, read_json, sha256

SCHEMA = "orpheus-format-migration/0.1"
KEY = "schema_version"
# 欄の名前だけをそろえられる story の記録。読む側は format_id で両方を読む
RENAMABLE = ("story-board", "story-music", "story-structure", "story-ticks", "story-kanji", "story-shot-changes")
REFUSED = {
    "terpsichore-job": "古い版は従来の計算で動く。版だけを上げると動きが変わるので、設定の写しを作って結果を見比べてください",
    "orpheus-archive": "索引の SHA-256 で退避の一式と結び付いています。変えると照合も整理もできなくなります",
    "orpheus-plan": "退避の索引の一部です。新しい計画は mv archive plan で作り直してください",
    "orpheus-song-history": "履歴の一式の中にある目録です。中身だけを直すと照合に合わなくなります",
}
RECORD = "実行の記録か、別のファイルと SHA-256 で結び付いた記録です。書き換えると証拠でなくなるので移しません"


def _plain(data, target):
    return {**data, KEY: target}


def _dance_01(data, target):
    """0.1 の歌詞の層（back・band）と、書かないと切る cover_rotation を、今の書き方にする。"""
    data = _plain(data, target)
    lyrics = dict(data.get("lyrics", {}))
    layers = {name: lyrics.pop(name) for name in ("back", "band") if name in lyrics}
    if layers:                                                              # 0.1 は書いた順によらず back → band の順に描く
        lyrics["layers"] = {name: layers.get(name, {}) for name in ("back", "band")}
        data["lyrics"] = lyrics
    data["camera"] = {"cover_rotation": False, **data.get("camera", {})}
    return data


def _fx_shot():
    from .fx import spec
    return spec.SCHEMA_VERSION, set(spec._SCHEMAS), lambda raw, base: spec.parse_spec(raw, base).data, {}


def _fx_timeline():
    from .fx import sequence_spec
    return (sequence_spec.SCHEMA_VERSION, set(sequence_spec._SCHEMAS),
            lambda raw, base: sequence_spec.parse_timeline(raw, base).data, {})


def _dance_shot():
    from .dance import spec
    return spec.SCHEMA_VERSION, set(spec._SCHEMAS), lambda raw, base: spec.parse_spec(raw, base).data, {spec.SCHEMA_V01: _dance_01}


LADDERS = {"fx-shot": _fx_shot, "fx-timeline": _fx_timeline, "dance-shot": _dance_shot}


def _differences(before, after, path=""):
    """読んだ後の値が違う欄。"""
    if isinstance(before, dict) and isinstance(after, dict):
        return [row for key in sorted(set(before) | set(after))
                for row in _differences(before.get(key), after.get(key), f"{path}.{key}" if path else key)]
    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)) and len(before) == len(after):
        return [row for index, pair in enumerate(zip(before, after, strict=True)) for row in _differences(*pair, f"{path}[{index}]")]
    return [] if before == after else [path]


def _upgrade(family, name, data, base):
    current, known, read, functions = LADDERS[family]()
    if name == current:
        raise PipelineError(f"すでに今の版です: {name}")
    if name not in known:
        raise PipelineError(f"知らない版です: {name}（読める版: {sorted(known)}）")
    migrated = functions.get(name, _plain)(copy.deepcopy(data), current)
    before, after = read(data, base), read(migrated, base)
    changed = [path for path in _differences(before, after) if path != "source_schema"]     # 元の版の控えは変わって当然
    if changed:
        raise PipelineError(f"{current} へ移すと、読んだ後の値が変わる欄があります: {changed[:12]}。元の版のまま使うか、該当の欄を直してください")
    lost = ["描画の記録 timeline.json が dance-timeline/0.2 になる（0.1 の設定では 0.1）"] if name == "dance-shot/0.1" else []
    return migrated, current, [{"field": KEY, "before": name, "after": current}], lost


def _rename(key, name, data):
    from .story.common import intact, seal
    migrated = {KEY if field == key else field: value for field, value in data.items() if field != "digest"}
    changes = [{"field": key, "before": key, "after": KEY}]
    if "digest" not in data:
        return migrated, name, changes, []
    if not intact(data):
        raise PipelineError("記録の指紋（digest）が中身と合いません。元の記録を確かめてください")
    migrated = seal(migrated)
    changes.append({"field": "digest", "before": data["digest"], "after": migrated["digest"]})
    return migrated, name, changes, ["指紋（digest）が新しくなるので、元の指紋を指す記録（親・差分・検査結果・書き出し）とは結び付かない"]


def convert(data, base):
    """(写し, 新しい名前, 変えた欄, 往復できない点)。base は相対パスの起点。"""
    found = format_id.identify(data)
    if found is None:
        raise PipelineError("形式の名前（schema_version など）がありません。版の無い設定は移す対象にできません（一覧は orpheus formats）")
    key, name = found
    family = format_id.split(name)[0]
    if family in REFUSED:
        raise PipelineError(f"{name} は移せません。{REFUSED[family]}")
    if family in LADDERS:
        return _upgrade(family, name, data, base)
    if key != KEY and family in RENAMABLE:
        return _rename(key, name, data)
    if key == KEY:
        raise PipelineError(f"{name} は、移す先の版がありません（一覧は orpheus formats）")
    raise PipelineError(f"{name} は移せません。{RECORD}")


def migrate(source, out):
    """写しを out へ書き、報告を返す。相対パスを含む設定は、参照が切れないよう同じフォルダーにだけ書ける。"""
    source, out = Path(source).resolve(), Path(out).resolve()
    if not source.is_file():
        raise PipelineError(f"ファイルが見つかりません: {source}")
    if out.exists():
        raise PipelineError(f"出力先が既にあります。別の名前にしてください: {out}")
    data = read_json(source)
    migrated, name, changes, lost = convert(data, source.parent)
    if format_id.split(name)[0] in LADDERS and out.parent != source.parent:
        raise PipelineError("設定の中の相対パスが切れないよう、元と同じフォルダーの新しい名前へ書いてください")
    atomic_json(out, migrated)
    return {"schema_version": SCHEMA, "source": str(source), "source_sha256": sha256(source), "out": str(out), "out_sha256": sha256(out),
            "from": format_id.format_name(data), "to": name, "changes": changes, "not_round_trippable": lost}


def identify_file(path):
    """ファイルが名乗る形式と、移せるかどうか。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise PipelineError(f"ファイルが見つかりません: {path}")
    data = read_json(path)
    found = format_id.identify(data)
    result = {"path": str(path), "key": found and found[0], "format": found and found[1], "migration": None}
    try:
        _, name, _, lost = convert(data, path.parent)
    except PipelineError as error:
        return {**result, "reason": str(error)}
    return {**result, "migration": {"to": name, "not_round_trippable": lost}}
