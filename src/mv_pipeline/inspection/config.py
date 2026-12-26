"""設定（inspect/0.1）の読み込み・検証・既定値。

    {"schema_version": "inspect/0.1",
     "clips": [{"id": "cut07", "path": "clips/cut07.mp4", "frames": [0, 120], "origin": {"tool": "…", "job": "…"}}],
     "reference": [{"path": "sheets/front.png", "view": "front"}],
     "foreground": {"key": {"color": [0, 255, 0], "tolerance": 0.22, "softness": 0.12}},
     "thresholds": {"jump_min": 0.08}}

clips の代わりに "dance_spec": "spec.json" を書くと、dance の spec の performer.clips から、使っている区間だけを見る
（人物の切り抜きは spec の key を使い、見つけた所を performer.clips[i] と出力の秒に結び付ける）。
"""
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..io import PipelineError, RecoveryError, input_error, read_json_file, schema_error, schema_lines, sha256
from . import SCHEMA_VERSION

SCHEMA_PATH = Path(__file__).with_name("inspect.schema.json")

# しきい値はどれも仮の値（合成素材で決めた。最初の実作品で確かめて直す）。単位は docs/inspect.md の表。
THRESHOLDS = {
    "window_s": 0.5,           # 局所の基準（中央値）を取る前後の幅（秒）
    "spike_z": 6.0,            # 急変: 局所の中央値から MAD（×1.4826）の何倍離れたか
    "spike_ratio": 3.0,        # 急変: 局所の中央値の何倍か
    "pair_max_s": 2.0,         # 変わった絵が元に戻るのを探す長さ（秒）
    "return_ratio": 0.5,       # 戻ったとみなす差（入りの変化の何倍以下か）
    "min_segment_s": 0.25,     # 区間で見る信号（配色のずれなど）の最短（秒）
    "jump_min": 0.06,          # 連続性: 画の構造の差（各コマの平均を引いた明るさの差の平均。0..1）
    "flicker_min": 0.04,       # 連続性: 画面の明るさの平均の差（0..1）
    "dup_max": 0.0005,         # 連続性: 同じ絵とみなす前のコマとの差（0..1。圧縮した同じ絵は 0.00002 ほど）
    "dup_context": 4.0,        # 連続性: 周りの差が dup_max の何倍以上（動いている所）のときだけ「止まった」と読む
    "freeze_frames": 3,        # 連続性: 同じ絵がこのコマ数以上続いた所を「止まったコマ」にする（1 つだけの重複は周期の判定にだけ使う）
    "vanish_max_s": 0.5,       # 連続性: これより短く人物が消えた所（前後に人物がいる）
    "motion_min": 0.05,        # 動作: 動きの大きさの p95（体の高さ / コマ）
    "teleport_min": 0.06,      # 動作: 人物の重心の移動（体の高さ / コマ）
    "jitter_min": 0.006,       # 動作: 重心の 2 階差の RMS（体の高さ）
    "jitter_ratio": 1.3,       # 動作: 2 階差 / 1 階差 の中央値の比（なめらかな動きは 1 より小さい）
    "jitter_reversals": 0.5,   # 動作: 前のコマと逆向きに動いたコマの割合（毎コマ向きの入れ替わる揺れは 1 に近い。跳ねる動きは小さい）
    "shape_min": 0.12,         # 形状: 1 − IoU（輪郭を囲みの大きさと位置にそろえて比べる）
    "area_min": 0.18,          # 形状: |ln(面積の比)|（0.18 で約 1.2 倍）
    "fragment_max_s": 0.5,     # 形状: 人物の塊の数がこれより短く変わった所
    "palette_min": 0.15,       # 衣装: 人物の配色の前のコマとの距離（Bhattacharyya）
    "drift_min": 0.35,         # 衣装: 冒頭の配色からの距離（Bhattacharyya）
    "anchor_s": 0.5,           # 衣装: 冒頭の配色を取る長さ（秒）
    "ref_match_de": 18.0,      # 設定画: 設定画の色に入る色の差（ΔE。明るさの差は半分に数える）
    "ref_extra_de": 30.0,      # 設定画: どの色からもこれより遠い色を「設定画に無い色」と数える
    "ref_min_weight": 0.05,    # 設定画: 欠けを見る色の、設定画の中の割合の下限
    "ref_missing_ratio": 0.25, # 設定画: 割合が設定画のこの倍より少なければ欠け
    "ref_extra_min": 0.12,     # 設定画: 設定画に無い色がこの割合以上
    "plan_merge_s": 0.15,      # 修正計画: すき間がこれ以下の所は 1 つの区間にまとめる（間の短い良いコマを前後の生成し直しに挟まない）
    "plan_pad_frames": 2,      # 修正計画: 生成し直す区間を前後に広げるコマ数
}
# 任意の検査（extras に書いたときだけ動かす。動かさなかったことは報告に残る）
EXTRAS = ("ghost", "parts", "reference_shape")
EXTRA_THRESHOLDS = {
    "ghost": {"ghost_max": 0.12, "ghost_ratio": 0.45},           # 二重写し: 混ぜ合わせの残差の上限と、すぐ前後のコマの残差の何倍以下か
    "parts": {"part_min": 0.02, "part_blur_ratio": 0.6},         # 部位の拡大: 動きをならした構造の差の下限、細かさの比の上限
    "reference_shape": {},
}
VLM_DEFAULTS = {"every_s": 1.0, "max_frames": 24, "max_side": 768, "language": "ja", "layout": "single", "strip_frames": 5, "strip_gap_s": 0.085}
STRIP_MAX_SIDE = 1536      # 続きのコマを並べるとき（vlm.layout: strip）の、並べた画像の長辺の既定
DEFAULT_KEY = {"tolerance": 0.22, "softness": 0.12}    # dance の key と同じ既定値
ANALYSIS_WIDTH = 320


@dataclass
class Config:
    path: Path
    base: Path
    sha256: str
    raw: dict
    thresholds: dict
    checks: tuple
    analysis_width: int
    references: list = field(default_factory=list)
    clips: list = field(default_factory=list)       # clips の書き方のとき: [{id, path, rel, frames, origin, foreground}]
    dance_spec: Path | None = None
    origins: dict = field(default_factory=dict)
    foreground: dict | None = None                       # 全体の既定（None = 書いていない）
    vlm: dict = field(default_factory=dict)
    cues: dict | None = None                        # 全体の演出の時刻（cues.load の形。None = 書いていない）
    extras: tuple = ()                              # 任意の検査
    parts: list | None = None                       # 部位の箱（None = 人物の切り抜きから頭・上半身・下半身）
    notes: list = field(default_factory=list)       # 実行中に気づいた注意（報告に残す）

    def resolve(self, value):
        path = Path(value)
        return (path if path.is_absolute() else self.base / path).resolve()


@lru_cache(maxsize=1)
def _validator():
    import jsonschema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def _validate(raw, path=None):
    errors = sorted(_validator().iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        lines = schema_lines(errors)
        if any(e.validator == "oneOf" and not e.absolute_path for e in errors):
            lines.insert(0, "  clips と dance_spec のどちらか 1 つだけを書いてください")
        raise schema_error("inspect の設定の形が違います:\n" + "\n".join(lines), errors, path=path)


def normalize_foreground(value):
    """None / "none" / "program" / {"key": {...}} / {"box": [...]} / {"masks": …} / {"program": {...}} / {"estimate": …} → {"kind": …, …} か None。"""
    if value is None:
        return None
    if value == "none":
        return {"kind": "none"}
    if value == "program":
        return {"kind": "program"}
    if "masks" in value:
        spec = value["masks"] if isinstance(value["masks"], dict) else {"path": value["masks"]}
        return {"kind": "masks", **{k: v for k, v in spec.items() if not k.startswith("x_")}}
    if "program" in value:
        return {"kind": "program", **{k: v for k, v in value["program"].items() if not k.startswith("x_")}}
    if "estimate" in value:
        spec = value["estimate"] if isinstance(value["estimate"], dict) else {"method": value["estimate"]}
        return {"kind": "estimate", **{k: v for k, v in spec.items() if not k.startswith("x_")}}
    if "key" in value:
        key = value["key"]
        return {"kind": "key", "key": {"color": [float(c) for c in key["color"]],
                                       "tolerance": float(key.get("tolerance", DEFAULT_KEY["tolerance"])),
                                       "softness": float(key.get("softness", DEFAULT_KEY["softness"]))}}
    return {"kind": "box", "box": [float(v) for v in value["box"]]}


def _box_ok(box):
    return box[0] < box[2] and box[1] < box[3]


def _load_thresholds(raw, extras, path):
    thresholds = {**THRESHOLDS, **{k: v for extra in extras for k, v in EXTRA_THRESHOLDS[extra].items()}}
    unknown = sorted(set(raw.get("thresholds", {})) - set(thresholds))
    if unknown:
        raise PipelineError(f"知らないしきい値です: {unknown}（使える名前は docs/inspect.md の表）")
    for name, value in raw.get("thresholds", {}).items():
        try:
            valid = math.isfinite(value) and value > 0
        except OverflowError:
            valid = False
        if not valid:
            raise PipelineError(f"{path.name} のしきい値 {name} は有限の数で、0 より大きくしてください: {value}")
        thresholds[name] = float(value)
    for name in ("plan_pad_frames", "freeze_frames"):
        thresholds[name] = int(round(thresholds[name]))
    if thresholds["freeze_frames"] < 2:
        raise PipelineError("しきい値 freeze_frames は 2 以上にしてください（同じ絵が 2 コマ = 1 コマ止まる）")
    if thresholds["jitter_reversals"] > 1:
        raise PipelineError("しきい値 jitter_reversals は 0 より大きく 1 以下にしてください")
    return thresholds


def _validate_foregrounds(config, raw):
    for box_owner in [config.foreground] + [normalize_foreground(c.get("foreground")) for c in raw.get("clips", [])]:
        if box_owner and "box" in box_owner and not _box_ok(box_owner["box"]):
            raise PipelineError(f"foreground の box は [x0, y0, x1, y1] で x0 < x1・y0 < y1 にしてください: {box_owner['box']}")
        if box_owner and box_owner["kind"] == "estimate" and (box_owner["method"] == "grabcut") != ("box" in box_owner):
            raise PipelineError("foreground.estimate の box は、method が grabcut のときに必ず書き、motion では書きません")
        if box_owner and box_owner["kind"] == "masks" and not config.resolve(box_owner["path"]).exists():
            raise PipelineError(f"foreground.masks が見つかりません: {box_owner['path']}")
    if config.foreground and config.foreground["kind"] == "masks" and len(raw.get("clips", [])) != 1:
        raise PipelineError("foreground.masks は、動画が 2 本以上か dance_spec のときは clips[].foreground に書いてください（マスクは動画ごとに違うため）")


def _load_references(config, raw):
    for item in raw.get("reference", []):
        if "box" in item and not _box_ok(item["box"]):
            raise PipelineError(f"reference の box は [x0, y0, x1, y1] で x0 < x1・y0 < y1 にしてください: {item['box']}")
        file = config.resolve(item["path"])
        if not file.is_file():
            raise PipelineError(f"設定画が見つかりません: {item['path']}")
        entry = {"path": file, "rel": item["path"], "view": item.get("view"), "box": item.get("box"),
                 "background": item.get("background", "auto"),
                 "key": normalize_foreground({"key": item["key"]})["key"] if "key" in item else None,
                 "split": item.get("split"), "mask": None}
        if item.get("background") == "mask" or "mask" in item:
            if "mask" not in item or "key" in item or item.get("background", "mask") != "mask":
                raise PipelineError(f"設定画の mask は、人物が白のマスク画像のパスです（background は mask、key とは併用しない）: {item['path']}")
            entry["mask"] = config.resolve(item["mask"])
            if not entry["mask"].is_file():
                raise PipelineError(f"設定画のマスクが見つかりません: {item['mask']}")
        config.references.append(entry)


def _load_clips(config, raw, read_cues, path):
    seen = set()
    for item in raw["clips"]:
        file = config.resolve(item["path"])
        if not file.is_file():
            raise PipelineError(f"動画が見つかりません: {item['path']}")
        clip_id = item.get("id") or file.stem
        if clip_id in seen:
            raise PipelineError(f"clips の id が重なっています: {clip_id}（id を書き分けてください）")
        seen.add(clip_id)
        frames = item.get("frames")
        if frames is not None and not frames[0] < frames[1]:
            raise PipelineError(f"clips[].frames は [開始, 終了) で開始 < 終了にしてください: {frames}")
        config.clips.append({"id": clip_id, "path": file, "rel": item["path"], "frames": frames, "origin": item.get("origin"),
                             "foreground": normalize_foreground(item.get("foreground")),
                             "cues": read_cues(item["cues"], f"{path.name} ({clip_id})") if "cues" in item else config.cues})


def load(path):
    path = Path(path)
    raw = read_json_file(path, f"inspect の設定が見つかりません: {path}", f"inspect の設定が JSON として読めません（{path.name}）")
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise input_error(f"inspect の設定の schema_version は {SCHEMA_VERSION!r} にしてください",
                          kind="json", path=path, field="/schema_version", code="SCHEMA_ERROR")
    _validate(raw, path=path)
    extras = tuple(raw.get("extras", ()))
    if "parts" in raw and "parts" not in extras:
        raise PipelineError('parts（部位の箱）は extras に "parts" を書いたときに使います')
    thresholds = _load_thresholds(raw, extras, path)
    from . import cues as cue_times
    from .part_specs import load_specs

    def read_cues(spec, owner):
        try:
            return cue_times.load(spec, resolved.parent)
        except RecoveryError:
            raise
        except PipelineError as error:
            raise PipelineError(f"{owner}: {error}") from error

    resolved = path.resolve()
    config = Config(path=resolved, base=resolved.parent, sha256=sha256(resolved), raw=raw, thresholds=thresholds,
                    checks=tuple(raw["checks"]) if "checks" in raw else ("continuity", "motion", "shape", "costume"),
                    analysis_width=int(raw.get("analysis_width", ANALYSIS_WIDTH)),
                    origins=dict(raw.get("origins", {})), foreground=normalize_foreground(raw.get("foreground")),
                    vlm={**VLM_DEFAULTS, **({"max_side": STRIP_MAX_SIDE} if raw.get("vlm", {}).get("layout") == "strip" else {}), **{k: v for k, v in raw.get("vlm", {}).items() if not k.startswith("x_")}},
                    cues=read_cues(raw.get("cues"), path.name), extras=extras, parts=load_specs(raw.get("parts"), resolved.parent))
    _validate_foregrounds(config, raw)
    _load_references(config, raw)
    if "dance_spec" in raw:
        config.dance_spec = config.resolve(raw["dance_spec"])
        if not config.dance_spec.is_file():
            raise PipelineError(f"dance の spec が見つかりません: {raw['dance_spec']}")
        return config
    if config.origins:
        raise PipelineError("origins は dance_spec と使います（clips では clips[].origin に書いてください）")
    _load_clips(config, raw, read_cues, path)
    return config
