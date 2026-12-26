"""`mv fx quick IMAGE OUTDIR`: 一枚絵から、そのまま描ける fx の一式を既存の部品で組む。

書くもの（OUTDIR）: 元画像の写し（image.<拡張子>）・ショットの spec（shot.json。fx-shot/0.3）・timeline（timeline.json。
fx-timeline/0.2）・hooks（hooks.py。fx.impact・accent の部品）・plan.md（変えるとよい所と次のコマンド）・記録 quick.json と
作業記録の下書き log.md（実行のたびに足す）。`--preview` で半分の大きさのコマの一覧 preview.jpg を 1 枚、`--render` で本番の
動画（`mv fx timeline render` と同じ run）・確認の画像と要約（check.jpg・check.json。quick_check）・検品の設定 inspect.json を足す。
下見がある出力先では `--render` で下見も更新する。入力と下見の画像が前回と同じなら描き直さない。

既定の構成（点の無いものは飛ばす）:

    寄り（--focus）→ 線に沿って移る（--path）→ 山場（--impact: 閃光・揺れ・火花・衝撃の輪）→ 全景へ連続で引く → 暗転

--impact が無ければ静かな型（閃光・輪・火花・揺れは使わず、寄りの点にやわらかい光が差して薄れる）。カメラのキーは
camera.curve: smooth（速さが続く曲線）でつなぎ、寄り・移動・引きに緩急を付ける（段の境で止まらず、向きも急に返さない）。
山場の後の引きは、頭の 1 秒ほどで一気に引き、あとはゆっくり全景へ。寄りの点のまわり（顔ほど。--focus-radius）が
画面の端で切れたまま続く秒を段ごとに数え（edge_times）、EDGE_LIMIT_S（0.4 秒）を超える段があれば、線の間の zoom・移る速さ・
画面の取り方を順に変えた形を試し、収まらなければ warnings と plan.md に直し方を書く。

守ること:
- カメラは camera.frame: source・clamp・plate: full（元画像の全体が板で、寄っても元画像の画素から引く）。
- 寄りは元画像の画素を MAX_MAGNIFICATION（1.5）倍まで。超える --zoom はそこで止めて warnings に書く。
- 同じ絵の違う寄りをクロスフェードでつながない（1 本の spec の、途切れないカメラで動かす。つなぎは頭の black だけ）。
- 明滅は山場の閃光の 1 回だけ（1 秒に 3 回以下）。
- マスクも深度も使わない。カメラのキーは、どれも視野が画像の中に収まる所に置く（寄りの段のキーは端から KEY_MARGIN 内側。
  キーの間で曲線が外へ出る所は camera の clamp が止める）。

引数は前の呼び出しの値を引き継ぐ（quick.json の args）。書いた引数だけを置き換え、点は "none" で外す。
手で直したファイルは守る: 引数が前と同じ（か点や大きさの指定なし）なら今のファイルをそのまま使う（--preview・--render だけ
やり直せる）。ただし参照中の画像の写しが元画像と違えば描画前に止める。
違う引数で作り直すときに手で直したファイルがあれば止まる（--force で上書き）。
"""
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from ..io import PipelineError, atomic_image, atomic_json, input_error, read_json, read_json_file, sha256
from ..publish import stage_outputs
from .quick_layout import (
    CLEAR,
    DEFAULT_FPS,
    DEFAULT_SECONDS,
    EDGE_LIMIT_S,
    FOCUS_RADIUS,
    MAX_MAGNIFICATION,
    OPEN_S,
    PHASE_NAMES,
    compose,
    default_size,
    edge_times,
    fmt,
)
from .timeline import frame_count

RECORD = "quick.json"
RECORD_SCHEMA = "fx-quick/0.1"
SPEC, TIMELINE, HOOKS, PLAN, INSPECT, PREVIEW = "shot.json", "timeline.json", "hooks.py", "plan.md", "inspect.json", "preview.jpg"
FLASH_WINDOW_S = 0.30           # 閃光の窓（impact.flash の既定）
SHAKE_S = 0.5                   # 揺れの長さ（impact.shake の既定）
END_SKIP = 0.2                  # 暗転の終わりのこの秒は、止まったコマを数えない（黒に近い同じ絵が続くのは演出どおり）
# 閃光の強さ: 山場の画面の平均の明るさ（0..255）が LUMA_DARK 以下なら FLASH_DARK、LUMA_BRIGHT 以上なら FLASH_BRIGHT（間は直線）。
# 閃光は画を白へ寄せるので、山の所では画の濃淡が (1 − 強さ) 倍になる。明るい絵は明るさがあまり増えずに濃淡だけが減るので弱くする
FLASH_DARK, FLASH_BRIGHT = 0.65, 0.3
LUMA_DARK, LUMA_BRIGHT = 60.0, 180.0
GLINT_FACE = 150.0              # impact.glint の既定の大きさが合う、寄りの点のまわりの半径（素材の幅を 1920 とした画素）
EMBERS_PER_SIDE = 64            # 任意の火の粉の数: 全景で画面に見える絵の下の端の長さが、画面の短い辺 1 つ分あたりの数
QUIET_LIGHT, QUIET_LIGHT_R = 0.12, 2.2   # 静かな型の光の強さと半径（寄りの点のまわりの半径の倍）
EXTENSIONS = {".png": ".png", ".jpg": ".jpg", ".jpeg": ".jpg", ".webp": ".webp"}


# ---- 書くもの ------------------------------------------------------------------------------------

HOOKS_TEMPLATE = '''"""mv fx quick が書いた hooks（uv run mv fx timeline render timeline.json --hooks hooks.py）。

変えてよいのは下の定数と「任意」の行。時刻は timeline の秒、点は元画像の正規化座標（0..1。mv fx guides で読む）。
IMPACT_T はカメラが山場に着く秒（shot.json の camera.keys と同じ）。秒を変えるなら mv fx quick を --impact-at 付きでやり直す。
IMPACT が None（山場の無い絵）なら静かな型: 閃光・輪・火花・揺れは使わず、寄りの点にやわらかい光（LIGHT）が差して薄れるだけ。
mv fx quick をやり直して変わるのは定数の値だけで、ほかの行（「任意」の行も）はどの引数でも同じ文字列。やり直した後に任意の
演出を戻すなら、同じ行の頭の "# " を外す置き換えをもう一度すればよい（秒と大きさは定数の側にある）。
部品は mv_pipeline/fx/impact.py（火花・輪・閃光・揺れ・閃き・暗転）と fire・sky・accent（docs/fx.md の hooks の節）。
"""
from mv_pipeline.fx import accent, fire, impact  # noqa: F401  # （fire は下の任意の行で使う）

{constants}


def shot(img, t, view):
    if IMPACT is not None:
        point = view.point(*IMPACT)
        if RING > 0:        # 地面を走る輪。山場の点が地面でなければ RING = 0
            impact.ring(img, t, IMPACT_T, point, k=view.px * RING)
        if SPARKS > 0:
            impact.burst(img, t, IMPACT_T, point, k=view.px, n=SPARKS, seed=7)
    elif LIGHT > 0:         # 静かな型: 寄りの点にやわらかい光がゆっくり差し、引くと薄れる（閃光の代わりの控えめな変化）
        accent.warm_light(img, view.base(*SOURCE), t, {{"x": FOCUS[0] * SOURCE[0], "y": FOCUS[1] * SOURCE[1], "rx": LIGHT_R,
                          "ry": LIGHT_R, "amt": [[0.0, 0.0], [LIGHT_T[0], LIGHT], [LIGHT_T[1], 0.4 * LIGHT]], "flick": 0.0,
                          "col": [255, 214, 170]}})
    # 任意: 寄りの点の閃き（FOCUS を目に合わせる。目ごとに呼んでもよい）
    # impact.glint(img, *view.point(*FOCUS), t, GLINT_T, k=view.px * GLINT_K)
    # 任意: 絵の下の端から舞い上がる火の粉（火のある絵に。大きさは画面の短い辺 1080 の画素で書き、画面に合わせる）
    # fire.embers(img, lambda u: view.point(0.1 + 0.8 * u, 0.98), t, 5, EMBERS, 2.5, life=(1.0, 2.4), vy=(100, 300), size=(2.0, 3.6), k=min(img.shape[:2]) / 1080)
    return img


def final(img, t, ctx):
    if IMPACT is not None:
        img = impact.shake(img, t, IMPACT_T, SHAKE)
        impact.flash(img, t, IMPACT_T, FLASH)
    return impact.fade(img, t, END_T, FADE_S)
'''


def _point_text(point):
    return "None" if point is None else f"({point[0]:.4g}, {point[1]:.4g})"


def flash_strength(luma):
    """山場の画面の平均の明るさ luma（0..255。None なら中ほどの 120）→ 閃光の強さ（明るい絵ほど弱い。小数 2 桁）。"""
    luma = 120.0 if luma is None else float(luma)
    x = min(max((luma - LUMA_DARK) / (LUMA_BRIGHT - LUMA_DARK), 0.0), 1.0)
    return round(FLASH_DARK + (FLASH_BRIGHT - FLASH_DARK) * x, 2)


def view_luma(gray, box):
    """元画像の明るさ（uint8 の 2 次元。縮めたものでよい）の、正規化座標の箱 box の中の平均（0..255）。"""
    height, width = gray.shape
    x0, x1 = int(math.floor(box[0] * width)), int(math.ceil(box[2] * width))
    y0, y1 = int(math.floor(box[1] * height)), int(math.ceil(box[3] * height))
    part = gray[max(0, y0):max(y0 + 1, min(height, y1)), max(0, x0):max(x0 + 1, min(width, x1))]
    return float(part.mean()) if part.size else float(gray.mean())


def hooks_values(layout, image_size, size, luma=None):
    """hooks.py の定数（名前 → 値）。閃光は山場の画面の明るさ luma、閃きは寄りの点のまわりの半径、火の粉は画面に合わせる。
    静かな型の光は、zoom がいちばん寄った秒にいちばん強く、全景に着く秒に 4 割まで薄れる。"""
    face = layout["focus_radius"] * min(image_size) * 1920.0 / image_size[0]       # 素材の幅を 1920 とした画素（view.px の単位）
    spawn = 0.8 * layout["cover"] * image_size[0]          # 全景の画面での、火の粉の生まれる線（絵の幅の 0.1〜0.9）の長さ
    peak = max(layout["keys"], key=lambda key: key["zoom"])["t"]
    return {"FLASH": flash_strength(luma), "GLINT_T": round(max(0.6, 0.6 * layout["phases"]["close"][1]), 2),
            "GLINT_K": round(face / GLINT_FACE, 2), "EMBERS": int(min(240, max(16, round(EMBERS_PER_SIDE * spawn / min(size))))),
            "LIGHT": QUIET_LIGHT, "LIGHT_T": (round(max(peak, OPEN_S + 1.0), 2), round(layout["phases"]["pull"][1], 2)),
            "LIGHT_R": round(QUIET_LIGHT_R * layout["focus_radius"] * min(image_size), 1)}


def hooks_source(layout, image_size, size, luma=None):
    phases = layout["phases"]
    values = hooks_values(layout, image_size, size, luma)
    bright = "" if luma is None or layout["impact"] is None else f"山場の画面の明るさ {luma / 255:.2f} に合わせた値で、"
    rows = [("IMPACT", _point_text(layout["impact"]), "山場の点（--impact）。None なら山場の演出なし"),
            ("IMPACT_T", repr(phases["impact"]), "山場の秒"),
            ("FLASH", repr(values["FLASH"]), f"閃光の強さ（0..1。0 で無し。{bright}明るい絵ほど弱い。明滅はこの 1 回だけ）"),
            ("SHAKE", "0.012", "揺れの幅（画面の短い辺の割合。0 で無し）"),
            ("SPARKS", "200", "一斉に飛ぶ火花の数（0 で無し）"),
            ("RING", "1.0", "衝撃の輪の大きさの倍率（0 で無し）"),
            ("FOCUS", _point_text(layout["start"]), "寄りの点（静かな型の光と任意の閃きに使う）"),
            ("GLINT_T, GLINT_K", f"{values['GLINT_T']!r}, {values['GLINT_K']!r}",
             "任意の閃きの秒と大きさの倍率（寄りの点のまわりの半径に合わせた値）"),
            ("EMBERS", repr(values["EMBERS"]), "任意の火の粉の数（全景で画面に入る絵の下の端の長さに合わせた数）"),
            ("LIGHT", repr(values["LIGHT"]), "静かな型（IMPACT が None）の光の強さ（0.3 ほどまで。0 で無し）"),
            ("LIGHT_T, LIGHT_R", f"{values['LIGHT_T']!r}, {values['LIGHT_R']!r}",
             "光がいちばん強い秒と 4 割まで薄れる秒・光の半径（元画像の画素）"),
            ("SOURCE", f"({image_size[0]}, {image_size[1]})", "元画像の大きさ（画素。光の位置と半径の基準）"),
            ("END_T, FADE_S", f"{layout['seconds']!r}, {layout['fade_s']!r}", "終わりの秒と暗転の長さ")]
    width = max(len(f"{name} = {value}") for name, value, _ in rows) + 2
    constants = "\n".join(f"{name} = {value}".ljust(width) + f"# {note}" for name, value, note in rows)
    return HOOKS_TEMPLATE.format(constants=constants)


def spec_data(layout, base, size, fps, image_size):
    return {"schema_version": "fx-shot/0.3", "output": {"width": size[0], "height": size[1], "fps": fps, "crf": 18},
            "duration_s": layout["seconds"], "seed": 7, "assets": {"base": base},
            "camera": {"frame": "source", "clamp": True, "plate": "full", "curve": "smooth", "keys": layout["keys"]},
            "x_quick": {"by": "mv fx quick", "image": list(image_size), "phases": layout["phases"],
                        "zoom_close": round(layout["close"], 4), "magnification_close": layout["magnification"],
                        "magnification_limit": MAX_MAGNIFICATION}}


def timeline_data(layout, size, fps):
    return {"schema_version": "fx-timeline/0.2", "output": {"width": size[0], "height": size[1], "fps": fps, "crf": 18},
            "duration_s": layout["seconds"], "look": {"vignette": {"amount": 0.22}},
            "shots": [{"spec": SPEC, "start": 0, "transition_in": {"type": "black", "duration_s": OPEN_S}}]}


def plan_text(layout, image_size, size, fps, args_text, base, values=None):
    p, keys = layout["phases"], layout["keys"]
    values = values or hooks_values(layout, image_size, size)
    quiet = p["impact"] is None
    steps = [f"寄り {p['close'][0]:.1f}–{p['close'][1]:.1f} 秒（{fmt(layout['start'])}"
             f"{'。点の指定なし: 絵の上寄りの中央' if layout['default_focus'] else ''}・zoom {layout['close']:.2f} = 元画像の画素の"
             f" {layout['magnification']:.2f} 倍）"]
    if p["move"]:
        what = "線に沿って移る" if layout["line"] else "山場へ移る"
        steps.append(f"{what} {p['move'][0]:.1f}–{p['move'][1]:.1f} 秒")
    if not quiet:
        steps.append(f"山場 {p['impact']:.2f} 秒（閃光・揺れ・火花・衝撃の輪）")
    recoil = layout.get("recoil")
    pull_note = f"（頭の {recoil[1] - recoil[0]:.1f} 秒で一気に引き、あとはゆっくり）" if recoil else ""
    steps += [f"全景へ引く {p['pull'][0]:.1f}–{p['pull'][1]:.1f} 秒{pull_note}", f"暗転 {p['fade'][0]:.1f}–{p['fade'][1]:.1f} 秒"]
    image, out = args_text
    edge = "・".join(f"{PHASE_NAMES[name]} {value:.2f}" for name, value in layout["edge"].items())
    caps = zoom_caps(image_size, size)
    kind = ("山場なし（静かな型）: 閃光・輪・火花・揺れは使わず、寄りの点にやわらかい光（LIGHT）が差して薄れる" if quiet
            else "山場あり: 閃光（1 回）・揺れ・火花・衝撃の輪。静かな絵なら --impact none で静かな型にする")
    lines = [
        "# 一枚絵の動画（mv fx quick の計画）", "",
        f"- 絵: {base}（{image_size[0]}x{image_size[1]}）→ {size[0]}x{size[1]}・{fps}fps・{layout['seconds']:g} 秒",
        f"- 型: {kind}",
        "- 構成: " + " → ".join(steps),
        f"- カメラ: shot.json の camera.keys（{len(keys)} 個）を camera.curve: smooth（速さが続く曲線）でつなぐ。止まらず、向きも急に"
        "返さない。frame: source・clamp・plate: full。つなぎは頭の黒から上げる 0.5 秒だけ",
        f"- 寄りの上限（元画像の 1 画素を画面の {MAX_MAGNIFICATION:g} 画素まで）: "
        + "・".join(f"{w}x{h} なら {z:.2f} 倍" for (w, h), z in caps) + f"（今は {size[0]}x{size[1]}）",
    ]
    if caps[0][1] < LOW_ZOOM:
        better = max(caps, key=lambda item: item[1])
        lines.append(f"- 寄りが {LOW_ZOOM:g} 倍に届かない（元画像が小さい）: 強く寄るなら `--size {better[0][0]}x{better[0][1]}`"
                     f"（{better[1]:.2f} 倍。画面は粗くなる）、精細さを取るなら今の大きさのまま（寄りは弱い）。"
                     "何通りも描いて比べなくてよい")
    lines.append(f"- 顔の切れ: 寄りの点のまわり（半径 {layout['focus_radius']:g}）が画面の端で切れたまま続く長さ {edge} 秒"
                 f"（目安 {EDGE_LIMIT_S:g} 秒まで）")
    if layout.get("adjusted"):
        lines.append(f"- 調整: {layout['adjusted']}")
    lines += [f"- 注意: {w}" for w in layout["warnings"]]
    effects = (f"| 5 | 静かな型の光 | hooks.py の LIGHT（0 で無し）・LIGHT_T・LIGHT_R | {values['LIGHT']:g}・{values['LIGHT_T'][0]:g} 秒・"
               f"半径 {values['LIGHT_R']:g} 画素 |" if quiet else
               f"| 5 | 閃光・揺れ・火花・輪 | hooks.py の FLASH・SHAKE・SPARKS・RING（FLASH は山場の画面の明るさに合わせた値。"
               f"山場の点が地面でなければ RING = 0） | {values['FLASH']:g}・0.012・200・1.0 |")
    impact_row = (f"{fmt(layout['impact'])}・{p['impact']:g} 秒" if not quiet else "なし（山場の無い絵には付けない）")
    lines += ["", "## 変えるとよい所", "",
              "| # | 何を | どこで | 今の値 |", "|---|---|---|---|",
              f"| 1 | 寄りの点（顔・目）とまわりの大きさ | `--focus X,Y`・`--focus-radius R`（座標は `mv fx guides IMAGE --out grid.jpg`"
              f" で読む。R は顔の半径の、短い辺に対する割合） | {fmt(layout['start'])}・{layout['focus_radius']:g} |",
              f"| 2 | 寄りの強さ | `--zoom`（1 = 全景。上限 {layout['cap']:.2f} で止まる。大きさごとの上限は上） | {layout['close']:.2f} |",
              f"| 3 | 沿って動く線（腕や道など） | `--path X0,Y0:X1,Y1` | {'あり' if layout['line'] else 'なし'} |",
              f"| 4 | 山場の点と秒 | `--impact X,Y`・`--impact-at 秒` | {impact_row} |",
              effects,
              f"| 6 | 暗転・周辺減光 | hooks.py の FADE_S、timeline.json の look.vignette.amount | {layout['fade_s']:g} 秒・0.22 |",
              "| 7 | 任意の演出 | hooks.py の「任意」の行（閃き・火の粉）の頭の `# ` を外す（秒・大きさ・数は GLINT_T・GLINT_K・EMBERS） | 無し |",
              f"| 8 | 長さ・大きさ | `--seconds`・`--size`・`--fps` | {layout['seconds']:g} 秒・{size[0]}x{size[1]}・{fps} |",
              "", "1〜4・8 は mv fx quick を引数を変えてやり直す（カメラと hooks の秒がそろう。引数は前の値を引き継ぐので、変える所だけ書く。点を外すときは none）。5〜7 はファイルを直接直す。",
              "先に引数を決めてからファイルを直す（手で直したファイルがあると、違う引数のやり直しは止まる。--force は上書き）。",
              "やり直しで変わるのは hooks.py の定数の値だけで、任意の行はどの引数でも同じ文字列（--force の後も同じ置き換えで戻せる）。",
              "手で直した後に点や大きさの指定なしで `--preview`・`--render` を付けると、直したファイルのまま描く。", "",
              "## 次のコマンド", "", "```sh",
              f"uv run mv fx quick {image} {out} --preview      # 半分の大きさのコマの一覧 {PREVIEW} を 1 枚見る",
              f"uv run mv fx quick {image} {out} --render       # 本番と確認（check.jpg と要約。明滅・顔の切れ・元画像との差・止まったコマ）",
              f"uv run mv inspect check {out}/{INSPECT} --brief # 任意: 検品（出来事は要確認で、合否ではない）",
              "```", "", f"実行のたびに {LOG} へ記録を足す（作業記録の下書き）。手順と罠は docs/recipes/one-image.md。"]
    return "\n".join(lines) + "\n"


def inspect_frames(layout, fps):
    """検品するコマ [始め, 終わり)。暗転の終わりの END_SKIP 秒（黒に近い同じ絵が続く）は見ない（「止まったコマ」に出るだけなので）。"""
    return [0, frame_count(max(0.0, layout["seconds"] - END_SKIP), fps)]


def inspect_data(layout, video_rel, fps=DEFAULT_FPS):
    p = layout["phases"]
    lights = [[0.0, OPEN_S], p["fade"]]
    moves = []
    if p["move"]:
        moves.append(p["move"])
    if p["impact"] is not None:
        lights.insert(1, [p["impact"], round(p["impact"] + FLASH_WINDOW_S, 3)])
        moves.append([p["impact"], round(p["impact"] + SHAKE_S, 3)])
    if layout.get("recoil"):
        moves.append(layout["recoil"])
    cues = {"lights": lights, **({"moves": moves} if moves else {})}
    return {"schema_version": "inspect/0.1", "foreground": "none",
            "clips": [{"id": "quick", "path": video_rel, "frames": inspect_frames(layout, fps), "cues": cues}],
            "x_quick": "mv fx quick が書いた設定。cues は頭の黒・山場の閃光と揺れ・山場へ移る動き・山場の後の一気の引き・暗転の秒。"
                       f"暗転の終わりの {END_SKIP:g} 秒（黒に近い同じ絵）は見ない"}


# ---- 下見の一覧 ------------------------------------------------------------------------------------

def preview_times(layout, fps, count):
    """下見で見る秒（各段の要所。コマの時刻にそろえる）と短い名前。"""
    p, T = layout["phases"], layout["seconds"]
    picks = [(OPEN_S + 0.1, "close"), (p["close"][1] * 0.65, "close2")]
    if p["impact"] is None or abs(p["impact"] - p["close"][1]) > 0.2:      # 寄りの終わりが山場なら、山場の直前のコマで足りる
        picks.append((p["close"][1], "close"))
    if p["move"]:
        picks.append(((p["move"][0] + p["move"][1]) / 2, "move"))
    if p["impact"] is not None:
        picks += [(p["impact"] - 0.08, "hit-"), (p["impact"] + 0.04, "hit"), (p["impact"] + 0.25, "sparks")]
    pull = p["pull"]
    picks += [(pull[0] + (pull[1] - pull[0]) * 0.4, "pull"), (p["fade"][0] - 0.05, "full"), (T - layout["fade_s"] * 0.5, "fade")]
    while len(picks) < count:          # 足りない分は、いちばん空いた所の真ん中に足す
        ordered = sorted(picks)
        gaps = [(b[0] - a[0], (a[0] + b[0]) / 2) for a, b in zip(ordered, ordered[1:])]
        picks.append((max(gaps)[1], "more"))
    picks = sorted(picks)[:count] if len(picks) <= count else _keep(picks, count)
    frames = []
    for t, name in sorted(picks):
        name = "close" if name == "close2" else name
        index = min(max(int(round(t * fps)), 0), frame_count(T, fps) - 1)
        if index not in [i for i, _ in frames]:
            frames.append((index, name))
    return [(i / fps, name) for i, name in frames]


def _keep(picks, count):
    """多すぎるときは、山場のまわりを残して頭と引きの途中から減らす。"""
    order = {"hit": 0, "sparks": 1, "hit-": 2, "full": 3, "close": 4, "move": 5, "pull": 6, "fade": 7, "close2": 8, "more": 9}
    kept = sorted(picks, key=lambda item: (order.get(item[1], 9), item[0]))[:count]
    return sorted(kept)


def contact_sheet(frames, labels, max_width=1600):
    """コマ（uint8 RGB、同じ大きさ）を左上から並べた 1 枚。縦の絵は 5 列、横の絵は 3 列。字は ASCII。"""
    import cv2
    height, width = frames[0].shape[:2]
    columns = 5 if height > width else 3
    cell_w = max(64, (max_width - 8 * (columns + 1)) // columns)
    cell_h = int(round(height * cell_w / width))
    rows = math.ceil(len(frames) / columns)
    bar = 26
    sheet = np.full((8 + rows * (cell_h + bar + 8), 8 + columns * (cell_w + 8), 3), 18, np.uint8)
    for index, (image, label) in enumerate(zip(frames, labels)):
        row, column = divmod(index, columns)
        x, y = 8 + column * (cell_w + 8), 8 + row * (cell_h + bar + 8)
        sheet[y + bar:y + bar + cell_h, x:x + cell_w] = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(sheet, label, (x + 2, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return sheet


def write_preview(out, layout, timeline, progress=None, *, destination=None):
    """半分の大きさで描いたコマ（縦の出力は 10 枚を 5 列、横は 9 枚を 3 列）を、幅 1600 画素までの 1 枚に並べる。"""
    from . import sequence
    from .hooks import Hooks
    size = sequence.output_size(timeline.data)
    times = preview_times(dict(layout, seconds=timeline.data["duration_s"]), timeline.data["output"]["fps"],
                          10 if size[1] > size[0] else 9)
    ctx = sequence.Context(timeline, 0.5, Hooks(out / HOOKS))
    try:
        frames = [ctx.frame(t) for t, _ in times]
    finally:
        ctx.close()
    sheet = contact_sheet(frames, [f"{t:.2f}s {name}" for t, name in times])
    atomic_image(out / PREVIEW if destination is None else destination, sheet)
    if progress:
        progress(f"[fx quick] {PREVIEW}: {len(frames)} コマ（半分の大きさ）")
    return {"path": str(out / PREVIEW), "times": [round(t, 3) for t, _ in times]}


def _sync_preview(out, layout, timeline, record, explicit, progress):
    """下見の入力と画像を照合する。本番の run が再利用でも、直前の下見は別の経路のものかもしれない。"""
    import cv2
    import PIL

    from . import fingerprint, runs, sequence
    path = out / PREVIEW
    key = runs.content_key_for("quick-preview", {
        "timeline": timeline.data, "shots": sequence._shot_records(timeline), "hooks": sha256(out / HOOKS),
        "phases": layout["phases"], "fade_s": layout["fade_s"], "engine": fingerprint(),
        "libraries": [cv2.__version__, np.__version__, PIL.__version__],
    })
    previous = record.get("preview") or {}
    if not explicit and previous.get("key") == key and path.is_file() and previous.get("sha256") == sha256(path):
        return str(path)
    with stage_outputs([path, out / RECORD], prefix=".quick-preview-") as tmp:
        write_preview(out, layout, timeline, progress, destination=tmp / PREVIEW)
        # 下見は再生成できる出力。手で直した一式を保護する files には入れない。
        preview = {"key": key, "sha256": sha256(tmp / PREVIEW)}
        atomic_json(tmp / RECORD, {**record, "preview": preview})
    record["preview"] = preview
    return str(path)


# ---- 入口 ------------------------------------------------------------------------------------

def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_record(path):
    if not path.is_file():
        return None
    record = read_json_file(path, f"記録が見つかりません: {path}", f"記録を読めません: {path}")
    message = f"{RECORD} の形式が正しくありません。今のフォルダーを残して別の出力先を指定してください"
    if (not isinstance(record, dict) or record.get("schema_version") != RECORD_SCHEMA
            or not isinstance(record.get("files"), dict) or not isinstance(record.get("args"), dict)
            or not isinstance(record.get("image_sha256"), str)
            or record.get("preview") is not None and not isinstance(record["preview"], dict)):
        raise PipelineError(message)
    for name, digest in record["files"].items():
        if Path(name).name != name or not isinstance(digest, str):
            raise PipelineError(message)
    return record


def _check_args(args):
    def number(value):
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    def point(value):
        return isinstance(value, (list, tuple)) and len(value) == 2 and all(number(v) and 0 <= v <= 1 for v in value)

    for key in ("seconds", "focus_radius", "impact_at", "zoom"):
        if key in args and not number(args[key]):
            raise PipelineError(f"--{key.replace('_', '-')} は有限の数にしてください")
    for key in ("focus", "impact"):
        if key in args and not point(args[key]):
            raise PipelineError(f"--{key} は 0..1 の x,y を指定してください")
    line = args.get("path")
    if "path" in args and not (isinstance(line, (list, tuple)) and len(line) == 2 and all(point(p) for p in line)):
        raise PipelineError("--path は x0,y0:x1,y1 の 2 点を指定してください")
    size = args.get("size")
    if "size" in args and not (isinstance(size, (list, tuple)) and len(size) == 2
                               and all(type(v) is int and v >= 64 and v % 2 == 0 for v in size)):
        raise PipelineError("--size の幅と高さは 64 以上の偶数にしてください")
    fps = args.get("fps", DEFAULT_FPS)
    if type(fps) is not int or not 1 <= fps <= 120:
        raise PipelineError("--fps は 1〜120 の整数にしてください")


def _edited(out, record, copies):
    """旧 quick.json には写しの名前がなく、元画像のハッシュだけが残っている。"""
    files = dict(record.get("files", {}))
    for name in copies:
        files[name] = record.get("image_sha256")
    edited = []
    for name, digest in files.items():
        path = out / name
        if path.is_file() and sha256(path) != digest:
            edited.append(name)
    return edited


def _kept_edits(out, record, timeline, image):
    # 入力の拡張子が変わっても、照合するのは実際に参照中の写し。独自の参照先は手編集として残す。
    refs = {sp.resolve(sp.data["assets"]["base"]) for sp in timeline.specs if sp is not None}
    names = {"image" + ext for ext in EXTENSIONS.values()}
    tracked = names.intersection(record.get("files", {}))
    used = {name for name in (tracked or names) if (out / name).resolve() in refs}
    edited = _edited(out, record, used)
    for name in sorted(used):
        copy = out / name
        if not copy.is_file():
            raise input_error(f"作業用画像が見つかりません: {copy}。元画像 {image} の写しを戻してください。",
                              kind="file", status="missing", path=copy, field="out", code="FILE_NOT_FOUND")
        if name in edited:
            raise input_error(f"元画像 {image} と作業用画像 {copy} が一致しません。使う方を入力にして別の出力先を指定するか、"
                              "作業用画像を元に戻してください。--force は手編集も含めて一式を上書きします。",
                              id="output", kind="output", status="blocked", path=copy, field="out",
                              code="OUTPUT_CONFLICT", allow_resume=False, evidence={"files": edited})
    return edited


def _image_gray(image, longest=512):
    """元画像の明るさ（uint8 の 2 次元。長い辺を longest 画素まで縮める。閃光の強さを決めるのに使う）。"""
    from PIL import Image
    with Image.open(image) as handle:
        gray = handle.convert("L")
        gray.thumbnail((longest, longest))
        return np.asarray(gray, np.uint8)


LOG = "log.md"
COMMON_SIZES = {"landscape": ((1920, 1080), (1280, 720)), "portrait": ((1080, 1920), (720, 1280))}
LOW_ZOOM = 1.4                  # 寄りの上限がこれより弱いときは、plan.md に大きさの選び方を 1 行書く


def zoom_caps(image_size, size):
    """出力の大きさごとの寄りの上限（元画像の 1 画素を画面の MAX_MAGNIFICATION 画素まで）[(大きさ, zoom)]。今の大きさと、同じ向きの
    よく使う大きさ。"""
    sizes = [tuple(size)] + [s for s in COMMON_SIZES["portrait" if size[1] > size[0] else "landscape"] if s != tuple(size)]
    return [(s, max(1.0, MAX_MAGNIFICATION / max(s[0] / image_size[0], s[1] / image_size[1]))) for s in sizes]


def _render_progress(progress):
    """描画の進み（コマ数の行）は出さず、始まりと終わりの行だけを流す。"""
    if progress is None:
        return None
    return lambda message: None if "コマ 経過" in str(message) else progress(message)


def _relative(path, out):
    path, out = Path(path), Path(out)
    try:
        return path.resolve().relative_to(out.resolve()).as_posix()
    except ValueError:
        return str(path)


def append_log(out, summary, argv_text, elapsed):
    """OUT/log.md に 1 回分の記録（時刻・引数・一式・注意・所要時間・出力のパス）を足す（作業記録の下書き）。"""
    import datetime
    out = Path(out)
    lines = [f"## {datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')}（mv fx quick）", "",
             f"- 引数: {argv_text or '（指定なし。前の引数のまま）'}",
             f"- 一式: {'書いた' if summary['made'] == 'written' else '今のファイルのまま'}（{'・'.join(summary['files'])}）"
             + (f"。手で直したファイル: {'・'.join(summary['edited'])}" if summary.get("edited") else ""),
             f"- 出力: {summary['size'][0]}x{summary['size'][1]}・{summary['fps']}fps・{summary['seconds']:g} 秒・型 {summary['kind']}"]
    lines += [f"- 注意: {w}" for w in summary["warnings"]] or ["- 注意: なし"]
    if summary.get("preview"):
        lines.append(f"- 下見: {_relative(summary['preview'], out)}")
    if summary.get("render"):
        render = summary["render"]
        lines.append(f"- 描画: {_relative(render['video'], out)}（technical_pass={render['technical_pass']}"
                     + ("・前の結果を使った" if render.get("reused") else "") + "）")
    if summary.get("check"):
        from . import quick_check
        lines += [f"- {line}" for line in quick_check.lines(summary["check"], _relative(summary["check"]["image"], out))]
    lines += [f"- 所要: {elapsed:.1f} 秒", ""]
    with open(out / LOG, "a", encoding="utf-8", newline="\n") as handle:
        if handle.tell() == 0:
            handle.write("# 作業記録（mv fx quick が実行のたびに足す下書き。見た目の採否は人が決めて書き足す）\n\n")
        handle.write("\n".join(lines) + "\n")


def summary_text(summary):
    """stdout 用の短い要約（数行。OUT の中のパスは OUT からの相対）。全部の値は --json か quick.json・check.json・log.md。"""
    out = summary["out"]
    p = summary["phases"]
    steps = [f"寄り {p['close'][0]:.1f}〜{p['close'][1]:.1f}"]     # stdout は cp932 でも書ける字だけ（– は止まる。〜にする）
    if p["move"]:
        steps.append(f"移動 {p['move'][0]:.1f}〜{p['move'][1]:.1f}")
    if p["impact"] is not None:
        steps.append(f"山場 {p['impact']:.2f}")
    steps += [f"引き {p['pull'][0]:.1f}〜{p['pull'][1]:.1f}", f"暗転 {p['fade'][0]:.1f}〜{p['fade'][1]:.1f} 秒"]
    caps = "・".join(f"{w}x{h} {z:.2f}" for (w, h), z in summary["caps"])
    edge = summary["edge"]["seconds"]
    lines = [f"mv fx quick: {out}（{'一式を書いた' if summary['made'] == 'written' else '今の一式のまま'}・"
             f"{summary['size'][0]}x{summary['size'][1]}・{summary['fps']}fps・{summary['seconds']:g} 秒・型 {summary['kind']}）",
             "構成: " + " → ".join(steps),
             f"寄り {summary['zoom']['close']:.2f}（上限 {caps}）・顔の切れ 最長 {max(edge.values()):.2f} 秒（目安 {EDGE_LIMIT_S:g}）"]
    lines += [f"注意: {w}" for w in summary["warnings"]]
    if summary.get("edited"):
        lines.append(f"手で直したファイルのまま: {'・'.join(summary['edited'])}")
    if summary.get("preview"):
        lines.append(f"下見: {_relative(summary['preview'], out)}")
    if summary.get("render"):
        lines.append(f"描画: {_relative(summary['render']['video'], out)}（technical_pass={summary['render']['technical_pass']}）")
    if summary.get("check"):
        from . import quick_check
        lines += quick_check.lines(summary["check"], _relative(summary["check"]["image"], out))
    lines.append(f"{PLAN}（変えるとよい所）・{LOG}（記録）は {out} の中")
    lines += [f"次: {command}" for command in summary["next"]]
    return "\n".join(lines)


def _merge_quick_args(record, same_image, given):
    # 引数は前の呼び出しの値を引き継ぎ、書いたものだけ置き換える（点は "none" で外す。山場を外せば山場の秒も外す）。絵が違えば引き継がない
    args = dict(record.get("args", {})) if same_image else {}
    for name, value in given.items():
        if value is None:
            continue
        if value == CLEAR:
            args.pop(name, None)
            if name == "impact":
                args.pop("impact_at", None)
        else:
            args[name] = [list(v) for v in value] if name == "path" else list(value) if isinstance(value, tuple) else value
    _check_args(args)
    return args


def _resolve_quick_made(out, record, same_image, args, base, image_digest, force):
    if same_image and args == record.get("args") and not force:
        return "kept"
    stray = ([name for name in (SPEC, TIMELINE, HOOKS, PLAN, base) if (out / name).is_file()]
             if record is None else _edited(out, record, [base]))
    # PNG → JPEG → 元の PNG など、既存の写しが今回の入力と同じなら上書きは発生しない。
    if base in stray and sha256(out / base) == image_digest:
        stray.remove(base)
    if stray and not force:
        what = "手で直したファイル" if record is not None else "mv fx quick の記録の無いファイル"
        advice = ("使う画像を入力にして別の出力先を指定してください。--force は手編集も含めて一式を上書きします。"
                  if base in stray else "今のファイルで描くなら点や大きさの指定を外して呼び直し、作り直すなら --force を付けてください")
        raise input_error(f"{out} に{what}があります（{'・'.join(stray)}）。{advice}",
                          id="output", kind="output", status="blocked", path=out, field="out",
                          code="OUTPUT_CONFLICT", allow_resume=False, evidence={"files": stray})
    return "written"


def _write_quick_project(out, image, image_digest, image_size, out_size, out_fps, layout, base, args, prior_preview,
                         image_text, out_text):
    copy_image = not (out / base).is_file() or sha256(out / base) != image_digest
    targets = [out / name for name in (SPEC, TIMELINE, HOOKS, PLAN, RECORD)]
    if copy_image:
        targets.insert(0, out / base)
    with stage_outputs(targets, prefix=".quick-") as tmp:
        work_image = out / base
        if copy_image:
            work_image = tmp / base
            shutil.copyfile(image, work_image)
        if sha256(work_image) != image_digest:
            raise PipelineError("作業用画像と元画像が一致しません。保存が終わってからやり直してください")
        gray = _image_gray(work_image)
        luma = view_luma(gray, layout["hit_view"] or [0.0, 0.0, 1.0, 1.0])
        values = hooks_values(layout, image_size, out_size, luma)
        texts = {SPEC: json.dumps(spec_data(layout, base, out_size, out_fps, image_size), ensure_ascii=False, indent=2) + "\n",
                 TIMELINE: json.dumps(timeline_data(layout, out_size, out_fps), ensure_ascii=False, indent=2) + "\n",
                 HOOKS: hooks_source(layout, image_size, out_size, luma),
                 PLAN: plan_text(layout, image_size, out_size, out_fps, (image_text or str(image), out_text or str(out)), base,
                                 values)}
        for name, text in texts.items():
            (tmp / name).write_text(text, encoding="utf-8", newline="\n")
        files = {name: _digest(text) for name, text in texts.items()}
        files[base] = image_digest
        record = {"schema_version": RECORD_SCHEMA, "image_sha256": image_digest, "args": args, "files": files,
                  "preview": prior_preview}
        atomic_json(tmp / RECORD, record)
        # Validate the files before replacing any part of the last usable project.
        from .sequence_spec import load_timeline
        load_timeline(tmp / TIMELINE)
        if sha256(image) != image_digest:
            raise PipelineError("作業中に入力画像が変わりました。保存が終わってからやり直してください")
    return record


def _run_quick_render(out, out_arg, image, image_size, out_size, out_fps, layout, progress, summary):
    from ..gate import flashes
    from . import quick_check, sequence

    result = sequence.render_run(out / TIMELINE, None, 0.0, None, 1.0, False, _render_progress(progress), False, out / HOOKS)
    video = Path(result["video"])
    # 手で直した timeline や再利用した run でも、実際の描画に使った出力値で確かめる
    check_size = tuple(result["size"])
    check_fps, check_seconds = result["interval"]["fps"], result["interval"]["duration"]
    atomic_json(out / INSPECT, inspect_data(dict(layout, seconds=check_seconds), _relative(video, out), check_fps))
    summary["render"] = {"video": result["video"], "technical_pass": result["technical_pass"], "reused": result["reused"],
                         "seconds": result.get("seconds"), "warnings": result["warnings"]}
    report, _ = flashes.run(video)                 # mv gate flashes と同じ（報告は動画の横の *_flash_report）
    check_layout = dict(layout, keys=_shot_keys(out, layout), seconds=check_seconds)
    if check_layout["keys"] != layout["keys"] or (check_size, check_fps, check_seconds) != (tuple(out_size), out_fps, layout["seconds"]):
        check_layout["edge"] = edge_times(check_layout, image_size, check_size, check_fps)   # 手で直したカメラ・出力で数え直す
    summary["check"] = quick_check.run(out, check_layout, image, image_size, check_size, check_fps, video, report)
    summary["next"] = [f"{quick_check.CHECK_IMAGE} を見る（直すなら {PLAN} の表のとおり引数を変えて --render。"
                       f"任意: uv run mv inspect check {out_arg}/{INSPECT} --brief）"]


def run(image, out, focus=None, path=None, impact=None, size=None, seconds=None, fps=None, zoom=None, impact_at=None,
        preview=False, render=False, force=False, progress=None, image_text=None, out_text=None, focus_radius=None, argv_text=None):
    """一式を書き（か、同じ引数なら今のファイルを使い）、頼まれたら下見と本番を描く。本番の後は確認の画像と要約（quick_check）も
    作る。実行のたびに OUT/log.md へ記録を足す。要約（dict）を返す（短い文は summary_text）。"""
    import time

    from PIL import Image

    began = time.monotonic()
    image, out = Path(image), Path(out)
    if not image.is_file():
        raise PipelineError(f"画像が見つかりません: {image}")
    extension = EXTENSIONS.get(image.suffix.lower())
    if extension is None:
        raise PipelineError(f"画像は {'・'.join(sorted(set(EXTENSIONS)))} にしてください: {image.name}")
    try:
        with Image.open(image) as handle:
            image_size = handle.size
    except Exception as error:       # Pillow は形式ごとに別の例外を投げる
        raise PipelineError(f"画像として読めません: {image.name}: {error}") from error
    out.mkdir(parents=True, exist_ok=True)
    image_digest = sha256(image)
    record = _read_record(out / RECORD)
    # None は下見を一度も作っていない出力先。同名の画像を勝手に上書きしない。
    # 下見の記録がない旧 quick.json では、既存の画像を初回だけ描いて照合キーを補う。
    prior_preview = record.get("preview", {}) if record is not None else None
    refresh = render and prior_preview is not None and (out / PREVIEW).is_file()
    if (preview or refresh) and (out / PREVIEW).is_file() and image.samefile(out / PREVIEW):
        raise PipelineError(f"{PREVIEW} を書くと入力の画像を上書きします。別の出力先を指定してください")
    same_image = record is not None and record.get("image_sha256") == image_digest
    given = {"focus": focus, "path": path, "impact": impact, "size": size, "seconds": seconds, "fps": fps, "zoom": zoom,
             "impact_at": impact_at, "focus_radius": focus_radius}
    args = _merge_quick_args(record, same_image, given)
    base = "image" + extension
    made = _resolve_quick_made(out, record, same_image, args, base, image_digest, force)
    point = lambda name: None if args.get(name) is None else tuple(args[name])  # noqa: E731
    line = None if args.get("path") is None else (tuple(args["path"][0]), tuple(args["path"][1]))
    out_size = tuple(args["size"]) if args.get("size") else default_size(image_size)
    out_fps = args.get("fps", DEFAULT_FPS)
    layout = compose(image_size, out_size, float(args.get("seconds", DEFAULT_SECONDS)), point("focus"), line, point("impact"),
                     args.get("zoom"), args.get("impact_at"),
                     FOCUS_RADIUS if args.get("focus_radius") is None else float(args["focus_radius"]), out_fps)
    if made == "written":
        record = _write_quick_project(
            out, image, image_digest, image_size, out_size, out_fps, layout, base, args, prior_preview, image_text, out_text)
    from . import sequence
    timeline = sequence.load_timeline(out / TIMELINE)

    summary = {"out": str(out), "made": made, "args": args, "files": [SPEC, TIMELINE, HOOKS, PLAN], "size": list(out_size), "fps": out_fps,
               "seconds": layout["seconds"], "kind": "山場あり" if layout["impact"] is not None else "山場なし（静かな型）",
               "phases": layout["phases"],
               "zoom": {"close": round(layout["close"], 3), "magnification": layout["magnification"], "limit": MAX_MAGNIFICATION},
               "caps": [[list(s), round(z, 2)] for s, z in zoom_caps(image_size, out_size)],
               "edge": {"seconds": layout["edge"], "limit": EDGE_LIMIT_S, "focus_radius": layout["focus_radius"]},
               **({"adjusted": layout["adjusted"]} if layout.get("adjusted") else {}),
               "warnings": layout["warnings"]}
    if made == "kept":
        edited = _kept_edits(out, record, timeline, image)
        if edited:
            summary["edited"] = edited
    image_arg, out_arg = image_text or str(image), out_text or str(out)
    summary["next"] = [f"uv run mv fx quick {image_arg} {out_arg} --render" + ("" if preview else "（下見だけなら --preview）")]
    if preview or refresh:
        summary["preview"] = _sync_preview(out, layout, timeline, record, preview, progress)
    if render:
        _run_quick_render(out, out_arg, image, image_size, out_size, out_fps, layout, progress, summary)
    summary["elapsed_s"] = round(time.monotonic() - began, 1)
    append_log(out, summary, argv_text, summary["elapsed_s"])
    return summary


def _shot_keys(out, layout):
    """OUT/shot.json のカメラのキー（読めなければ layout のキー）。"""
    try:
        return read_json(Path(out) / SPEC)["camera"]["keys"]
    except (OSError, KeyError, ValueError, PipelineError):
        return layout["keys"]
