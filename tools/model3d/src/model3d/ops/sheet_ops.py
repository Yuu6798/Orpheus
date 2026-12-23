"""設定画と、モデルを同じ向きから描いた絵を照らす工程（docs/model3d/sheet-match.md）。測って並べるだけで、良し悪しは決めない。"""
import math

from ..io import ToolError
from . import checkpoint_parameters, execution, register, require
from .parameter_schema import COUNT, NAME, NONNEGATIVE, NUMBER, POINT, POSITIVE, array, fields, obj, parameters

BOX = array(NUMBER, 4, description="設定画の四角 [左, 上, 右, 下]（画素）。")
SHEET_MATCH = obj({
    **checkpoint_parameters.MASK,
    "at": fields({"center": {**POINT, "description": "描いた絵の真ん中に来る、設定画の位置 [x, y]（画素。左上の角が 0）。"},
                  "height": {**POSITIVE, "description": "描いた絵の縦が、設定画の何画素ぶんか。"}}, description="省くと、描いた絵の枠 = 設定画の全体。"),
    "rows": array(NUMBER, 2, description="比べる行の範囲 [上, 下]（設定画の画素）。割合の分母にもなる。省くと全部の行で、分母は設定画の人物の高さ。"),
    "paper": checkpoint_parameters.RULE,
    "guide_lines": array(NONNEGATIVE, 2, description="消す案内線の太さ [縦の線, 横の線]（設定画の画素）。"),
    "fill": {**NONNEGATIVE, "description": "人物の中の穴のうち、この広さ（設定画の画素の数）より小さいものだけをふさぐ。省くと全部ふさぎ、外側の輪郭だけを比べる。"},
    "places": {"type": "object", "minProperties": 1, "propertyNames": NAME, "additionalProperties": BOX, "description": "色を比べる場所の名前: 設定画の四角。"},
})
PROFILE_SIDE = obj({
    "eye": {"anyOf": [POINT, fields({"box": BOX, "rule": checkpoint_parameters.RULE})], "description": "瞳の真ん中の位置 [x, y]（画素。左上の角が 0）か、瞳を探す四角と色の決まり。"},
    "box": {**BOX, "description": "輪郭を読む四角 [左, 上, 右, 下]（画素。目の下から顎の裏まで）。省くと絵の全体。"},
    "edge": {"enum": ["line", "fill"], "description": "輪郭の読み方。line: 描いた線の真ん中（設定画の既定）。fill: 人物の画素の縁（描いた絵の既定）。"},
    "line_width": {**COUNT, "description": "輪郭の線の太さ（画素。既定 3）。line だけ。"},
    "skin": {**checkpoint_parameters.RULE, "description": "肌の決まり（髪の輪郭を外す）。line では線の色、fill では縁の少し内側の色を見る。"},
}, ("eye",))
FACE_PROFILE = obj({**checkpoint_parameters.MASK, "facing": {"enum": ["left", "right"], "description": "顔の向く側（既定は left）。"},
                    "paper": checkpoint_parameters.RULE, "sheet": PROFILE_SIDE, "render": PROFILE_SIDE}, ("sheet", "render"))


def _numbers(value, count, where):
    if not isinstance(value, list) or len(value) != count or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ToolError(f"{where} は {count} つの有限の数の並びにしてください: {value!r}")
    return [float(v) for v in value]


def _positive(value, where, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ToolError(f"{where} は {'0 以上' if zero else '正'}の数にしてください: {value!r}")
    return float(value)


def _box(value, where):
    x0, y0, x1, y1 = _numbers(value, 4, where)
    if not (x0 < x1 and y0 < y1):
        raise ToolError(f"{where} は [左, 上, 右, 下]（左 < 右、上 < 下）にしてください: {value!r}")
    return [x0, y0, x1, y1]


def sheet_match_settings(parameters):
    """check.sheet_match の、描いた絵の人物の決め方のほかの設定を確かめる。"""
    from .. import checkpoint
    out = {"at": None, "rows": None, "paper": None, "guide_lines": None, "fill": None, "places": {}}
    if "at" in parameters:
        at = parameters["at"]
        if not isinstance(at, dict) or set(at) != {"center", "height"}:
            raise ToolError(f"at は {{\"center\": [x, y], \"height\": 縦の長さ}}（設定画の画素）にしてください: {at!r}")
        out["at"] = {"center": _numbers(at["center"], 2, "at.center"), "height": _positive(at["height"], "at.height")}
    if "rows" in parameters:
        out["rows"] = _numbers(parameters["rows"], 2, "rows")
        if not out["rows"][0] < out["rows"][1]:
            raise ToolError(f"rows は [上の行, 下の行]（上 < 下）にしてください: {parameters['rows']!r}")
    if "paper" in parameters:
        out["paper"] = checkpoint.check_rule(parameters["paper"], "paper")
    if "guide_lines" in parameters:
        out["guide_lines"] = [_positive(v, "guide_lines", zero=True) for v in _numbers(parameters["guide_lines"], 2, "guide_lines")]
    if "fill" in parameters:
        out["fill"] = _positive(parameters["fill"], "fill", zero=True)
    if "places" in parameters:
        places = parameters["places"]
        if not isinstance(places, dict) or not places or not all(isinstance(name, str) and name for name in places):
            raise ToolError(f"places は {{名前: [左, 上, 右, 下]}}（1 つ以上）にしてください: {places!r}")
        out["places"] = {name: _box(box, f"places.{name}") for name, box in places.items()}
    return out


def _background_seen(mask):
    """描いた絵の全部の画素が人物になったら止める（背景が白い絵を、そのまま渡したときなど）。"""
    if mask.all():
        raise ToolError("描いた絵の全部の画素が人物になりました。背景を透かして描くか、緑でない 1 色の背景なら、その色の決まりを background に渡してください"
                        "（白なら {\"r\": [236, 255], \"g\": [236, 255], \"b\": [236, 255]}）")


@register("check.sheet_match", inputs=("sheet", "render"), outputs=("report", "overlay"),
          capability={"aliases": ["設定画に輪郭を重ねて比べる", "三面図とモデルのずれを測る", "設定画と色を比べる", "compare a render with the design sheet"],
                      **execution.LOCAL, **parameters(SHEET_MATCH)},
          summary="モデルを設定画と同じ向きから描いた絵を、設定画に重ねて照らす（numpy と Pillow）。at（描いた絵の枠が設定画のどこに当たるか）で合わせ、"
                  "輪郭の重なり（両方の画素 ÷ どちらかの画素）、輪郭どうしの距離の平均・95 パーセンタイル・最大（設定画の画素と、高さに対する %）、"
                  "離れた所の位置とどちらが外に出ているか、places の四角ごとの色の差（L*a*b*）を出す。設定画の人物は紙の色でない画素のいちばん大きい"
                  "かたまりで、案内線（guide_lines）を消し、中の穴をふさぐ（fill）。overlay は [設定画 | 描いた絵 | 重ねた絵]。数を出すだけで合否は出さない"
                  "（report_only で要確認にしない）。同じ入力なら再利用する")
def sheet_match(inputs, parameters, outputs, context):
    import numpy as np

    from .. import checkpoint
    from .. import sheet_match as core
    from .check_ops import _finish
    from .checkpoint_ops import _masking, _read_person, _refuse_unknown
    require(inputs, ("sheet", "render"), "check.sheet_match")
    _refuse_unknown(parameters, SHEET_MATCH["properties"], "check.sheet_match")
    masking, s = _masking(parameters), sheet_match_settings(parameters)
    sheet, sheet_alpha = checkpoint.read_image(inputs["sheet"])
    see_through = sheet_alpha is not None and sheet_alpha.min() < checkpoint.ALPHA_MIN          # 透けの無い RGBA は、紙の色で見分ける
    render, render_mask, used = _read_person(inputs["render"], masking)
    _background_seen(render_mask)
    render = checkpoint.whitened(render, render_mask)                              # 設定画の紙と同じ、白い地に置く
    height, width = render_mask.shape
    at = s["at"] or {"center": [sheet.shape[1] / 2, sheet.shape[0] / 2], "height": float(sheet.shape[0])}
    cut, alpha, inside, scale, origin = core.framed(core.on_paper(sheet, sheet_alpha), sheet_alpha if see_through else None, at, (width, height))
    figure, how = core.sheet_figure(cut, alpha, inside, scale, s["paper"], s["guide_lines"])
    pictures, masks = (cut, render), (figure, render_mask & inside)
    first, last = 0, height
    if s["rows"]:
        first, last = (int(np.clip(round((y - origin[1]) * scale), 0, height)) for y in s["rows"])
        if last - first < 2:
            raise ToolError(f"rows {parameters['rows']!r} が、比べる枠（設定画の {origin[1]:g}〜{origin[1] + at['height']:g} 行）の外です")
        span = s["rows"][1] - s["rows"][0]
    else:
        present = np.flatnonzero(figure.any(axis=1))
        span = (present[-1] + 1 - present[0]) / scale
    filled = {}
    for name, mask in zip(("sheet", "render"), masks, strict=True):
        mask[:], holes = core.fill_holes(mask, None if s["fill"] is None else s["fill"] * scale * scale)
        filled[name] = {"count": len(holes), "largest_px": round(float(holes.max(initial=0)) / scale ** 2, 1)}
    report = {"schema_version": "model3d-sheet-match/0.1", "check": "sheet_match", "sheet": str(inputs["sheet"]), "render": str(inputs["render"]),
              "at": at, "scale": round(scale, 6), "rows": s["rows"], "mask": {"sheet": how, "render": used}, "filled": filled,
              **core.match(*masks, (first, last), scale, origin, span)}
    if s["places"]:
        report["places"] = core.place_colours(pictures, masks, s["places"], scale, origin)
        apart = {name: row["difference"] for name, row in report["places"].items()}
        worst = max(apart, key=lambda name: apart[name])
        report["color_difference"] = {"mean": round(float(np.mean(list(apart.values()))), 2), "max": apart[worst], "max_at": worst}
    if "overlay" in outputs:
        core.draw_match(pictures, masks, (first, last - 1) if s["rows"] else (), report["worst"], scale, origin, outputs["overlay"])
    report.update({"pass": None, "reason": "測っただけ（合否は出さない。report_only で測るだけにできる）", "failures": []})
    return _finish(report, outputs, parameters, "設定画との照合")


def profile_side(value, where):
    """check.face_profile の、片方の絵（where は sheet か render）の設定を確かめる。"""
    from .. import checkpoint
    if not isinstance(value, dict) or "eye" not in value or set(value) - set(PROFILE_SIDE["properties"]):
        raise ToolError(f"{where} は {'・'.join(PROFILE_SIDE['properties'])} の辞書（eye は必須）にしてください: {value!r}")
    out = {"box": None, "edge": value.get("edge", "line" if where == "sheet" else "fill"), "line_width": value.get("line_width", 3), "skin": None, "iris": None}
    if isinstance(value["eye"], dict):
        if set(value["eye"]) != {"box", "rule"}:
            raise ToolError(f"{where}.eye は [x, y] か {{\"box\": 四角, \"rule\": 瞳の色の決まり}} にしてください: {value['eye']!r}")
        out["iris"] = checkpoint.check_rule(value["eye"]["rule"], f"{where}.eye.rule")
        out["eye"] = _box(value["eye"]["box"], f"{where}.eye.box")
    else:
        out["eye"] = _numbers(value["eye"], 2, f"{where}.eye")
    if out["edge"] not in ("line", "fill"):
        raise ToolError(f"{where}.edge は line か fill にしてください: {out['edge']!r}")
    if isinstance(out["line_width"], bool) or not isinstance(out["line_width"], int) or out["line_width"] < 1:
        raise ToolError(f"{where}.line_width は 1 以上の整数にしてください: {out['line_width']!r}")
    if "box" in value:
        out["box"] = _box(value["box"], f"{where}.box")
    if "skin" in value:
        out["skin"] = checkpoint.check_rule(value["skin"], f"{where}.skin")
    return out


def _pixels(box, width, height, mirrored, where):
    """四角を、絵の中の整数の画素の範囲にする（mirrored なら左右を返した絵の中の）。"""
    x0, y0, x1, y1 = box
    if mirrored:
        x0, x1 = width - x1, width - x0
    out = (max(0, math.floor(x0)), max(0, math.floor(y0)), min(width, math.ceil(x1)), min(height, math.ceil(y1)))
    if out[0] >= out[2] or out[1] >= out[3]:
        raise ToolError(f"{where} の四角 {list(box)} が絵（{width} × {height}）の外です")
    return out


@register("check.face_profile", inputs=("sheet", "render"), outputs=("report", "overlay"),
          capability={"aliases": ["横顔を設定画と比べる", "鼻先・唇・顎先の前後のずれを測る", "compare the side profile with the design sheet"],
                      **execution.LOCAL, **parameters(FACE_PROFILE)},
          summary="モデルを真横から描いた絵の横顔を、横向きの設定画と照らす（numpy と Pillow）。瞳の位置と、目から顎の下端までの縦の長さ（1000 とする）で"
                  "そろえ、鼻先・鼻の下・上唇・口・下唇・顎先・顎の下端の、前後（forward）と上下（down）のずれと、鼻先・上唇・顎先の尖り具合（当てはめた円の"
                  "半径）を出す。輪郭は、設定画では描いた線の真ん中、描いた絵では人物の縁から読む（edge）。髪の輪郭は、肌の色の決まり（skin）で外す。"
                  "overlay は [設定画 | 描いた絵 | 重ねた絵]。口を閉じた横顔だけ。数を出すだけで合否は出さない（report_only で要確認にしない）。"
                  "同じ入力なら再利用する")
def face_profile(inputs, parameters, outputs, context):
    from .. import checkpoint
    from .. import face_profile as core
    from ..sheet_match import PAPER, on_paper
    from .check_ops import _finish
    from .checkpoint_ops import _masking, _refuse_unknown
    require(inputs, ("sheet", "render"), "check.face_profile")
    _refuse_unknown(parameters, FACE_PROFILE["properties"], "check.face_profile")
    facing = parameters.get("facing", "left")
    if facing not in ("left", "right"):
        raise ToolError(f"facing は left か right（顔の向く側）にしてください: {facing!r}")
    paper = checkpoint.check_rule(parameters["paper"], "paper") if "paper" in parameters else PAPER
    masking: dict[str, dict] = {"sheet": {"mask": "auto", "background": paper, "alpha_min": checkpoint.ALPHA_MIN}, "render": _masking(parameters)}
    mirrored = facing == "right"
    report = {"schema_version": "model3d-face-profile/0.1", "check": "face_profile", "facing": facing, "unit": "目から顎の下端までの縦の長さ = 1000"}
    pictures, measured, eyes = [], [], []
    for name in ("sheet", "render"):
        s = profile_side(parameters.get(name), name)
        rgb, alpha = checkpoint.read_image(inputs[name])
        mask, used = checkpoint.person_mask(rgb, alpha, **masking[name])
        if name == "render":
            _background_seen(mask)
        cover, level = (alpha / 255.0, masking[name]["alpha_min"] / 255.0) if used == "alpha" else (mask.astype(float), 0.5)
        rgb = checkpoint.whitened(rgb, mask) if name == "render" and used == "color" else on_paper(rgb, alpha)
        height, width = mask.shape
        if mirrored:
            rgb, cover = rgb[:, ::-1], cover[:, ::-1]
        if s["iris"]:
            eye = core.eye_centre(rgb, s["iris"], _pixels(s["eye"], width, height, mirrored, f"{name}.eye"))
        else:
            eye = [width - s["eye"][0] if mirrored else s["eye"][0], s["eye"][1]]
        box = _pixels(s["box"] or [0, 0, width, height], width, height, mirrored, f"{name}.box")
        scans = core.line_scans(rgb, box, s["skin"], s["line_width"]) if s["edge"] == "line" else core.fill_scans(rgb, cover, box, s["skin"], level)
        got = core.measure(core.joined(*scans), eye)
        on = cover[:, box[0]] > level
        if s["edge"] == "line" and "paper" not in parameters:                       # 紙の決まりが無ければ、線を読むときと同じ明るさの所を紙とみなす
            on = rgb[:, box[0]].min(axis=1) < core.PAPER_LEVEL
        core.check_front(rgb, on, box, s["skin"], eye, got["scale"], name)

        def pixel(x, y, width=width):
            return [round(width - x if mirrored else x, 2), round(y, 2)]

        report[name] = {"image": str(inputs[name]), "eye_px": pixel(*eye), "eye_from": "iris" if s["iris"] else "manual", "edge": s["edge"],
                        "eye_to_chin_px": round(core.UNIT / got["scale"], 2), "units_per_px": round(got["scale"], 4),
                        "landmarks_px": {key: pixel(eye[0] - x / got["scale"], eye[1] + y / got["scale"]) for key, (x, y) in got["marks"].items()}}
        pictures.append(rgb)
        measured.append(got)
        eyes.append(eye)
    sheet, render = measured
    report["landmarks"] = {key: {"sheet": [round(v, 1) for v in sheet["marks"][key]], "render": [round(v, 1) for v in render["marks"][key]],
                                 "forward": round(render["marks"][key][0] - sheet["marks"][key][0], 1),
                                 "down": round(render["marks"][key][1] - sheet["marks"][key][1], 1)} for key in core.LANDMARKS}
    report["tip_radius"] = {key: {"sheet": round(sheet["radius"][key], 1), "render": round(render["radius"][key], 1)} for key in core.TIPS}
    if "overlay" in outputs:
        core.draw_profiles(pictures, measured, eyes, mirrored, outputs["overlay"])
    report.update({"pass": None, "reason": "測っただけ（合否は出さない。report_only で測るだけにできる）", "failures": []})
    return _finish(report, outputs, parameters, "横顔の照合")
