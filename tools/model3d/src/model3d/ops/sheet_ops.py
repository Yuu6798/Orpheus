"""設定画と、モデルを同じ向きから描いた絵を照らす工程（docs/model3d/sheet-match.md）。測って並べるだけで、良し悪しは決めない。"""
import math

from ..io import ToolError
from . import checkpoint_parameters, execution, register, require
from .parameter_schema import NAME, NONNEGATIVE, NUMBER, POINT, POSITIVE, array, fields, obj, parameters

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
