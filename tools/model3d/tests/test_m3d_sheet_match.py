"""check.sheet_match: 設定画と描いた絵の、輪郭の重なり・離れ方・色の差。"""
import numpy as np
import pytest
from m3d_parameters import validator
from model3d import checkpoint, color_marks, sheet_match
from model3d.io import ToolError, read_json
from model3d.ops import get
from model3d.texture import rgb_to_lab
from PIL import Image, ImageDraw

SKIN, CLOTH, GUIDE = (240, 205, 190), (70, 60, 130), (205, 205, 210)
AT = {"center": [60, 85], "height": 170}              # 描いた絵の枠: 設定画の (0, 0)〜(120, 170)。倍率 3
PLACES = {"頬": [44, 24, 56, 36], "服": [40, 100, 60, 130]}


class Context:
    tools, step_dir, recipe_dir = {}, None, None


def person(draw, x=0, k=1, arm=20, cloth=CLOTH):
    """頭の円（高さ 10〜50）・首・胴（54〜150）・右へ伸びた腕（長さ arm）の人物。身長 140。"""
    def box(x0, y0, x1, y1):
        return [(x + x0) * k, y0 * k, (x + x1) * k - 1, y1 * k - 1]
    draw.ellipse(box(30, 10, 70, 50), fill=SKIN)
    draw.rectangle(box(42, 46, 58, 54), fill=SKIN)
    draw.rectangle(box(30, 54, 70, 150), fill=cloth)
    draw.rectangle(box(70, 60, 70 + arm, 75), fill=cloth)


@pytest.fixture
def pictures(tmp_path):
    """設定画（白い紙に、向きの違う 2 人・細い案内線・文字の代わりの四角）と、1 人目を 3 倍で描いた透けの絵を作る関数。"""
    sheet = Image.new("RGB", (300, 180), "white")
    draw = ImageDraw.Draw(sheet)
    person(draw)
    person(draw, x=150)
    for y in (30, 100):
        draw.line([(0, y), (300, y)], fill=GUIDE)
    draw.rectangle([4, 160, 24, 168], fill=(20, 20, 20))
    sheet.save(tmp_path / "sheet.png")

    def render(name="render.png", **change):
        image = Image.new("RGBA", (360, 510), (0, 0, 0, 0))
        person(ImageDraw.Draw(image), k=3, **{**change, "cloth": (*change.get("cloth", CLOTH), 255)})
        image.save(tmp_path / name)
        return {"sheet": tmp_path / "sheet.png", "render": tmp_path / name}
    return render


def run(inputs, parameters=None, **outputs):
    result = get("check.sheet_match").function(inputs, {"at": AT, "guide_lines": [1, 1], "report_only": True, **(parameters or {})}, outputs, Context())
    assert not result.unresolved
    return result.observations[0]


def test_the_same_figure_matches_and_neighbours_do_not_count(pictures, tmp_path):
    report = run(pictures(), overlay=tmp_path / "overlay.png", report=tmp_path / "report.json")
    assert report["scale"] == 3 and report["mask"] == {"sheet": "color", "render": "alpha"}
    # 頭から足まで。文字も隣の人物も入らない。設定画の縁は、にじみの外側で読むので、3 倍に拡大した 1 画素（設定画の 1/3 画素）だけ太る
    assert report["span_px"] == pytest.approx(140, abs=0.7)
    assert report["overlap"] > 0.97 and report["distance"]["mean_px"] < 0.4 and report["distance"]["max_px"] < 0.8
    assert Image.open(tmp_path / "overlay.png").size == (360 * 3 + 16, 510)
    assert read_json(tmp_path / "report.json")["overlap"] == report["overlap"]


@pytest.mark.parametrize("arm, outer, tip", [(28, "render", 98), (12, "sheet", 90)])
def test_the_place_and_side_of_the_largest_gap(pictures, arm, outer, tip):
    report = run(pictures(arm=arm))
    first = report["worst"][0]
    assert first["outer"] == outer and first["distance_px"] == pytest.approx(8, abs=0.5) and first["percent"] == pytest.approx(8 / 140 * 100, abs=0.4)
    assert first["at"][0] == pytest.approx(tip, abs=0.6) and 59 <= first["at"][1] <= 76
    assert report["distance"]["max_px"] == first["distance_px"] and len(report["worst"]) == 5
    spots = np.array([row["at"] for row in report["worst"]])
    assert min(np.linalg.norm(a - b) for i, a in enumerate(spots) for b in spots[:i]) >= 0.05 * 139       # 同じ所を何度も挙げない


def test_colours_are_compared_in_named_boxes(pictures):
    other = (90, 60, 130)
    report = run(pictures(cloth=other), {"places": PLACES})
    want = float(np.linalg.norm(rgb_to_lab(np.array(CLOTH)) - rgb_to_lab(np.array(other))))
    assert report["places"]["服"]["difference"] == pytest.approx(want, abs=1.2)       # 案内線が 1 本通っている分だけ動く
    assert report["places"]["頬"]["difference"] < 1.5 and report["places"]["頬"]["figure"] == [1.0, 1.0]
    assert report["color_difference"]["max_at"] == "服"
    assert run(pictures(), {"places": {"服": [40, 104, 60, 130]}})["color_difference"]["max"] < 0.2


def test_holes_are_filled_and_rows_limit_the_range(pictures):
    inputs = pictures()
    same = run(inputs)["overlap"]
    sheet = Image.open(inputs["sheet"])
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([45, 110, 48, 113], fill="white")                              # 4 × 4 の照り
    draw.rectangle([35, 120, 65, 145], fill="white")                              # 31 × 26 の、紙と同じ白の布
    sheet.save(inputs["sheet"])
    every = run(inputs)                                                           # 既定: 全部ふさいで、外側の輪郭だけを比べる
    assert every["overlap"] == pytest.approx(same, abs=0.001) and every["distance"]["max_px"] < 0.8
    assert every["filled"]["sheet"]["count"] == 2 and every["filled"]["sheet"]["largest_px"] == pytest.approx(31 * 26, abs=40)
    assert every["filled"]["render"] == {"count": 0, "largest_px": 0}
    open_, filled = (run(inputs, {"fill": n})["overlap"] for n in (0, 40))
    area = (np.asarray(Image.open(inputs["render"]))[:, :, 3] > 128).sum() / 9
    assert 9 / area < filled - open_ < 16 / area and filled == pytest.approx(same - 31 * 26 / area, abs=0.015)
    report = run(inputs, {"rows": [10, 90], "fill": 40})
    assert report["span_px"] == 80 and report["overlap"] > 0.96                   # 90 行より下のすき間は入らない
    assert report["distance"]["max_percent"] == pytest.approx(report["distance"]["max_px"] / 80 * 100, abs=0.01)


def test_the_distance_of_two_squares():
    sheet, render = np.zeros((40, 60), bool), np.zeros((40, 60), bool)
    sheet[10:30, 10:30], render[10:30, 14:34] = True, True                        # 20 画素の四角を、右へ 4 画素ずらす
    got = sheet_match.match(sheet, render, (0, 40), 2.0, (100, 200), 10.0)
    assert got["overlap"] == round(16 / 24, 4)
    # 外へ出た辺 20 点は 4。上下の辺の、重ならない 3 点ずつは 1・2・3。相手の中へ入った辺 18 点は、上下の辺が近い所で 1・2・3、ほかは 4。残り 32 点は 0
    edge = [4] * 20 + [1, 2, 3] * 2 + [1, 2, 3, *[4] * 12, 3, 2, 1] + [0] * 32
    assert len(edge) == 76 and got["distance"]["mean_px"] == np.mean(edge) / 2 == 1                 # 倍率 2 なので、設定画の画素では半分
    assert got["distance"]["p95_px"] == got["distance"]["max_px"] == 2 and got["distance"]["max_percent"] == 20
    assert got["worst"][0] == {"at": [116.8, 205.2], "distance_px": 2.0, "percent": 20.0, "outer": "render"}
    spots = sheet_match.match(sheet, render, (0, 40), 2.0, (100, 200), 100.0)["worst"]              # 左では足りず、右では外へ出ている
    assert {(row["at"][0] > 111, row["outer"]) for row in spots} == {(False, "sheet"), (True, "render")}


def test_the_lines_past_the_range_are_still_the_nearest_ones():
    sheet, render = np.zeros((60, 40), bool), np.zeros((60, 40), bool)
    sheet[10:44, 5:35], render[10:40, 5:35] = True, True                          # 足の裏が、設定画では 4 画素下（範囲の外）
    got = sheet_match.match(sheet, render, (0, 41), 1.0, (0, 0), 40.0)
    assert got["distance"]["max_px"] == 4 and got["overlap"] == round(30 / 31, 4)  # 範囲の端で切れた線を、遠い所とまちがえない


def test_a_range_with_only_one_of_the_figures():
    """範囲の中に片方の人物しか無くても、はみ出しを、範囲の外にある相手の輪郭からの距離で測る。どちらも無ければ止まる。"""
    sheet, render = np.zeros((60, 40), bool), np.zeros((60, 40), bool)
    sheet[10:30, 5:35], render[10:40, 5:35] = True, True                          # 足もとが、描いた絵では 10 画素下
    for (first, second), outer in (((sheet, render), "render"), ((render, sheet), "sheet")):
        got = sheet_match.match(first, second, (32, 60), 1.0, (0, 0), 20.0)
        assert got["overlap"] == 0 and got["distance"]["max_px"] == 10 and got["worst"][0]["outer"] == outer
    for first, second, rows in ((sheet, render, (45, 60)), (np.zeros_like(sheet), render, (10, 40)), (sheet, np.zeros_like(sheet), (10, 40))):
        with pytest.raises(ToolError, match="輪郭がありません"):
            sheet_match.match(first, second, rows, 1.0, (0, 0), 20.0)


def test_the_outside_is_never_a_hole():
    ring = np.ones((9, 9), bool)
    ring[2:4, 2:4], ring[6, 0:3], ring[0, 8] = False, False, False                # 中の穴 4 画素と、端につながるすき間 2 つ
    filled, holes = sheet_match.fill_holes(ring)
    assert holes.tolist() == [4] and filled[2:4, 2:4].all() and not filled[6, 0:3].any() and not filled[0, 8]
    assert sheet_match.fill_holes(ring, 4)[1].tolist() == [] and sheet_match.fill_holes(ring, 5)[1].tolist() == [4]


def test_a_frame_past_the_edge_and_a_transparent_sheet(pictures, tmp_path):
    inputs = pictures()
    shifted = run(inputs, {"at": {"center": [30, 85], "height": 170}})                # 枠の左は紙の外。そこは比べない
    assert shifted["overlap"] < 0.7
    figure = Image.new("RGBA", (120, 170), (0, 0, 0, 0))
    person(ImageDraw.Draw(figure), cloth=(*CLOTH, 255))
    figure.save(tmp_path / "clear.png")
    report = run({**inputs, "sheet": tmp_path / "clear.png"}, {"at": {"center": [60, 85], "height": 170}})
    assert report["mask"]["sheet"] == "alpha" and report["overlap"] > 0.985
    # 透けの値を持つだけの（どこも透けていない）設定画は、枠が紙の外へ出ても、透けの無い絵と同じ結果になる
    Image.open(inputs["sheet"]).convert("RGBA").save(tmp_path / "opaque.png")
    assert run({**inputs, "sheet": tmp_path / "opaque.png"}, {"at": {"center": [30, 85], "height": 170}}) == {**shifted, "sheet": str(tmp_path / "opaque.png")}
    whole = get("check.sheet_match").function({**inputs, "sheet": tmp_path / "clear.png"}, {}, {}, Context())
    assert whole.observations[0]["at"] == {"center": [60, 85], "height": 170} and "測っただけ" in whole.unresolved[0]


def test_labels_match_a_flood_fill_and_openings_can_be_oblong():
    rng = np.random.default_rng(3)
    for diagonal in (True, False):
        mask = rng.random((17, 23)) < 0.45
        labels, total = color_marks.components(mask, diagonal)
        seen, count = np.zeros(mask.shape, int), 0
        steps = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (diagonal or not (dy and dx))]
        for start in zip(*np.nonzero(mask), strict=True):
            if seen[start]:
                continue
            count, stack = count + 1, [start]
            seen[start] = count
            while stack:
                y, x = stack.pop()
                for dy, dx in steps:
                    p = (y + dy, x + dx)
                    if 0 <= p[0] < 17 and 0 <= p[1] < 23 and mask[p] and not seen[p]:
                        seen[p] = count
                        stack.append(p)
        assert total == count and (labels > 0).tolist() == mask.tolist()
        assert len({(a, b) for a, b in zip(labels[mask].tolist(), seen[mask].tolist(), strict=True)}) == count     # 番号は違っても、分け方は同じ
    bars = np.zeros((20, 20), bool)
    bars[4:6, :], bars[10:13, 2:18] = True, True
    assert checkpoint.open_mask(bars, (1, 3)).any(axis=1).nonzero()[0].tolist() == [10, 11, 12]        # 縦 3 で開くと、2 画素の横線だけが消える
    assert checkpoint.open_mask(bars, 3).tolist() == checkpoint.open_mask(bars, (3, 3)).tolist()


def test_bad_settings_stop(pictures):
    inputs = pictures()
    for parameters, message in (({"at": {"center": [900, 85], "height": 170}}, "外です"), ({"at": {"height": 170}}, "at は"),
                                ({"at": {"center": [60, 85], "height": 1e6}}, "大きすぎます"),
                                ({"rows": [90, 20]}, "上 < 下"), ({"rows": [400, 500]}, "外です"), ({"guide_lines": [1]}, "2 つの有限の数"),
                                ({"fill": -1}, "0 以上"), ({"places": {"a": [1, 2, 1, 5]}}, "左 < 右"), ({"places": {"a": [100, 20, 140, 40]}}, "枠の外"),
                                ({"paper": {"g": [0, 255]}}, "人物の画素がありません"), ({"wobble": 1}, "知らないパラメーター")):
        with pytest.raises(ToolError, match=message):
            run(inputs, parameters)


def test_a_white_background_needs_its_colour_rule(pictures, tmp_path):
    inputs = pictures()
    clear = Image.open(inputs["render"])
    Image.alpha_composite(Image.new("RGBA", clear.size, "white"), clear).convert("RGB").save(tmp_path / "white.png")
    white = {**inputs, "render": tmp_path / "white.png"}
    with pytest.raises(ToolError, match="背景を透かして描くか"):
        run(white)
    seen = run(white, {"background": {"r": [236, 255], "g": [236, 255], "b": [236, 255]}})
    assert seen["mask"]["render"] == "color" and seen["overlap"] == run(inputs)["overlap"]


def test_the_published_settings():
    check = validator("check.sheet_match")
    check.validate({"at": AT, "rows": [30, 966], "guide_lines": [1, 2], "fill": 40, "places": PLACES, "mask": "alpha", "alpha_min": 127, "report_only": True})
    check.validate({})
    for bad in ({"at": {"center": [1, 2]}}, {"at": {"center": [1, 2], "height": 0}}, {"rows": [1]}, {"places": {}}, {"places": {"a": [1, 2, 3]}}, {"fill": -1}):
        assert not check.is_valid(bad), bad
