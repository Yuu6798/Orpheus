"""check.face_profile: 横向きの設定画と真横から描いた絵の、鼻先・唇・顎先のずれ。"""
import numpy as np
import pytest
from m3d_parameters import validator
from model3d import face_profile
from model3d.io import ToolError, read_json
from model3d.ops import get
from PIL import Image, ImageDraw, ImageOps

# 目を (0, 0)、顎の下端を 1000 とした横顔（前へ、下へ）。試験のために作った値
FACE = {"nose": (390, 340), "subnasal": (285, 470), "upper_lip": (305, 575), "mouth": (225, 640), "lower_lip": (250, 710), "chin": (185, 930),
        "menton": (70, 1000)}
SKIN, HAIR, LINE, IRIS = (245, 215, 205), (60, 45, 62), (150, 80, 70), (130, 70, 200)
VIOLET, HALF = {"b": [150, 255], "b-g": [80, 255]}, 4            # HALF: 縁をなめらかにするため、4 倍で描いて縮める


class Context:
    tools, step_dir, recipe_dir = {}, None, None


def draw(path, scale, line, face=FACE, eye=(520, 260), size=(900, 1500), mirrored=False, bangs=340):
    """1 単位 = scale 画素の横顔（左向き）。line なら白い紙に線つき、でなければ透けた背景に塗りだけ。前髪は鼻の上まで（前の端が bangs）、
    もみあげは顎の後ろ。"""
    k = scale * HALF

    def at(points):
        return [((eye[0] - f) * k, (eye[1] + d) * k) for f, d in points]
    image = Image.new("RGBA", tuple(round(v * k) for v in size), (255, 255, 255, 255 if line else 0))
    pen = ImageDraw.Draw(image)
    outline = [(250, -260), (260, 40), *face.values(), (-250, 900)]
    pen.polygon(at([*outline, (-250, -260)]), fill=(*SKIN, 255))
    if line:
        pen.line(at(outline), fill=(*LINE, 255), width=3 * HALF, joint="curve")
    pen.polygon(at([(bangs - 10, -260), (bangs, 120), (200, 60), (-330, -260)]), fill=(*HAIR, 255))
    pen.rectangle([*at([(-200, -260)])[0], *at([(-380, 1240)])[0]], fill=(*HAIR, 255))
    pen.ellipse([*at([(45, -60)])[0], *at([(-45, 60)])[0]], fill=(*IRIS, 255))
    image = image.resize((image.width // HALF, image.height // HALF), Image.Resampling.BOX)
    (ImageOps.mirror(image) if mirrored else image).convert("RGB" if line else "RGBA").save(path)
    return [(size[0] - eye[0] if mirrored else eye[0]) * scale, eye[1] * scale]


def settings(sheet_eye, render_eye, **more):
    """肌の決まりで、前髪ともみあげの輪郭を外す設定。"""
    return {"sheet": {"eye": sheet_eye, "skin": {"r-b": [30, 255]}}, "render": {"eye": render_eye, "skin": {"r": [150, 255], "b": [150, 255]}}, **more}


def run(tmp_path, parameters, **outputs):
    result = get("check.face_profile").function({"sheet": tmp_path / "sheet.png", "render": tmp_path / "render.png"},
                                                {"report_only": True, **parameters}, outputs, Context())
    assert not result.unresolved
    return result.observations[0]


def moved(**change):
    return {name: tuple(np.add(at, change.get(name, (0, 0)))) for name, at in FACE.items()}


def test_the_landmarks_of_a_known_line():
    found = face_profile.landmarks(np.array([(250, 100), *FACE.values(), (-250, 900)], float))
    assert tuple(found) == face_profile.LANDMARKS
    for name, at in FACE.items():
        assert np.linalg.norm(np.subtract(found[name], at)) < 12, name          # 角はならしで少し内へ寄る


def test_a_faint_picture_follows_alpha_min(tmp_path):
    """人物の透けの値が 100 の絵は、alpha_min を下げれば、濃い絵と同じ所を読む。下げなければ、人物が無いので止まる。"""
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    strong = run(tmp_path, parameters)
    faint = np.asarray(Image.open(tmp_path / "render.png")).copy()
    faint[:, :, 3] = np.rint(faint[:, :, 3] * (100 / 255))
    Image.fromarray(faint).save(tmp_path / "render.png")
    parameters["render"]["skin"] = {"r-b": [5, 40]}                       # 白い紙に重ねて薄くなった肌の色
    with pytest.raises(ToolError, match="0 行しか読めません"):
        run(tmp_path, {**parameters, "mask": "alpha"})
    report = run(tmp_path, {**parameters, "mask": "alpha", "alpha_min": 50})
    for name, row in report["landmarks"].items():
        assert np.linalg.norm(np.subtract(row["render"], strong["landmarks"][name]["render"])) < 3, (name, row)


def test_the_same_face_drawn_two_ways_agrees(tmp_path):
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    report = run(tmp_path, parameters, overlay=tmp_path / "overlay.png", report=tmp_path / "report.json")
    assert (report["sheet"]["edge"], report["render"]["edge"]) == ("line", "fill")
    # 線の真ん中と塗りの縁が同じ所を指す（設定画の 1.5 画素以内。設定画の 1 画素が 5 単位）
    assert report["sheet"]["eye_to_chin_px"] == pytest.approx(200, abs=0.5) and report["render"]["eye_to_chin_px"] == pytest.approx(700, abs=0.6)
    for name, row in report["landmarks"].items():
        assert np.hypot(row["forward"], row["down"]) < 7.5, (name, row)
        assert np.linalg.norm(np.subtract(row["render"], FACE[name])) < 12, (name, row)
    assert report["pass"] is None and read_json(tmp_path / "report.json")["landmarks"] == report["landmarks"]
    assert Image.open(tmp_path / "overlay.png").size == (3 * 1180 + 2 * 8, 1560)


def test_a_moved_nose_and_chin_are_found_with_their_direction(tmp_path):
    eyes = draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False, face=moved(nose=(40, 0), chin=(25, 0)))
    rows = run(tmp_path, settings(*eyes))["landmarks"]
    assert rows["nose"]["forward"] == pytest.approx(40, abs=5) and rows["chin"]["forward"] == pytest.approx(25, abs=5)
    assert all(abs(rows[name]["forward"]) < 5 for name in ("upper_lip", "mouth", "lower_lip", "menton"))


def test_a_face_looking_right_gives_the_same_numbers(tmp_path):
    left = run(tmp_path, settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False)))
    eyes = [draw(tmp_path / f"{name}.png", scale, line, mirrored=True) for name, scale, line in (("sheet", 0.2, True), ("render", 0.7, False))]
    right = run(tmp_path, settings(*eyes, facing="right"), overlay=tmp_path / "right.png")
    assert right["landmarks"] == left["landmarks"] and right["tip_radius"] == left["tip_radius"]
    # 位置は、返す前の絵の画素で返す
    assert right["render"]["landmarks_px"]["nose"][0] == pytest.approx(630 - left["render"]["landmarks_px"]["nose"][0], abs=0.02)
    with pytest.raises(ToolError, match="facing"):
        run(tmp_path, settings(*eyes))


def test_the_iris_is_found_by_its_colour(tmp_path):
    eyes = [draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False)]
    boxes = [{"box": [x - 25 * k, y - 25 * k, x + 25 * k, y + 25 * k], "rule": VIOLET} for (x, y), k in zip(eyes, (1, 3), strict=True)]
    report = run(tmp_path, settings(*boxes))
    for name, eye in zip(("sheet", "render"), eyes, strict=True):
        assert report[name]["eye_from"] == "iris" and report[name]["eye_px"] == pytest.approx(eye, abs=0.6)
    with pytest.raises(ToolError, match="瞳の色の画素がありません"):
        run(tmp_path, settings({"box": [0, 0, 20, 20], "rule": VIOLET}, eyes[1]))


def test_a_box_that_cuts_the_nose_stops(tmp_path):
    """枠の前の端が鼻先を切ると、その行だけが抜けて、鼻が低い横顔に見えてしまう。測らずに止まる。枠を広げれば、枠の無いときと同じ。"""
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    whole = run(tmp_path, parameters)
    for name, nose, box in (("sheet", 26, [0, 55, 180, 300]), ("render", 91, [0, 195, 630, 1050])):
        side = parameters[name]
        side["box"] = [nose - 8, *box[1:]]
        assert run(tmp_path, parameters)["landmarks"] == whole["landmarks"], name
        side["box"] = [nose + 9, *box[1:]]
        with pytest.raises(ToolError, match=f"{name}: 顔が box の前の端にかかっています"):
            run(tmp_path, parameters)
        del side["box"]


def test_hair_across_the_front_of_the_box_does_not_stop(tmp_path):
    """鼻より前へ出た前髪が枠の前の端を横切っても、顔が枠の中にあれば測る。髪は肌の色の決まりで外してあるので、数も枠の無いときと同じ。"""
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True, bangs=470), draw(tmp_path / "render.png", 0.7, line=False, bangs=470))
    whole = run(tmp_path, parameters)["landmarks"]
    for name, front, box in (("sheet", 18, [55, 180, 300]), ("render", 63, [195, 630, 1050])):     # 前髪の端は 10・35、鼻先は 26・91
        parameters[name]["box"] = [front, *box]
    for name, row in run(tmp_path, parameters)["landmarks"].items():
        assert np.abs(np.subtract([row["sheet"], row["render"]], [whole[name]["sheet"], whole[name]["render"]])).max() < 1.5, name     # 線の上の 1 刻み
    del parameters["render"]["skin"]                                                                 # 髪を外さなければ、髪も測る輪郭
    with pytest.raises(ToolError, match="render: 顔が box の前の端にかかっています"):
        run(tmp_path, parameters)


def test_guide_lines_across_the_face_do_not_stop(tmp_path):
    """設定画の高さをそろえる細い線が何本も顔を横切っていても、その行をとばして測る。"""
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    parameters["sheet"] = {"eye": parameters["sheet"]["eye"], "box": [10, 60, 100, 300]}               # 線の色では外さない（髪は枠の外）
    plain = run(tmp_path, parameters)["landmarks"]
    sheet = np.asarray(Image.open(tmp_path / "sheet.png")).copy()
    for row in range(70, 250, 20):                                                                   # 1 画素が 5。9 本で、目から顎の行の 5%
        sheet[row, sheet[row].min(axis=1) > 235] = (170, 200, 235)
    Image.fromarray(sheet).save(tmp_path / "sheet.png")
    for name, row in run(tmp_path, parameters)["landmarks"].items():
        assert np.linalg.norm(np.subtract(row["sheet"], plain[name]["sheet"])) < 10, name


@pytest.mark.parametrize("paper, rule", [((255, 250, 240), None), ((245, 232, 215), {"r": [242, 248], "g": [229, 235], "b": [212, 218]})])
def test_a_sheet_on_tinted_paper_is_read_by_its_lines(tmp_path, paper, rule):
    """線で読む設定画は、紙に色があっても、白い紙と同じに測れる。濃い色の紙では、紙の色の決まり paper を渡す（無いと、顔と見分けられずに止まる）。"""
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    white = run(tmp_path, parameters)["landmarks"]
    tint = np.asarray(Image.open(tmp_path / "sheet.png")) * (np.array(paper) / 255)
    Image.fromarray(np.rint(tint).astype(np.uint8)).save(tmp_path / "sheet.png")
    if rule:
        with pytest.raises(ToolError, match="sheet: 顔が box の前の端にかかっています.*paper"):
            run(tmp_path, parameters)
        parameters["paper"] = rule
    for name, row in run(tmp_path, parameters)["landmarks"].items():
        assert np.linalg.norm(np.subtract(row["sheet"], white[name]["sheet"])) < 15, name          # 設定画の 1 画素が 5


def test_a_closed_face_without_lips_stops(tmp_path):
    flat = {**FACE, **{name: (390 - (d - 340) * 220 / 590, d) for name, (_, d) in FACE.items() if name in ("subnasal", "upper_lip", "mouth", "lower_lip")}}
    eyes = draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False, face=flat)
    with pytest.raises(ToolError, match="くぼみが見つかりません"):
        run(tmp_path, settings(*eyes))


def test_smoothing_edges_and_circles():
    """scipy のならしと同じ値。縁は画素の間まで読み、円に当てはめた半径は円の半径。"""
    values = np.cumsum(np.random.default_rng(3).normal(size=80))
    filters = pytest.importorskip("scipy.ndimage")
    for mode, theirs in (("edge", "nearest"), ("symmetric", "reflect")):
        assert np.allclose(face_profile.smoothed(values, 5.0, mode), filters.gaussian_filter1d(values, 5.0, mode=theirs, truncate=4.0), atol=1e-12)
    cover = np.zeros((40, 40))
    cover[:, 21:] = 1
    cover[:, 20] = 0.25                                                          # 画素 20 の右の 1/4 だけが人物 = 縁は 20.75
    across = face_profile.fill_scans(np.full((40, 40, 3), 200, np.uint8), cover, (0, 0, 40, 40))[0]
    assert np.allclose(across[:, 0], 20 + 0.5 + 1 / 3)                           # 0.25 → 1 の間を比例で割った、0.5 になる所
    angle = np.linspace(-1.2, 1.2, 200)
    circle = 90 * np.column_stack([np.cos(angle), np.sin(angle)])
    assert face_profile.tip_radius(circle, circle[100]) == pytest.approx(90, abs=0.1)


@pytest.mark.parametrize("change, message", [
    ({"sheet": None}, "sheet は"), ({"sheet": {"box": [0, 0, 10, 10]}}, "eye は必須"), ({"sheet": {"eye": [1]}}, "sheet.eye は"),
    ({"render": {"eye": {"box": [0, 0, 9, 9]}}}, "render.eye は"), ({"render": {"eye": [364, 182], "edge": "ink"}}, "render.edge は"),
    ({"render": {"eye": [364, 182], "box": [9, 9, 1, 20]}}, "render.box は"), ({"render": {"eye": [364, 182], "box": [9000, 9, 9100, 20]}}, "外です"),
    ({"sheet": {"eye": [104, 52], "line_width": 0}}, "line_width は"), ({"facing": "front"}, "facing は"), ({"size": 1}, "size"),
    ({"render": {"eye": [364, 1000]}}, "より下にありません")])
def test_bad_settings_stop(tmp_path, change, message):
    parameters = settings(draw(tmp_path / "sheet.png", 0.2, line=True), draw(tmp_path / "render.png", 0.7, line=False))
    with pytest.raises(ToolError, match=message):
        run(tmp_path, {**parameters, **change})


def test_the_published_settings():
    check = validator("check.face_profile")
    good = settings([104, 52], {"box": [1, 2, 3, 4], "rule": VIOLET}, facing="right", report_only=True)
    assert not list(check.iter_errors(good))
    for bad in ({}, {"sheet": good["sheet"]}, {**good, "facing": "up"}, {**good, "sheet": {"box": [0, 0, 1, 1]}}, {**good, "size": 3},
                {**good, "render": {"eye": [1, 2], "edge": "both"}}):
        assert list(check.iter_errors(bad)), bad
