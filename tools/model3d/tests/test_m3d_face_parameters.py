"""形式の境界を各設定の読み手と突き合わせ、描画前に指摘できることを確認する。"""

from m3d_parameters import check_operations, validator
from model3d.ops import face_ops as f

REGION = {"front_y": 0, "window": {"half_width": 0.03, "z": [1, 1.1]}, "zone": {"half_width": 0.02}}
SEAM = {"depth": 0.01, "centre": 0.01, "band": 0.01}
PARTS = {"half_width": 0.1, "z": [1, 1.2], "front_y": 0, "front_limit": 0.1, "max_size": 0.1}
TONGUE = {"back_y": 0.1, "centre": 0.02}
SHAPE = {
    **{k: REGION[k] for k in ("zone", "window")},
    "seam": SEAM,
    "corner": {"radius": 0.02, "depth": 0},
    "smile": {"out": 0, "up": 0.001, "back": 0},
}
FACE = {"object": "Head", "material": "Skin"}
VIEW = {"name": "front", "azimuth": 0, "elevation": 0, "scale": 0.2}
LIGHT = {"name": "key", "direction": [0, -1, 1]}
POSE = {"bone": "Neck", "axis": "Y", "degrees": 35}
VALID = {
    "model.export_mesh": {"object": "Head", "image": None},
    "model.face_shapes": {"front_y": 0, "mouth": SHAPE},
    "model.shape_keys": {"object": "Head", "replace": False},
    "model.face_normals": {**FACE, "neck": {"centre_xy": [0, 0], "height": [1, 1.3]}},
    "model.crown_normals": {"objects": ["hair"], "centre": [0, 0, 1], "radii": [1, 1, 1], "height": [1, 2]},
    "render.face_sheet": {"object": "Head", "combos": [["rest", {}], ["eyes", {"blink": 1}]], "views": [VIEW]},
    "render.mtoon_preview": {
        "lights": [LIGHT],
        "views": [{**LIGHT, "centre": [0, 0, 1], "scale": 0.1}],
        "keys": {"Head": {"blink": 1}},
    },
    "model.mouth_bag": {**REGION, **FACE, "uv_inside": [0.5, 1], "depth": 0.02, "rings": 3, "half_height": 0.01},
    "texture.mouth_inside": {**REGION, "parts": PARTS, "tongue": TONGUE, "inside_color": [0, 1, 255]},
    "check.mouth": {**REGION, "seam": SEAM, "parts": None},
}
BAD = {
    "model.export_mesh": [{"image": ""}, {"object": False}],
    "model.face_shapes": [
        {"mouth": None},
        {"mouth": {**SHAPE, "bins": 1}},
        {"mouth": {**SHAPE, "zone": {"half_width": 0}}},
    ],
    "model.shape_keys": [{"replace": 0}, {"object": ""}],
    "model.face_normals": [{"neck": None}, {"face": {"centre": [0, 1, 2], "stretch_z": 1, "weight": 1.1}}],
    "model.crown_normals": [{"radii": [1, 0, 1]}, {"objects": ["hair", "hair"]}, {"objects": [" "]}],
    "render.face_sheet": [{"combos": [["a/b", {}]]}, {"size": 4097}, {"views": [{**VIEW, "elevation": 90}]}],
    "render.mtoon_preview": [
        {"lights": [{**LIGHT, "direction": [0, 0, 0]}]},
        {"sets": [{"name": "other"}]},
        {"armature": "Arm"},
        {"pose": [POSE]},
        {"keys": {"A": {"B": 11}}},
    ],
    "model.mouth_bag": [{"tongue_width": 1}, {"rings": 0}, {"uv_inside": [1, 1.01]}, {"last_ring_scale": 2}],
    "texture.mouth_inside": [{"grow": -1}, {"tongue_color": [1, 2.5, 3]}, {"parts": {**PARTS, "size": 2}}],
    "check.mouth": [{"parts": PARTS}, {"tongue": TONGUE}, {"bins": 1}, {"seam": {**SEAM, "depth": 0}}],
}
READERS = {
    "model.face_shapes": f.face_shapes_settings,
    "model.face_normals": f.face_normals_settings,
    "model.crown_normals": f.crown_normals_settings,
    "render.face_sheet": f.face_sheet_settings,
    "render.mtoon_preview": f.mtoon_preview_settings,
    "model.mouth_bag": f.mouth_bag_settings,
    "texture.mouth_inside": f.mouth_inside_settings,
    "check.mouth": f.mouth_check_settings,
}


def test_face_parameters(tmp_path):
    check_operations(
        tmp_path,
        VALID,
        BAD,
        {"model.export_mesh": f.COMMON | {"object", "image"}, "model.shape_keys": f.COMMON | {"object", "replace"}},
        READERS,
    )
    for name, updates in (
        ("render.mtoon_preview", {"armature": "Rig", "pose": [POSE]}),
        ("model.mouth_bag", {"uv_tongue": [0.2, 0.8], "tongue_width": 0.6}),
        ("check.mouth", {"parts": PARTS, "tongue": TONGUE}),
    ):
        params = {**VALID[name], **updates}
        validator(name).validate(params)
        READERS[name](params)


def test_brows_need_a_detection_area_and_eyes_need_odd_smoothing():
    eyes = {
        "window": REGION["window"],
        "find": {"x": [0.01, 0.05], "z": [1, 1.1], "front_y": 0},
        "iris": {"front_y": 0, "max_size": 0.1, "max_depth": 0.01, "back_y": 0.1},
        "region": {"front_y": 0, "max_part_size": 0.1},
        "close_at": 0.45,
        "iris_back": 0.01,
        "upper": {"keep": 0, "fade": 0.1},
        "lower": {"fade": 0.1},
        "brow": {"front_y": 0, "z": [1, 1.1], "min_size": 0.001, "min_z": 1},
        "smooth_px": 5,
    }
    params = {"front_y": 0, "eyes": eyes, "brows": {"forward": 0, "shapes": {"raise": {"inner": 0, "outer": 0.02}}}}
    check = validator("model.face_shapes")
    check.validate(params)
    f.face_shapes_settings(params)
    assert f.EYE_DEFAULT_KEYS <= check.schema["properties"]["eyes"]["anyOf"][0]["properties"].keys()
    for patch in ({"brow": None}, {"smooth_px": 2}, {"smile": {"arc": 0, "clip": [0, 1]}}):
        assert not check.is_valid({**params, "eyes": {**eyes, **patch}})
    assert not check.is_valid({**params, "eyes": None, "mouth": SHAPE})
