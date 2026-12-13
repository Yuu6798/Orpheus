"""立ち絵やモデルの比較と補正。画像内の位置・各部の大小関係は操作側で照合する。"""

from .parameter_schema import (
    BLENDER,
    COUNT,
    EXTENSIONS,
    FLAG,
    INDEX,
    INTEGER,
    NAME,
    NAMES,
    NONNEGATIVE,
    NUMBER,
    POSITIVE,
    UNIT,
    VECTOR,
    array,
    fields,
    has,
    nullable,
    obj,
    when,
)

COLOR_FACTOR = obj({**EXTENSIONS, "materials": NAMES}, ("materials",))

COLOR = {
    "anyOf": [{**NAME, "pattern": "^#[0-9a-fA-F]{6}$", "maxLength": 7}, array(UNIT, 3)],
    "description": "sRGB の #RRGGBB または線形 RGB の 3 値（0〜1）。",
}
MAX_FLOAT = float.fromhex("0x1.fffffep127")
SCALAR = {**NUMBER, "minimum": -MAX_FLOAT, "maximum": MAX_FLOAT}
MATERIAL_PROPERTIES = {
    "shade_color_factor": COLOR,
    "parametric_rim_color_factor": COLOR,
    "matcap_factor": COLOR,
    "shading_toony_factor": UNIT,
    "shading_shift_factor": SCALAR,
    "parametric_rim_fresnel_power_factor": {**SCALAR, "minimum": 0},
    "parametric_rim_lift_factor": SCALAR,
    "rim_lighting_mix_factor": UNIT,
    "matcap_texture": {**NAME, "not": {"const": "blend"}, "description": "画像を渡した入力の名前。"},
}
MATERIAL = obj(
    {**MATERIAL_PROPERTIES, "optional": FLAG}, anyOf=[{"required": [key]} for key in MATERIAL_PROPERTIES]
)
MTOON_PARAMS = obj(
    {
        **EXTENSIONS,
        "materials": {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {**NAME, "pattern": r"\S"},
            "additionalProperties": MATERIAL,
        },
    },
    ("materials",),
)

RATIO = {**POSITIVE, "maximum": 1}
NECK_JUNCTION = obj(
    {
        **EXTENSIONS,
        "body": NAME,
        "neck_bone": NAME,
        "head_bone": NAME,
        "armature": nullable(NAME),
        "remove_groups": array(NAME, uniqueItems=True),
        "ramp_from_z": NUMBER,
        "radius": POSITIVE,
        "plug_height": POSITIVE,
        "plug_from_below_top": NONNEGATIVE,
        "head_weight_top": RATIO,
        "head_weight": {"enum": ["add", "set"]},
        "plug_inset": POSITIVE,
        "plug_top_scale": NONNEGATIVE,
        "uv_band": POSITIVE,
        "recolour_below": NONNEGATIVE,
        "slab": POSITIVE,
        "cap": NONNEGATIVE,
        "plug_rings": COUNT,
        "plug_segments": {**INTEGER, "minimum": 3},
    },
    (
        "body",
        "neck_bone",
        "head_bone",
        "ramp_from_z",
        "radius",
        "plug_height",
        "plug_from_below_top",
        "head_weight_top",
    ),
)

REPORT = {"strict": FLAG, "report_only": FLAG}
CHANNELS = ("r", "g", "b", "r-g", "r-b", "g-r", "g-b", "b-r", "b-g")
RULE = obj(
    {name: array({**INTEGER, "minimum": -255, "maximum": 255}, 2) for name in CHANNELS},
    minProperties=1,
    description="画素の色、または色の差の [下限, 上限]（両端を含む）。",
)
MASK = {
    **REPORT,
    "mask": {"enum": ["auto", "alpha", "color"]},
    "background": RULE,
    "alpha_min": {**INDEX, "maximum": 254},
}
ROW = fields({"name": NAME, "at": UNIT, "kind": {"enum": ["torso", "arms", "legs"]}})
TPOSE = {"anyOf": [{"const": True}, obj({"waist_range": array(RATIO, 2), "step": RATIO})]}
ILLUSTRATION = obj(
    {
        **MASK,
        "top_y": nullable(INDEX),
        "chin_y": nullable(INDEX),
        "min_run": COUNT,
        "rows": array(ROW, minItems=1, uniqueItems=True),
        "tpose": TPOSE,
    },
    **when(
        has("tpose"),
        {"not": {"anyOf": [{"required": [key]} for key in ("rows", "top_y", "chin_y", "min_run")]}},
        has("rows"),
    ),
)
BODY_IMAGE = obj({**MASK, "min_run": COUNT})
FIND_EYES = {**MASK, "iris": RULE, "kernel": {**COUNT, "maximum": 15}}
EYES = nullable(array(NUMBER, 4, description="左右の目の位置 [左 x, 左 y, 右 x, 右 y]。"))
FACE_IMAGE = obj(
    {**FIND_EYES, "size": {**INTEGER, "minimum": 20, "maximum": 1000}, "reference_eyes": EYES, "head_eyes": EYES},
    anyOf=[has("iris"), {"allOf": [has("reference_eyes"), has("head_eyes")]}],
)
MARK = obj(
    {
        "name": NAME,
        "rule": RULE,
        "range": array(UNIT, 2),
        "pick": {"enum": ["top", "bottom"]},
        "least": COUNT,
        "strip": {**POSITIVE, "maximum": 0.5},
    },
    ("name", "rule", "range", "pick"),
)
THREE_VIEW = obj({**FIND_EYES, "marks": nullable(array(MARK, uniqueItems=True))})

FACE_LENGTH = obj(
    {
        "eye_y": NONNEGATIVE,
        "chin_y": NONNEGATIVE,
        "d": POSITIVE,
        "k": {**POSITIVE, "exclusiveMaximum": 2},
        "start": NONNEGATIVE,
        "above_band": {"enum": ["resample", "copy"]},
    },
    ("eye_y", "chin_y", "d", "k"),
)
CANDIDATE = obj(
    {
        **BLENDER,
        **REPORT,
        "kind": {"enum": ["body", "head"], "default": "body"},
        "gap": NONNEGATIVE,
        "thigh_at": RATIO,
        "slices": array(UNIT),
        "size": array({**INTEGER, "minimum": 16, "maximum": 4096}, 2),
    },
    **when(has("kind", {"const": "head"}), {"not": {"required": ["thigh_at"]}}),
)

ASSEMBLY = obj(
    {
        **BLENDER,
        **REPORT,
        "body": NAMES,
        "head": NAMES,
        "hair": NAMES,
        "reference": fields({"top_U": POSITIVE, "chin_U": POSITIVE}),
        "anchor": fields({"z": NUMBER, "gap": NONNEGATIVE, "heads": {**NUMBER, "exclusiveMinimum": 1}}),
        "place": obj({"scale": POSITIVE, "z": NUMBER, "y": NUMBER}, minProperties=1),
        "pivot": nullable(VECTOR),
        "bust": obj({"size": POSITIVE, "drop": NUMBER}, minProperties=1),
        "illustration_rows": fields({key: NUMBER for key in ("sole", "waist", "top", "chin")}),
        "sheet_scale": RATIO,
    },
    ("body", "head", "hair"),
    anyOf=[has("reference"), has("anchor"), has("place", {"required": ["scale", "z"]})],
)
