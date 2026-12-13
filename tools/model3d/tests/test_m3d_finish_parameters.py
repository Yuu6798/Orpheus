"""題字・分割・残像と合成の事前検査。"""

from m3d_parameters import check_operations, validator
from model3d import title
from model3d.ops import assemble_ops as a
from model3d.ops import composite_ops as c
from model3d.ops import finish_ops as f
from model3d.ops import finish_parameters as schema
from model3d.ops import title_ops as t

TEXT = {"text": "Sample", "center": [540, 320], "size": 48}
BORDER = {"left": 20, "right": 40, "seed": 1, "steps": 8, "jag": 2}
PANEL = {"range": [2, 6], "bands": [{"source": "main"}, {"source": "b"}], "borders": [BORDER]}
VALID = {
    "render.assemble": {"audio_bitrate": "192k", "fade_in": {"start": 0, "duration": 1}, "preset": "fast"},
    "render.title": {"start": 0, "layers": [TEXT], "shadow": None},
    "render.panels": {"panels": [PANEL], "line": None},
    "render.afterimage": {
        "source": 2,
        "span": [3, 6],
        "amount": 1.5,
        "decay_frames": 0.8,
        "threshold": 0.9,
        "blur": 1,
        "color": [0, 1, 0.5],
    },
    "render.composite_fx": {"effect_dir": "overlay", "update_ranges": [[1, 2]], "opacity": 0.8},
}
BAD = {
    "render.assemble": [{"audio_bitrate": "0k"}, {"fade_in": {"start": 1, "duration": 0}}, {"crf": 52}],
    "render.title": [
        {"layers": [{**TEXT, "image": "test.png"}]},
        {"layers": [{"text": "A", "center": [0, 0]}]},
        {"layers": [{"image": "file", "center": [0, 0], "font": None}]},
        {"layers": [{**TEXT, "opacity": 2}]},
    ],
    "render.panels": [
        {"panels": [{**PANEL, "bands": [{"source": "main"}]}]},
        {"panels": [{**PANEL, "borders": [{**BORDER, "steps": 0}]}]},
        {"line": {"settle": 2}},
    ],
    "render.afterimage": [{"threshold": 1}, {"span": [0, 5]}, {"color": [255, 255, 255]}, {"amount": 0}],
    "render.composite_fx": [
        {"mode": "replace"},
        {"opacity": -1},
        {"update_ranges": []},
        {"update_ranges": [[0, 2]]},
    ],
}
KEYS = {
    "render.assemble": a.ASSEMBLE_PARAMETERS,
    "render.title": t.TITLE_PARAMETERS,
    "render.panels": f.PANEL_PARAMETERS,
    "render.afterimage": f.AFTERIMAGE_PARAMETERS,
}


def test_finish_parameters(tmp_path):
    readers = {
        "render.assemble": lambda p: a._fade(p["fade_in"], "fade_in"),
        "render.title": lambda p: t.layer_settings(p["layers"][0], 0, tmp_path),
        "render.panels": lambda p: f.panel_settings(p["panels"][0], 0),
        "render.afterimage": lambda p: f._span(p["span"], "span"),
        "render.composite_fx": lambda p: c._selected(p["update_ranges"], 1, 5),
    }
    check_operations(tmp_path, VALID, BAD, KEYS, readers)
    for spec, keys in (
        (schema.LAYER, t.LAYER_KEYS),
        (schema.PANEL, f.PANEL_KEYS),
        (schema.LINE, f.LINE_KEYS),
        (schema.BAND, f.BAND_KEYS),
        (schema.BORDER, f.BORDER_KEYS),
    ):
        assert set(spec["properties"]) == keys
    assert set(schema.TEXT_FIELDS) == t.TEXT_ONLY
    assert set(schema.LAYER["properties"]["blend"]["enum"]) == set(title.BLENDS)
    assert set(schema.ASSEMBLE["properties"]["preset"]["enum"]) == set(a.PRESETS)
    assert set(schema.BAND["properties"]["source"]["enum"]) == set(f.SOURCES)


def test_direct_input_and_manifest_modes():
    for name in KEYS:
        check = validator(name)
        direct = {**VALID[name], "range": [1, 6], "frames_dir": "frames", "fps": 30}
        check.validate(direct)
        for key in ("frames_dir", "fps"):
            assert not check.is_valid({**direct, key: None})
        check.validate({**VALID[name], "frames_dir": "frames"})
    check = validator("render.composite_fx")
    check.validate({"update_ranges": [[2, 2]]})
    assert not check.is_valid({"face_protection": 0.3})
