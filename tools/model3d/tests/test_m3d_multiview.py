"""何枚かの視点から初期モデルを作る口（generate.initial_model_views）と、輪郭から削る生成器。学習モデルの生成器は偽物で口だけを試す。"""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import generate, multiview
from model3d.io import ToolError, read_json
from model3d.mesh import Mesh
from model3d.ops import get
from model3d.ops.multiview_ops import view_angles

BACKENDS = Path(__file__).resolve().parents[1] / "backends"
COLORS = {"front": (220, 40, 40), "left": (40, 220, 40), "back": (40, 40, 220), "right": (220, 220, 40)}
BOXES = [((-.12, -.08, 0), (.12, .08, .8)), ((-.08, -.08, .8), (.08, .08, 1)), ((.12, -.04, .6), (.4, .04, .68)), ((-.06, .08, .45), (.06, .2, .7))]


def load(name):
    spec = importlib.util.spec_from_file_location(f"m3d_backend_{name}", BACKENDS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def person():
    """左右と前後で形の違う合成の物（左手だけ横に出し、背に荷物のある箱の人）。"""
    points, faces = [], []
    for (x0, y0, z0), (x1, y1, z1) in BOXES:
        faces += [[i + len(points) for i in face] for face in ([0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5])]
        points += [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    return Mesh(np.array(points, float), faces)


def drawn(mesh, azimuth, height=200, shift=(0, 0), color=(200, 80, 60)):
    shape = multiview.silhouette(mesh.vertices, mesh.triangles()[0], azimuth, {"side": 300, "foreground_height": height})
    pixels = np.zeros((340, 340, 4), np.uint8)
    pixels[20 + shift[1]:320 + shift[1], 20 + shift[0]:320 + shift[0]][shape] = (*color, 255)
    return pixels


def write_views(folder, mesh, names=tuple(COLORS)):
    """視点ごとに、置き方と大きさを変えた絵を書く。"""
    return {name: generate.save_rgba(drawn(mesh, multiview.AZIMUTHS[name], 200 + 14 * k, (3 * k, -2 * k), COLORS[name]), folder / f"{name}.png")
            for k, name in enumerate(names)}


def run(tmp_path, inputs, parameters=None, config=None):
    config = config or {"tool": "visual-hull", "version": "1", "kind": "multi_view", "outputs": {"obj": "initial_model.obj", "result": "result.json"},
                        "argv": [sys.executable, str(BACKENDS / "visual_hull_initial_model.py"), "{views}", "{out_dir}", "--resolution", "{resolution}"]}

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path / "step", tmp_path
    result = get("generate.initial_model_views").function(inputs, {"backend": config, "resolution": 96, **(parameters or {})},
                                                          {"mesh": tmp_path / "mesh.json", "record": tmp_path / "record.json"}, Context())
    return result, read_json(tmp_path / "record.json")


def test_views_are_levelled_and_compared():
    images = {name: drawn(person(), multiview.AZIMUTHS[name], height=180 + 10 * k) for k, name in enumerate(COLORS)}
    squares, layout = multiview.prepare(images)
    assert len({pixels.shape for pixels in squares.values()}) == 1 and layout["views"]["front"]["scale"] == pytest.approx(210 / 180, abs=.01)
    assert {int((pixels[:, :, 3] >= 128).any(1).sum()) for pixels in squares.values()} <= {layout["foreground_height"] - 1, layout["foreground_height"]}
    pairs = multiview.opposite(squares, multiview.AZIMUTHS)
    assert [pair["views"] for pair in pairs] == [["front", "back"], ["left", "right"]] and min(pair["overlap"] for pair in pairs) > .94
    unlike = multiview.opposite({**squares, "back": squares["front"]}, multiview.AZIMUTHS)
    assert min(pair["overlap"] for pair in unlike) < .85


def test_carving_the_silhouettes_gives_back_the_shape(tmp_path):
    mesh = person()
    result, record = run(tmp_path, write_views(tmp_path, mesh))
    made = Mesh.load(tmp_path / "mesh.json")
    assert result.review and len(result.unresolved) == 1 and min(row["overlap"] for row in record["silhouettes"]) > .92
    # 正面と横の輪郭だけなので、手の奥行きと荷物の幅は胴と同じになる（本当の体積 0.0412 の約 1.2 倍。手で足した値）
    hull = .24 * .16 * .45 + .24 * .28 * .15 + .52 * .28 * .08 + .24 * .28 * .02 + .24 * .16 * .1 + .16 * .16 * .2
    assert made.signed_volume() == pytest.approx(hull, rel=.06)                     # 面は外向き
    low, high = made.vertices.min(0), made.vertices.max(0)
    assert np.allclose(high - low, [.52, .28, 1], atol=.03) and high[0] > .24        # 左手は +X
    colors, lowest = np.array(made.extra["x_vertex_colors"]), made.vertices[:, 1].argmin()
    assert np.allclose(colors[lowest], np.array(COLORS["front"]) / 255, atol=.01)
    assert record["backend"]["result"]["voxels"] > 0 and [row["name"] for row in record["views"]] == ["front", "left", "back", "right"]


def test_views_that_disagree_are_noticed(tmp_path):
    inputs = write_views(tmp_path, person(), names=("front", "left", "back"))
    generate.save_rgba(generate.load_rgba(inputs["back"])[:, ::-1], inputs["back"])
    result, record = run(tmp_path, inputs)
    assert any("向かい合う絵" in line for line in result.unresolved) and record["opposite_views"][0]["overlap"] < .85


def test_a_generator_with_other_axes_and_a_mirrored_answer(tmp_path):
    """答えの座標が Y 上の生成器は axes で直す。左右の裏返った答えは、輪郭の照合に出る。"""
    mesh = person()
    script = tmp_path / "fake.py"
    script.write_text("import json, sys\nfrom pathlib import Path\nout, d, sign = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), float(sys.argv[4])\n"
                      "lines = [f'v {sign * x} {z} {-y}' for x, y, z in d['v']] + ['f ' + ' '.join(str(i + 1) for i in f) for f in d['f']]\n"
                      "(out / 'a.obj').write_text('\\n'.join(lines) + '\\n')\n", encoding="utf-8")
    (tmp_path / "shape.json").write_text(json.dumps({"v": mesh.vertices.tolist(), "f": mesh.faces}), encoding="utf-8")
    inputs = write_views(tmp_path, mesh)

    def answer(sign):
        return run(tmp_path, inputs, config={
            "tool": "fake", "version": "1", "kind": "multi_view", "outputs": {"obj": "a.obj"}, "axes": {"up": "+Y", "forward": "+Z"},
            "argv": [sys.executable, str(script), "{views}", "{out_dir}", str(tmp_path / "shape.json"), str(sign)]})
    assert min(row["overlap"] for row in answer(1)[1]["silhouettes"]) > .96
    assert any("裏返すと合う" in line for line in answer(-1)[0].unresolved)


def test_bad_views_stop(tmp_path):
    assert view_angles(["front", "three_quarter"], {"three_quarter": -45}) == {"front": 0.0, "three_quarter": 315.0}
    for names, given, message in ((["front"], None, "2 枚以上"), (["left", "back"], None, "正面"), (["front", "up"], None, "azimuths"),
                                  (["front", "b"], {"b": 360}, "同じ向き"), (["front", "left"], {"x": 1}, "azimuths")):
        with pytest.raises(ToolError, match=message):
            view_angles(names, given)
    with pytest.raises(ToolError, match="透明な背景"):
        multiview.prepare({"front": np.full((50, 50, 4), 255, np.uint8)})
    with pytest.raises(ToolError, match="multi_view"):
        run(tmp_path, write_views(tmp_path, person(), names=("front", "left")), config=generate.standin_config())


@pytest.fixture
def neural(monkeypatch):
    """偽の torch と hy3dgen。渡された引数を残す。"""
    seen = {}

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **options):
            seen["load"] = (path, options)
            return cls()

        def __call__(self, **options):
            seen["call"] = options
            return [types.SimpleNamespace(vertices=seen.get("vertices", [[0, 0, 0], [1, 0, 0], [0, 1, 0]]), faces=[[0, 1, 2]])]
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(manual_seed=lambda seed: ("seed", seed), __version__="fake"))
    monkeypatch.setitem(sys.modules, "hy3dgen", types.ModuleType("hy3dgen"))
    monkeypatch.setitem(sys.modules, "hy3dgen.shapegen", types.SimpleNamespace(Hunyuan3DDiTFlowMatchingPipeline=Pipeline))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    return seen


def test_the_neural_adapter_checks_before_loading(tmp_path, neural, capsys):
    backend = load("hunyuan3d_mv_initial_model")
    weights = tmp_path / "weights" / "hunyuan3d-dit-v2-mv"
    weights.mkdir(parents=True)
    (weights / "model.fp16.safetensors").write_bytes(b"synthetic weights")
    true = backend.digest(weights / "model.fp16.safetensors")
    paths = write_views(tmp_path, person(), names=("front", "left", "back"))
    manifest = tmp_path / "views.json"

    def call(*extra, rows=None, sha=true):
        rows = rows or [{"name": name, "azimuth": multiview.AZIMUTHS[name], "path": str(path)} for name, path in paths.items()]
        manifest.write_text(json.dumps({"side": 300, "foreground_height": 200, "views": rows}), encoding="utf-8")
        return backend.main([str(manifest), str(tmp_path / "out"), "--weights", str(tmp_path / "weights"), "--weights-sha256", sha, "--seed", "7", *extra])
    assert call() == 2 and "license-accepted" in capsys.readouterr().err
    assert call("--license-accepted", sha="0" * 64) == 2 and "sha256" in capsys.readouterr().err
    assert call("--license-accepted", rows=[{"name": "front", "azimuth": 0, "path": "a"}, {"name": "q", "azimuth": 45, "path": "b"}]) == 2
    assert not neural and not (tmp_path / "out").exists()
    assert call("--license-accepted") == 0
    assert set(neural["call"]["image"]) == {"front", "left", "back"} and neural["call"]["generator"] == ("seed", 7)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    result = json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    assert result["weights_sha256"] == true and len(Mesh.load(tmp_path / "out" / "initial_model.obj").faces) == 1
    neural["vertices"] = [[float("nan"), 0, 0], [1, 0, 0], [0, 1, 0]]
    assert call("--license-accepted") == 3


def test_the_schema_accepts_an_example():
    config = {"tool": "x", "version": "1", "kind": "multi_view", "argv": ["/bin/x", "{views}", "{out_dir}"], "outputs": {"obj": "a.obj"}}
    validator("generate.initial_model_views").validate({"backend": config, "azimuths": {"three_quarter": 45}, "min_overlap": .9, "resolution": 96})
