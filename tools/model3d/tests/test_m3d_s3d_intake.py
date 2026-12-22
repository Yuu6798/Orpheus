"""Colab の SAM 3D Body の、手前の動画の検査（motion.preflight_s3d）と受け取りの検査（motion.check_s3d）。素材は合成。"""
import ast
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import s3d_intake as s3d
from model3d.io import ToolError, read_json, sha256
from model3d.ops import get
from model3d.sam3d_colab import notebook


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        return found or pytest.skip("ffmpeg がない")


def stage(frames=40, size=(192, 144), people=1, edge=False, switch=None, pan=0):
    """無地の背景で、箱の人が横へ動くコマ (N, H, W, 3)。"""
    w, h = size
    out = np.full((frames, h, w, 3), (90, 160, 90), np.uint8)
    for i, image in enumerate(out):
        if pan:
            image[:] = 90 + (np.arange(w)[None, :, None] + pan * i) % 100
        if switch is not None and i >= switch:
            image[:] = (30, 30, 120)
        x = 0 if edge else 50 + i // 2
        image[40:120, x:x + 24] = (220, 60, 60)
        if people == 2:
            image[40:120, 130:150] = (60, 60, 220)
    return out


def write(path, frames, fps=24, extra=()):
    h, w = frames.shape[1:3]
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *extra, "-c:v", "libx264",
                    "-crf", "8", "-pix_fmt", "yuv420p", str(path)], input=frames.tobytes(), check=True)
    return path


def call(operation, tmp_path, inputs, parameters=None, outputs=("report", "sheet")):
    class Context:
        tools, step_dir, recipe_dir = {"ffmpeg": ffmpeg()}, tmp_path, tmp_path
    names = {"report": tmp_path / "report.json", "sheet": tmp_path / "sheet.png"}
    return get(operation).function(inputs, parameters or {}, {name: names[name] for name in outputs}, Context())


def keypoints(frames=40, fps=24.0, focal=300.0, size=(192, 144)):
    """画面の中で横へ動く合成の点。2D は 3D の投影そのもの。"""
    rng = np.random.default_rng(3)
    body = rng.uniform(-.2, .2, (70, 3))
    for k, (left, right) in enumerate(s3d.PAIRS):
        body[left], body[right] = (.15 + .02 * k, .12 * k - .3, 0), (-.15 - .02 * k, .12 * k - .3, 0)
    points = np.repeat(body[None], frames, 0)
    shift = np.stack([np.linspace(-.1, .1, frames), np.zeros(frames), np.full(frames, 3.0)], 1)
    camera = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    seen = (points + shift[:, None]) @ camera.T
    flat = seen[..., :2] / seen[..., 2:]
    return {"pred_keypoints_3d": points.astype(np.float32), "pred_cam_t": shift.astype(np.float32), "pred_keypoints_2d": flat.astype(np.float32),
            "bbox": np.concatenate([flat.min(1) - 2, flat.max(1) + 2], 1).astype(np.float32), "used_full_image_box": np.zeros(frames, bool), "valid": np.ones(frames, bool),
            "fps": np.float64(fps), "frame_index": np.arange(frames), "t": np.arange(frames) / fps, "cam_int_fixed": camera.astype(np.float32),
            "focal_length": np.full(frames, focal)}


def test_the_box_is_the_notebooks_box():
    cv2 = pytest.importorskip("cv2")
    code = next("".join(cell["source"]) for cell in notebook()["cells"] if "def person_box" in "".join(cell["source"]))
    function = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "person_box")
    sandbox = {"np": np, "cv2": cv2, "box_mode": "plain_background"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "colab_person_box", "exec"), sandbox)
    rng = np.random.default_rng(5)
    found = 0
    for _ in range(60):
        image = np.full((70, 90, 3), 100, np.uint8)
        for _ in range(rng.integers(0, 4)):
            y, x, h, w = rng.integers(0, 60), rng.integers(0, 80), rng.integers(1, 30), rng.integers(1, 30)
            image[y:y + h, x:x + w] = rng.integers(0, 255, 3)
        image = np.where(rng.random((70, 90, 1)) < .02, 250, image).astype(np.uint8)
        box, full = sandbox["person_box"](image)
        mine, _ = s3d.foreground_box(image)
        assert full == (mine is None)
        if mine is not None:
            np.testing.assert_allclose(mine, box, atol=1e-4)
            found += 1
    assert 20 < found < 60


def test_a_plain_clip_passes_and_each_fault_is_named(tmp_path):
    result = call("motion.preflight_s3d", tmp_path, {"video": write(tmp_path / "ok.mp4", stage())})
    report = read_json(tmp_path / "report.json")
    assert not result.unresolved and not result.review and report["frames"] == 40 and report["fps"] == pytest.approx(24, abs=.01) and report["constant"]
    assert (tmp_path / "sheet.png").is_file() and report["sampled"][0]["box"][0] == pytest.approx(48, abs=2)
    faults = {"2 つに分かれる": stage(people=2), "画面の端": stage(edge=True), "切り替わり": stage(switch=20), "ふちの明るさ": stage(pan=5)}
    for k, (word, frames) in enumerate(faults.items()):
        found = call("motion.preflight_s3d", tmp_path, {"video": write(tmp_path / f"{k}.mp4", frames)}).unresolved
        assert any(word in line for line in found), (word, found)
    empty = np.full((10, 144, 192, 3), 90, np.uint8)
    assert any("枠を取れない" in line for line in call("motion.preflight_s3d", tmp_path, {"video": write(tmp_path / "e.mp4", empty)}).unresolved)
    assert not call("motion.preflight_s3d", tmp_path, {"video": tmp_path / "e.mp4"}, {"box_mode": "full_image"}).unresolved


def test_a_clip_with_a_rotation_mark_gets_its_box_in_the_shown_shape(tmp_path):
    plain, turned = write(tmp_path / "plain.mp4", stage(size=(192, 144))), tmp_path / "turned.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(turned)], check=True)
    result = call("motion.preflight_s3d", tmp_path, {"video": turned})
    report = read_json(tmp_path / "report.json")
    x0, y0, x1, y1 = report["sampled"][0]["box"]
    assert not result.unresolved and report["size"] == [144, 192]
    assert (x1 - x0, y1 - y0) == (pytest.approx(80 * 1.16, abs=4), pytest.approx(24 * 1.12, abs=4))        # 縦 80・横 24 の人が横になる


def test_the_report_says_how_many_frames_had_their_box_checked(tmp_path):
    frames = stage()
    frames[1:3, 40:120, 0:24] = (220, 60, 60)                          # 調べる 12 コマに入らない 2 コマだけ、端に触れる
    call("motion.preflight_s3d", tmp_path, {"video": write(tmp_path / "v.mp4", frames)})
    assert read_json(tmp_path / "report.json")["box_frames"] == {"checked": 12, "total": 40}
    found = call("motion.preflight_s3d", tmp_path, {"video": write(tmp_path / "e.mp4", stage(edge=True))}).unresolved
    assert any("等間隔の 12 コマだけ。全 40 コマ" in line for line in found)
    result = call("motion.preflight_s3d", tmp_path, {"video": tmp_path / "v.mp4"}, {"count": 40})
    assert any("画面の端" in line and "だけ" not in line for line in result.unresolved)


def test_a_variable_frame_rate_is_noticed(tmp_path):
    video = write(tmp_path / "vfr.mkv", stage(), extra=("-vf", "setpts='if(lt(N,20),N,20+(N-20)*2)/24/TB'", "-fps_mode", "vfr"))
    result = call("motion.preflight_s3d", tmp_path, {"video": video})
    assert any("固定ではありません" in line for line in result.unresolved) and not read_json(tmp_path / "report.json")["constant"]


def test_good_points_are_received_with_their_origin(tmp_path):
    video = write(tmp_path / "clip.mp4", stage())
    arrays = keypoints()
    source = {"template": 1, "video": sha256(video), "frames": 40, "fps": 24.0, "matrix": arrays["cam_int_fixed"].tolist()}
    folder = tmp_path / hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    folder.mkdir()
    np.savez(folder / "keypoints.npz", **arrays)
    (folder / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    inputs = {"keypoints": folder / "keypoints.npz", "source": folder / "source.json", "video": video}
    result = call("motion.check_s3d", tmp_path, inputs, {"max_reprojection_px": 1})
    assert result.review and not result.unresolved and (tmp_path / "sheet.png").stat().st_size > 1000
    assert read_json(tmp_path / "report.json")["measured"]["reprojection_px"]["p95"] < .01
    other = write(tmp_path / "other.mp4", stage(people=2))
    with pytest.raises(ToolError, match="作ったものではありません"):
        call("motion.check_s3d", tmp_path, {**inputs, "video": other})
    short = write(tmp_path / "short.mp4", stage(frames=30))
    with pytest.raises(ToolError, match="30 コマ"):
        call("motion.check_s3d", tmp_path, {"keypoints": inputs["keypoints"], "video": short})
    (folder / "source.json").write_text(json.dumps({**source, "frames": 41}), encoding="utf-8")
    with pytest.raises(ToolError, match="別の実行.*コマ数 41"):
        call("motion.check_s3d", tmp_path, inputs)


@pytest.mark.parametrize("change,message", [
    (lambda a: a.pop("pred_cam_t"), "pred_cam_t がありません"),
    (lambda a: a.update(pred_keypoints_3d=a["pred_keypoints_3d"][:, :60]), "形が"),
    (lambda a: a["pred_keypoints_3d"].__setitem__((4, 2), np.nan), r"非有限.*\[4\]"),
    (lambda a: a.update(frame_index=np.r_[0, 0:39]), "連番"),
    (lambda a: a.update(t=np.arange(40) / 30), "1/fps"),
    (lambda a: a.pop("fps"), "fps がない"),
    (lambda a: a["pred_keypoints_3d"].fill(0), "同じ位置のコマが 40 / 40"),
])
def test_broken_archives_are_refused(tmp_path, change, message):
    arrays = keypoints()
    change(arrays)
    np.savez(tmp_path / "k.npz", **arrays)
    with pytest.raises(ToolError, match=message):
        call("motion.check_s3d", tmp_path, {"keypoints": tmp_path / "k.npz"}, outputs=("report",))
    assert read_json(tmp_path / "report.json")["pass"] is False


def test_suspicious_motion_is_listed(tmp_path):
    arrays = keypoints()
    for name in ("pred_keypoints_3d", "pred_keypoints_2d"):
        for left, right in s3d.PAIRS:
            arrays[name][20:, [left, right]] = arrays[name][20:, [right, left]]
    arrays["pred_cam_t"][30:] += [0, 0, 1]
    arrays["used_full_image_box"][:3] = True
    arrays["pred_keypoints_2d"][10] += 60
    np.savez(tmp_path / "k.npz", **arrays)
    found = call("motion.check_s3d", tmp_path, {"keypoints": tmp_path / "k.npz"}, {"max_reprojection_px": .5}, outputs=("report",)).unresolved
    measured = read_json(tmp_path / "report.json")["measured"]
    assert measured["left_right_swaps"] == [20] and measured["root_jumps"] == [30] and measured["outside_box_frames"] == [10]
    assert measured["full_image_box_frames"] == 3 and len(found) == 4
    with pytest.raises(ToolError, match="video"):
        call("motion.check_s3d", tmp_path, {"keypoints": tmp_path / "k.npz"})


def test_the_schemas_accept_examples():
    validator("motion.preflight_s3d").validate({"box_mode": "full_image", "count": 6})
    validator("motion.check_s3d").validate({"max_step": .3, "max_reprojection_px": 5})
