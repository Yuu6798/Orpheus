"""任意の検査（二重写し・部位の拡大・設定画との頭身）と、設定画の切り抜きの直し（flood・mask・split）。合成素材だけの確認。"""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")

import cv2
from inspect_scene import scene
from PIL import Image

from mv_pipeline import encode
from mv_pipeline.inspection import config, demo, features, reference, reference_shape, run, video
from mv_pipeline.io import PipelineError


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _video(path, images, crf=12):
    encode.write_video(path, iter(images), (images[0].shape[1], images[0].shape[0]), 24, crf, len(images))
    return path


def _run(folder, name, clip, **settings):
    raw = {"schema_version": "inspect/0.1", "clips": [{"id": name, **clip}], **settings}
    return run.run(_write(folder / f"{name}.json", raw), folder / f"out_{name}")


def _of(result, check):
    return [s for e in result["events"] for s in e["signals"] if s["check"] == check]


def _none(result, *checks):
    """checks の信号が無いことを確かめる。あれば、測った値・しきい値・コマを 1 行ずつ出す（CI の表示だけで原因を追えるように）。"""
    lines = [f"{s['check']} {s.get('part', '')} コマ {s['frames']} 値 {s['value']:.4f} しきい値 {s['threshold']} 周り {s['baseline']}"
             for check in checks for s in _of(result, check)]
    assert not lines, "出ないはずの信号:\n" + "\n".join(lines)


SHAKES = ("noise", "mask", "edge", "shift", "soft")


def _shake(monkeypatch, kind):
    """CPU の命令や ffmpeg・OpenCV の版の違いで起きる程度の、読んだ絵と切り抜きのごく小さい揺れを足す。"""
    rng, frames, mask_of, kernel = np.random.default_rng(0), video.frames, features.mask_of, np.ones((3, 3), np.uint8)

    def shaken(path, size, info, *args, **kwargs):
        for index, image in frames(path, size, info, *args, **kwargs):
            height, width = image.shape[:2]
            if kind == "noise":                                                # 1/255 の雑音
                image = np.clip(image.astype(np.int16) + rng.integers(-1, 2, image.shape), 0, 255).astype(np.uint8)
            elif kind == "shift":                                              # 縮小の位置の 1/8 画素の違い
                image = cv2.warpAffine(image, np.array([[1, 0, 0.125], [0, 1, 0.125]], np.float32), (width, height), borderMode=cv2.BORDER_REPLICATE)
            elif kind == "soft":                                               # 縮小の補間の違い
                large = cv2.resize(image, (width * 3 // 2, height * 3 // 2), interpolation=cv2.INTER_CUBIC)
                image = cv2.resize(large, (width, height), interpolation=cv2.INTER_AREA)
            yield index, image

    def cut(rgb, foreground):
        found = mask_of(rgb, foreground)
        if found is None or kind not in ("mask", "edge"):
            return found
        mask = found.astype(np.uint8)
        if kind == "mask":                                                     # 切り抜き全体が 1 画素太る・細る
            return (mask, cv2.dilate(mask, kernel), cv2.erode(mask, kernel))[int(rng.integers(3))] > 0
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel) > 0          # 縁の画素が半分の割合で入れ替わる
        return np.where(edge & (rng.random(mask.shape) < 0.5), 1 - mask, mask) > 0

    monkeypatch.setattr(video, "frames", shaken)
    monkeypatch.setattr(features, "mask_of", cut)


def _mix(a, b, share):
    return (a.astype(float) * share + b * (1 - share)).astype(np.uint8)


def test_blended_frames_are_found_and_plain_motion_is_not(tmp_path):
    images, _ = scene(1)
    _video(tmp_path / "clean.mp4", images)
    mixed = list(images)
    mixed[15] = _mix(images[14], images[16], 0.5)
    mixed[30], mixed[31] = _mix(images[29], images[32], 0.66), _mix(images[29], images[32], 0.34)
    _video(tmp_path / "mixed.mp4", mixed)
    clean, _ = _run(tmp_path, "clean", {"path": "clean.mp4"}, checks=["continuity"], extras=["ghost"])
    assert _of(clean, "ghost") == [] and clean["extras"] == {"run": ["ghost"], "not_run": ["parts", "reference_shape"]}
    found, out = _run(tmp_path, "mixed", {"path": "mixed.mp4"}, checks=["continuity"], extras=["ghost"])
    assert [s["frames"] for s in _of(found, "ghost")] == [[15, 16], [30, 32]]
    assert all(s["value"] < 0.1 < 0.3 < s["baseline"] for s in _of(found, "ghost"))
    still = [images[0]] * 24
    _video(tmp_path / "still.mp4", still)
    quiet, _ = _run(tmp_path, "still", {"path": "still.mp4"}, checks=["continuity"], extras=["ghost"])
    assert quiet["clips"][0]["extras"]["ghost"]["measured_frames"] == 0 and any(s["check"] == "ghost" for s in quiet["skipped"])   # 測れないことを「無い」にしない
    plain, out = _run(tmp_path, "off", {"path": "mixed.mp4"}, checks=["continuity"])        # 既定では動かさず、動かしていないことを書く
    assert _of(plain, "ghost") == [] and "二重写し" in (out / "inspect_report.md").read_text(encoding="utf-8")


def test_a_rate_conversion_blend_is_one_event_with_its_period(tmp_path):
    images, _ = scene(2, frames=48)
    mixed = [_mix(images[i - 1], images[i + 1], 0.5) if i % 5 == 3 and i < 47 else image for i, image in enumerate(images)]
    _video(tmp_path / "v.mp4", mixed)
    found, _ = _run(tmp_path, "v", {"path": "v.mp4"}, checks=["continuity"], extras=["ghost"])
    signals = _of(found, "ghost")
    assert len(signals) == 1 and signals[0]["period"] == 5 and len(signals[0]["blended"]) >= 7


def _hand(width, height, i, fingers=4, blur=False):
    """大きな画面の小さな手（指の棒）。ゆっくり左右へ動く。"""
    image = np.full((height, width, 3), (90, 110, 130), np.uint8)
    x, y = int(width * (0.4 + 0.1 * np.sin(i / 10))), int(height * 0.5)
    patch = np.full((120, 120, 3), (90, 110, 130), np.uint8)
    cv2.circle(patch, (60, 80), 26, (225, 190, 170), -1, cv2.LINE_AA)
    for k in range(fingers):
        cv2.line(patch, (42 + 12 * k, 66), (38 + 14 * k, 22), (225, 190, 170), 8, cv2.LINE_AA)
        cv2.line(patch, (37 + 12 * k, 66), (33 + 14 * k, 24), (120, 80, 70), 1, cv2.LINE_AA)
    image[y - 60:y + 60, x - 60:x + 60] = cv2.GaussianBlur(patch, (0, 0), 5) if blur else patch
    return image


def test_a_small_hand_changes_only_in_the_enlarged_part(tmp_path):
    size = (1280, 720)
    images = [_hand(*size, i, fingers=5 if 20 <= i < 22 else 4, blur=32 <= i < 34) for i in range(44)]
    _video(tmp_path / "hand.mp4", images)
    track = {str(i): [0.4 + 0.1 * np.sin(i / 10) - 0.06, 0.4, 0.4 + 0.1 * np.sin(i / 10) + 0.06, 0.6] for i in range(44)}
    _write(tmp_path / "hand_track.json", {"schema_version": "inspect-part-track/0.1", "frames": track})
    plain, _ = _run(tmp_path, "plain", {"path": "hand.mp4"})
    assert not [e for e in plain["events"] if e["frames"][0] <= 21 and e["frames"][1] >= 21]
    found, out = _run(tmp_path, "parts", {"path": "hand.mp4"}, extras=["parts"], parts=[{"name": "hand", "track": "hand_track.json"}])
    pops, blurs = _of(found, "part_pop"), _of(found, "part_blur")
    assert [s["frames"] for s in pops if s["kind"] == "pair" and s["frames"][0] == 20] == [[20, 22]] and all(s["part"] == "hand" for s in pops)
    assert [s["frames"] for s in blurs] == [[32, 34]]
    assert not [s for s in pops if s["frames"][1] <= 19 or 23 <= s["frames"][0] <= 31 or s["frames"][0] >= 36]
    record = found["clips"][0]["extras"]["parts"]["hand"]
    assert record["frames"] == 44 and record["source_height_px"] == 144 and (out / record["sheet"]).is_file()
    assert any(i["role"] == "part_track" for i in found["run"]["inputs"])
    _video(tmp_path / "other.mp4", images[:12])
    two = {"clips": [{"id": "hand", "path": "hand.mp4", "frames": [0, 12]}, {"id": "other", "path": "other.mp4"}], "extras": ["parts"]}
    with pytest.raises(PipelineError, match="どの動画のものか"):                 # 1 本の箱を、別の動画に当てない
        _run(tmp_path, "two", {}, **two, parts=[{"name": "hand", "track": "hand_track.json"}])
    with pytest.raises(PipelineError, match="見る動画にありません"):
        _run(tmp_path, "two", {}, **two, parts=[{"name": "hand", "track": "hand_track.json", "clip": "x"}])
    named, _ = _run(tmp_path, "two", {}, **two, parts=[{"name": "hand", "track": "hand_track.json", "clip": "hand"}])
    assert "parts" in named["clips"][0]["extras"] and "parts" not in named["clips"][1].get("extras", {})
    assert [s["clip"] for s in named["skipped"] if s["check"] == "parts"] == ["other"]


@pytest.mark.parametrize("kind", SHAKES)
def test_small_differences_between_machines_do_not_make_signals(tmp_path, monkeypatch, kind):
    demo.create(tmp_path, anomalies=[], duration=2.5)
    raw = json.loads((tmp_path / "inspect.json").read_text(encoding="utf-8"))
    _shake(monkeypatch, kind)
    strict = {"part_min": 0.01, "part_blur_ratio": 0.75, "ghost_ratio": 0.6}   # 既定（0.02・0.6・0.45）より出やすくしても出ない = 余裕がある
    result, _ = run.run(_write(tmp_path / "a.json", {**raw, "extras": ["parts", "ghost", "reference_shape"], "thresholds": strict}), tmp_path / "a")
    _none(result, "part_pop", "part_blur", "ghost")
    shape = result["clips"][0]["extras"]["reference_shape"]
    assert shape["head_share"]["median"] == pytest.approx(0.176, abs=0.01), shape


def test_a_flat_coloured_part_is_not_called_blurred(tmp_path):
    images = [_hand(1280, 720, i) for i in range(24)]
    _video(tmp_path / "flat.mp4", images)
    flat = [{"name": "wall", "box": [0.02, 0.05, 0.2, 0.3], "space": "frame"}]
    found, _ = _run(tmp_path, "flat", {"path": "flat.mp4"}, extras=["parts"], parts=flat)
    assert _of(found, "part_blur") == [] and found["clips"][0]["extras"]["parts"]["wall"]["blur_unmeasured_frames"] == 24


@pytest.mark.parametrize("kind", ("noise", "soft"))
def test_the_anomalies_are_still_found_under_the_same_differences(tmp_path, monkeypatch, kind):
    size = (1920, 1080)                                                        # 手は画面の高さの 1/9。指 1 本の増減が、部位の差では小さい
    _video(tmp_path / "hand.mp4", [_hand(*size, i, fingers={10: 5, 11: 5, 20: 3, 21: 3}.get(i, 4), blur=30 <= i < 32) for i in range(40)])
    _write(tmp_path / "hand_track.json", {"schema_version": "inspect-part-track/0.1", "frames": {
        str(i): [int(1920 * (0.4 + 0.1 * np.sin(i / 10))) / 1920 - 0.06, 0.4, int(1920 * (0.4 + 0.1 * np.sin(i / 10))) / 1920 + 0.06, 0.6] for i in range(40)}})
    images, _ = scene(1)
    images[15] = _mix(images[14], images[16], 0.5)
    _video(tmp_path / "mixed.mp4", images)
    _shake(monkeypatch, kind)
    found, _ = _run(tmp_path, "parts", {"path": "hand.mp4"}, extras=["parts"], parts=[{"name": "hand", "track": "hand_track.json"}])
    pops, blurs = _of(found, "part_pop"), _of(found, "part_blur")
    assert [s["frames"] for s in pops if s["frames"][0] < 28] == [[10, 12], [20, 22]], [(s["frames"], s["value"]) for s in pops]
    assert [s["frames"] for s in blurs] == [[30, 32]], [(s["frames"], s["value"]) for s in blurs]
    mixed, _ = _run(tmp_path, "mixed", {"path": "mixed.mp4"}, checks=["continuity"], extras=["ghost"])
    assert [s["frames"] for s in _of(mixed, "ghost")] == [[15, 16]]


def test_default_parts_need_a_cutout_and_bad_settings_are_refused(tmp_path):
    demo.create(tmp_path, anomalies=[])
    raw = json.loads((tmp_path / "inspect.json").read_text(encoding="utf-8"))
    result, _ = run.run(_write(tmp_path / "a.json", {**raw, "extras": ["parts", "ghost", "reference_shape"]}), tmp_path / "a")
    assert set(result["clips"][0]["extras"]["parts"]) == {"head", "upper", "lower"}
    _none(result, "part_pop", "part_blur", "ghost")                                                       # 異常の無い素材では出さない
    result, _ = run.run(_write(tmp_path / "b.json", {**raw, "foreground": "none", "extras": ["parts", "reference_shape"]}), tmp_path / "b")
    assert {"parts", "reference_shape"} <= {s["check"] for s in result["skipped"]}
    for change, message in (({"parts": [{"name": "x", "box": [0, 0, 1, 1]}]}, "extras"), ({"thresholds": {"ghost_max": 0.2}}, "知らないしきい値"),
                            ({"extras": ["parts"], "parts": [{"name": "x", "track": "none.json"}]}, "track が見つかりません"),
                            ({"extras": ["parts"], "parts": [{"name": "x", "box": [0.5, 0, 0.5, 1]}]}, "x0 < x1")):
        with pytest.raises(PipelineError, match=message):
            config.load(_write(tmp_path / "c.json", {**raw, **change}))


def _figure(background, hair, cx=0.5, width=300, height=400):
    """縁取りのある人物。hair を背景と同じ色にすると、縁の色だけの切り抜きでは髪が落ちる。"""
    image = np.full((height, width, 3), background, np.uint8)
    x = int(cx * width)
    outline = (150, 120, 160)
    cv2.ellipse(image, (x, 95), (62, 72), 0, 0, 360, outline, -1)
    cv2.ellipse(image, (x, 95), (57, 67), 0, 0, 360, hair, -1)
    cv2.circle(image, (x, 110), 26, (236, 205, 186), -1)
    cv2.rectangle(image, (x - 45, 165), (x + 45, 380), (165, 18, 40), -1)
    return image


def _entry(path, **extra):
    return {"path": path, "rel": path.name, "view": None, "box": None, "background": "auto", "key": None, "split": None, "mask": None, **extra}


def test_black_hair_on_a_black_sheet_is_kept_by_flood_or_a_mask_and_warned_about_by_default(tmp_path):
    path = tmp_path / "sheet.png"
    Image.fromarray(_figure((6, 6, 8), (10, 8, 14))).save(path)
    lost, kept = reference.prepare(_entry(path)), reference.prepare(_entry(path, background="flood"))

    def dark(palette):
        return sum(float(w) for c, w in zip(palette["colors"], palette["weights"]) if c[0] < 12)
    assert dark(lost) == 0 and "flood" in lost["warning"]
    assert dark(kept) > 0.15 and kept["warning"] is None and reference.describe(kept)["estimated"]
    mask = np.zeros((400, 300), np.uint8)
    mask[28:381, 88:212] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    given = reference.prepare(_entry(path, mask=tmp_path / "mask.png"))
    assert given["method"] == "mask" and dark(given) > 0.15 and not reference.describe(given)["estimated"]
    white = tmp_path / "white.png"                                         # 落ちる所の無い設定画では注意を出さない
    Image.fromarray(_figure((250, 250, 250), (60, 30, 90))).save(white)
    assert reference.prepare(_entry(white))["warning"] is None
    same = [reference.prepare(_entry(white, background=b)) for b in ("auto", "border")]
    assert np.array_equal(same[0]["mask"], same[1]["mask"])                # 既定は従来どおり縁の色


def test_a_sheet_with_several_views_is_split_so_each_is_its_own_reference(tmp_path):
    front, back = _figure((250, 250, 250), (60, 30, 90)), _figure((250, 250, 250), (60, 30, 90))
    back[165:381, 105:196] = (30, 60, 170)                                 # 背中は別の色
    swatch = np.full((400, 80, 3), 250, np.uint8)
    swatch[180:220, 20:60] = (0, 160, 60)                                  # 色見本（人物ではない）
    path = tmp_path / "turnaround.png"
    Image.fromarray(np.concatenate([front, back, swatch], axis=1)).save(path)
    whole = reference.prepare_all([_entry(path)])
    views = reference.prepare_all([_entry(path, split=["front", "back"])])
    assert len(whole) == 1 and [p["view"] for p in views] == ["front", "back"]

    def share(palette, color):
        near = reference.distance(palette["colors"], reference.to_lab(np.array([[color]], np.uint8))[0])[:, 0] < 15
        return float(palette["weights"][near].sum())
    assert share(whole[0], (165, 18, 40)) > 0.1 and share(whole[0], (30, 60, 170)) > 0.1        # 分けないと混ざる
    assert share(views[0], (165, 18, 40)) > 0.3 and share(views[0], (30, 60, 170)) == 0 and share(views[1], (30, 60, 170)) > 0.3
    assert share(views[1], (0, 160, 60)) == 0
    assert [p["view"] for p in reference.prepare_all([_entry(path, split="auto")])] == ["1体目", "2体目"]
    with pytest.raises(PipelineError, match="分けられません"):
        reference.prepare_all([_entry(path, split=["front", "side", "back"])])


def test_head_share_follows_the_body_and_is_left_out_when_no_neck_shows():
    def person(head):
        mask = np.zeros((300, 200), bool)
        yy, xx = np.mgrid[:300, :200]
        mask |= ((xx - 100) / 40) ** 2 + ((yy - 10 - head / 2) / (head / 2)) ** 2 <= 1
        mask[10 + head - 4:10 + head + 8, 92:108] = True
        mask[10 + head + 8:290, 60:140] = True
        return mask
    small, large = reference_shape.head_share(person(45)), reference_shape.head_share(person(90))
    assert small == pytest.approx(0.17, abs=0.03) and large == pytest.approx(0.33, abs=0.03)
    block = np.zeros((300, 200), bool)
    block[10:290, 60:140] = True
    assert np.isnan(reference_shape.head_share(block))


def test_the_report_compares_proportions_without_making_an_event(tmp_path):
    demo.create(tmp_path, anomalies=[])
    raw = json.loads((tmp_path / "inspect.json").read_text(encoding="utf-8"))
    result, out = run.run(_write(tmp_path / "a.json", {**raw, "extras": ["reference_shape"]}), tmp_path / "a")
    record = result["clips"][0]["extras"]["reference_shape"]
    sheet = record["references"][0]["head_share"]
    assert sheet and record["head_share"]["median"] == pytest.approx(sheet, abs=0.04) and record["outline_iou"]["best"] > 0.8
    assert result["summary"]["events"] == 0 and "違いの判定ではない" in (out / "inspect_report.md").read_text(encoding="utf-8")
