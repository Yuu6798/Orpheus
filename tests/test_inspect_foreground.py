"""緑背景でない動画の人物の切り抜き（masks・program・estimate）。素材は合成で、実写やアニメの背景での精度は保証しない。"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from fx_synth import run_cli
from inspect_scene import box_of, scene
from PIL import Image

from mv_pipeline import encode
from mv_pipeline.inspection import config, masks, run, segment
from mv_pipeline.io import PipelineError, read_json

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _config(folder, foreground, name="inspect.json", **extra):
    return _write(folder / name, {"schema_version": "inspect/0.1", "clips": [{"id": "walk", "path": "walk.mp4", "foreground": foreground}], **extra})


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    """模様の背景の前を歩き、コマ 20〜22 だけ腕の先に離れた塊が出る。正解のマスク列つき。"""
    folder = tmp_path_factory.mktemp("walk")
    images, truth = scene(1, blob=(20, 23))
    encode.write_video(folder / "walk.mp4", iter(images), (320, 180), 24, 10, len(images))
    (folder / "truth").mkdir()
    for i, mask in enumerate(truth):
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "truth" / f"{i:04d}.png")
    encode.write_video(folder / "truth.mp4", (np.repeat(m[..., None].astype(np.uint8) * 255, 3, 2) for m in truth), (320, 180), 24, 6, len(truth))
    return folder


def _adapter(path, *extra, sends=False):
    return _write(path, {"tool": "segment-standin", "version": "0.1", "sends_data": sends,
                         "argv": [sys.executable, str(SCRIPTS / "segment_standin.py"), "--request", "{request}", "--output", "{output}", *extra]})


def test_given_masks_find_a_loose_part_that_is_not_checked_without_a_cutout(walk, tmp_path):
    bare, _ = run.run(_config(walk, "none", "none.json"), tmp_path / "none")
    assert any(s["check"] == "shape" for s in bare["skipped"]) and not any(e["category"] == "shape" for e in bare["events"])
    for name, value in (("folder", "truth"), ("movie", {"path": "truth.mp4"})):
        result, out = run.run(_config(walk, {"masks": value}, f"{name}.json"), tmp_path / name)
        clip = result["clips"][0]
        assert clip["foreground"] == "masks" and clip["mask"]["used"] and clip["mask"]["basis"] == "given" and clip["present_frames"] == 48
        found = next(e for e in result["events"] if any(s["check"] == "fragment" for s in e["signals"]))
        assert found["frames"][0] <= 20 < 23 <= found["frames"][1]
        assert (out / "masks" / "walk.jpg").is_file() and not any(s["check"] == "shape" for s in result["skipped"])
        assert any(i["role"] == "masks" and len(i["sha256"]) == 64 for i in result["run"]["inputs"])


def _numbered(folder, names, truth):
    folder.mkdir()
    for name, mask in zip(names, truth, strict=False):
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / name)
    return folder


def test_mask_numbers_are_read_as_numbers_and_unclear_ones_are_refused(walk, tmp_path):
    truth = [np.asarray(Image.open(p)) > 127 for p in sorted((walk / "truth").iterdir())]
    count = len(truth)

    def check(name, names, **spec):
        folder = _numbered(tmp_path / name, names, truth)
        return run.run(_config(walk, {"masks": {"path": str(folder), **spec}}, f"{name}.json"), tmp_path / f"out_{name}")
    padded, plain = run.run(_config(walk, {"masks": "truth"}, "padded.json"), tmp_path / "out_padded"), check("plain", [f"{i}.png" for i in range(count)])
    metrics = [(out / "metrics" / "walk.csv").read_bytes() for _, out in (padded, plain)]
    assert metrics[0] == metrics[1]                                                    # 2.png の次は 10.png ではなく 3.png
    assert check("one", [f"m_{i + 1}.png" for i in range(count)])[0]["clips"][0]["mask"]["used"]
    for name, names, message in (("gap", [f"{i + (i > 5)}.png" for i in range(count)], "6 番"), ("words", [f"m{chr(97 + i // 26)}{chr(97 + i % 26)}.png" for i in range(count)], "番号"),
                                 ("twice", ["1.png", "01.png", *(f"{i}.png" for i in range(2, count))], "2 枚"),
                                 ("shots", [f"s{1 + i // 24}_{i % 24}.png" for i in range(count)], "番号"), ("late", [f"{i + 20}.png" for i in range(count)], "first")):
        with pytest.raises(PipelineError, match=message):
            check(name, names)
    assert check("named", [f"{i + 20}.png" for i in range(count)], first=0)[0]["clips"][0]["mask"]["used"]      # 書いた first はそのまま使う


def test_masks_that_do_not_fit_the_video_are_refused(walk, tmp_path):
    short = tmp_path / "short"
    short.mkdir()
    Image.fromarray(np.zeros((180, 320), np.uint8)).save(short / "0.png")
    with pytest.raises(PipelineError, match="マスクが足りません"):
        run.run(_config(walk, {"masks": str(short)}, "short.json"), tmp_path / "a")
    square = tmp_path / "square"
    square.mkdir()
    for i in range(48):
        Image.fromarray(np.zeros((100, 100), np.uint8)).save(square / f"{i:03d}.png")
    with pytest.raises(PipelineError, match="縦横比"):
        run.run(_config(walk, {"masks": str(square)}, "square.json"), tmp_path / "b")
    path = _config(walk, "none", "global.json")
    raw = read_json(path)
    raw["foreground"] = {"masks": "truth"}
    raw["clips"].append({"id": "two", "path": "walk.mp4"})
    with pytest.raises(PipelineError, match=r"clips\[\]\.foreground"):
        config.load(_write(path, raw))


@pytest.mark.parametrize("seed", [1, 3])
def test_motion_estimate_works_when_the_person_passes_the_background(seed):
    images, truth = scene(seed)
    found, _ = masks.from_background(images)
    assert np.median([masks.iou(a, b) for a, b in zip(found, truth)]) >= 0.75
    still, truth = scene(seed, pan=0, walk=0)                                # 動かない人物は背景に入る（限界。使えないと分かる）
    found, _ = masks.from_background(still)
    checked = masks.Checked(lambda i, rgb: found[i], 0, len(still))
    for i, image in enumerate(still):
        checked(i, image)
    assert np.median([masks.iou(a, b) for a, b in zip(found, truth)]) < 0.3 and "ほとんど空" in checked.problem()


def test_grabcut_estimate_keeps_a_still_person_on_a_plain_background():
    images, truth = scene(4, frames=16, pan=0, walk=0, plain=True)
    found, notes = masks.from_box(images, box_of(truth[0]))
    assert np.median([masks.iou(a, b) for a, b in zip(found, truth)]) >= 0.8 and notes == []


def test_an_estimate_is_recorded_as_one_and_an_empty_one_is_not_measured(walk, tmp_path):
    result, _ = run.run(_config(walk, {"estimate": "motion"}, "motion.json"), tmp_path / "motion")
    clip = result["clips"][0]
    assert clip["mask"]["basis"] == "estimated" and clip["mask"]["method"] == "motion" and any("推定の切り抜き" in n for n in clip["notes"])
    images, _ = scene(2, frames=24, pan=0, walk=0)
    encode.write_video(tmp_path / "walk.mp4", iter(images), (320, 180), 24, 10, len(images))
    result, out = run.run(_config(tmp_path, {"estimate": "motion"}), tmp_path / "still")
    assert result["clips"][0]["mask"]["used"] is False
    reason = next(s["reason"] for s in result["skipped"] if s["check"] == "shape")
    assert "ほとんど空" in reason and not any(e["category"] in ("shape", "costume") for e in result["events"])
    assert (out / "masks" / "walk.jpg").is_file()


def test_an_external_program_is_called_only_when_named_and_its_masks_are_kept(walk, tmp_path):
    images, _ = scene(5, frames=24, plain=True)
    encode.write_video(tmp_path / "walk.mp4", iter(images), (320, 180), 24, 10, len(images))
    path = _config(tmp_path, "program")
    with pytest.raises(PipelineError, match="--segmenter"):
        run.run(path, tmp_path / "out")
    with pytest.raises(PipelineError, match="--allow-send"):
        run.run(path, tmp_path / "out", segmenter_config=_adapter(tmp_path / "send.json", sends=True))
    with pytest.raises(PipelineError, match='"program" と書いた'):
        run.run(_config(walk, "none", "none2.json"), tmp_path / "out", segmenter_config=_adapter(tmp_path / "seg.json"))
    with pytest.raises(PipelineError, match="1 コマ分ありません"):
        run.run(path, tmp_path / "out", segmenter_config=_adapter(tmp_path / "drop.json", "--drop", "3"))
    assert list((tmp_path / "out" / "failed").glob("*/masks_walk_adapter.log"))
    code, summary, err = run_cli("inspect", "check", path, "--out", tmp_path / "out", "--segmenter", _adapter(tmp_path / "seg.json", "--distance", "40"))
    assert code == 0, err
    result = read_json(tmp_path / "out" / "inspect_report.json")
    mask = result["clips"][0]["mask"]
    assert mask["tool"] == "segment-standin" and mask["used"] and len(list((tmp_path / "out" / mask["masks"]).glob("*.png"))) == 24
    assert any(i["role"] == "segmenter" for i in result["run"]["inputs"]) and not list((tmp_path / "out").glob("**/segment_request"))
    with pytest.raises(PipelineError, match="入れ替わります"):                      # 出力先のマスクをそのまま入力にすると、次の実行で消える
        run.run(_config(tmp_path, {"masks": f"out/{mask['masks']}"}, "again.json"), tmp_path / "out")


def test_the_rembg_example_asks_for_masks_only(tmp_path, monkeypatch):
    sys.path.insert(0, str(SCRIPTS))
    try:
        import segment_rembg
    finally:
        sys.path.remove(str(SCRIPTS))
    calls = []
    fake = types.ModuleType("rembg")
    fake.new_session = lambda name: calls.append(name) or name
    fake.remove = lambda image, session, only_mask: calls.append((session, only_mask)) or Image.new("L", image.size, 255)
    monkeypatch.setitem(sys.modules, "rembg", fake)
    (tmp_path / "frames").mkdir()
    Image.new("RGB", (32, 18)).save(tmp_path / "frames" / "000003.jpg")
    request = _write(tmp_path / "request.json", {"schema_version": segment.REQUEST_SCHEMA, "frames": [{"frame": 3, "file": "frames/000003.jpg", "mask": "000003.png"}]})
    assert segment_rembg.main(["--request", str(request), "--output", str(tmp_path / "m")]) == 0
    assert calls == ["isnet-anime", ("isnet-anime", True)] and Image.open(tmp_path / "m" / "000003.png").getextrema() == (255, 255)
    monkeypatch.setitem(sys.modules, "rembg", None)
    assert segment_rembg.main(["--request", str(request), "--output", str(tmp_path / "m")]) == 2


def test_init_writes_the_new_foregrounds(walk, tmp_path):
    def init(*options):
        code, summary, err = run_cli("inspect", "init", walk / "walk.mp4", "--out", tmp_path, "--force", *options)
        return code, read_json(tmp_path / "inspect.json")["foreground"] if code == 0 else err
    code, value = init("--masks", walk / "truth")
    assert code == 0 and value["masks"].endswith("truth")
    assert init("--estimate", "motion") == (0, {"estimate": {"method": "motion"}})
    assert init("--estimate", "grabcut", "--box", "0.1,0.1,0.5,0.9")[1]["estimate"]["box"] == [0.1, 0.1, 0.5, 0.9]
    assert init("--estimate", "grabcut")[0] != 0 and init("--estimate", "motion", "--key", "green")[0] != 0
