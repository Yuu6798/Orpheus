"""束の出力を assets.json・世界の台帳の入力・fx ショットへ登録する（送信なし）。"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import cli, handoff_job, handoff_register, handoff_unpack, handoff_video
from mv_pipeline.io import PipelineError, sha256


def _write(path: Path, value) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _packet(tmp_path, kind="generate", image=None):
    base = tmp_path / "base.png"
    Image.new("RGB", (96, 64), (90, 90, 90)).save(base)
    inputs = [] if kind == "generate" else [{"role": "base", "path": "base.png"}]
    job = _write(tmp_path / f"{kind}.json", {"schema_version": "image-job/0.1", "kind": kind, "prompt": "scene", "inputs": inputs})
    source = tmp_path / f"{kind}_made.png"
    (image or Image.new("RGB", (96, 64), (10, 120, 60))).save(source)
    _, packet = handoff_job.take_result(job, source, model="model-x")
    return packet


def _world(tmp_path):
    return _write(tmp_path / "world.json", {
        "id": "town", "title": "町", "source": "設定", "rules": [], "assets": [],
        "entities": [{"id": "lamp", "kind": "item", "name": "灯り", "status": "confirmed", "description": "灯り", "source": "設定"}]})


def test_world_entry_can_be_proposed(tmp_path, capsys):
    packet, world = _packet(tmp_path), _world(tmp_path)
    command = ["handoff", "register", str(packet), "--world", str(world), "--id", "night", "--era", "before", "--subject", "lamp"]
    assert cli.main(command) == 0
    entry = json.loads(world.read_text(encoding="utf-8"))["assets"][0]
    assert entry["kind"] == "image" and entry["verified"] is False and entry["features"] == {} and "model-x" in entry["source"]
    assert sha256(tmp_path / entry["path"]) == entry["sha256"]
    assert cli.main(["story", "propose", str(tmp_path / "ledger"), str(world), "--note", "test"]) == 0
    # 登録済みの id は、明示しないと差し替えない
    before = world.read_bytes()
    assert cli.main(command) != 0
    assert world.read_bytes() == before
    assert cli.main([*command, "--replace"]) == 0
    capsys.readouterr()


def test_replace_accepts_a_regenerated_image_without_a_new_dest(tmp_path):
    """作り直した絵は新しい名前で置き、前の絵は消さない（ほかの設定が使っていることがある）。"""
    packet, world = _packet(tmp_path), _world(tmp_path)

    def register(**more):
        return handoff_register.register_world(packet, world, asset_id="night", eras=["*"], subjects=["lamp"], **more)
    first = register()["asset"]
    Image.new("RGB", (96, 64), (9, 90, 200)).save(tmp_path / "again.png")
    handoff_job.take_result(next(tmp_path.glob("generate.json")), tmp_path / "again.png")
    before = world.read_bytes()
    with pytest.raises(PipelineError, match="--replace"):
        register()
    with pytest.raises(PipelineError, match="--dest"):                # 場所を名指したときは、別のファイルを上書きしない
        register(replace=True, dest=first["path"])
    assert world.read_bytes() == before
    done = register(replace=True)
    second = done["asset"]
    assert done["replaced"] and done["previous_file"] == first["path"] != second["path"]
    assert json.loads(world.read_text(encoding="utf-8"))["assets"] == [second]
    for entry in (first, second):
        assert sha256(tmp_path / entry["path"]) == entry["sha256"]
    assert register(replace=True)["asset"] == second and len(list((tmp_path / "assets").iterdir())) == 2


def test_world_failure_leaves_no_file(tmp_path):
    packet, world = _packet(tmp_path), _world(tmp_path)
    before = world.read_bytes()
    with pytest.raises(PipelineError, match="対象が未登録"):
        handoff_register.register_world(packet, world, asset_id="x", eras=["*"], subjects=["nobody"])
    assert world.read_bytes() == before and not (tmp_path / "assets").exists()


def test_video_is_registered_as_a_clip(tmp_path):
    (tmp_path / "made.mp4").write_bytes(b"movie")
    job = _write(tmp_path / "clip.json", {"schema_version": "video-job/0.1", "prompt": "pan"})
    _, packet = handoff_video.take_result(job, tmp_path / "made.mp4")
    done = handoff_register.register_world(packet, _world(tmp_path), asset_id="pan", eras=["*"], subjects=[])
    assert done["asset"]["kind"] == "clip" and done["asset"]["path"] == "assets/pan.mp4"
    with pytest.raises(PipelineError, match="動画"):
        handoff_register.register_fx_shot(packet, _shot(tmp_path))


def _shot(tmp_path, **assets):
    return _write(tmp_path / "shot.json", {"schema_version": "fx-shot/0.4", "output": {"width": 96, "height": 64, "fps": 24},
                                           "duration_s": 1, "assets": {"base": "base.png", **assets}})


def test_fx_shot_gets_depth_and_masks_and_keeps_user_settings(tmp_path):
    ramp = np.repeat(np.linspace(0, 255, 96).astype(np.uint8)[None], 64, axis=0)
    depth = _packet(tmp_path, "depth", Image.fromarray(ramp))
    shot = _shot(tmp_path, depth={"path": "old.png", "normalize": "none"})
    with pytest.raises(PipelineError, match="unpack"):
        handoff_register.register_fx_shot(depth, shot)
    handoff_unpack.unpack_packet(depth)
    with pytest.raises(PipelineError, match="--replace"):
        handoff_register.register_fx_shot(depth, shot)
    assert handoff_register.register_fx_shot(depth, shot, replace=True)["slots"] == ["assets.depth"]
    # 同じ依頼の絵を作り直したら、前の絵の展開は使わない
    Image.fromarray(255 - ramp).save(tmp_path / "again.png")
    _, again = handoff_job.take_result(tmp_path / "depth.json", tmp_path / "again.png")
    assert again == depth
    with pytest.raises(PipelineError, match="作り直されています"):
        handoff_register.register_fx_shot(depth, shot, replace=True)
    handoff_unpack.unpack_packet(depth)
    old = json.loads(shot.read_text(encoding="utf-8"))["assets"]["depth"]["path"]
    handoff_register.register_fx_shot(depth, shot, replace=True)      # 前の絵は残し、新しいフォルダーに置く
    new = json.loads(shot.read_text(encoding="utf-8"))["assets"]["depth"]["path"]
    assert new != old and sha256(tmp_path / new) != sha256(tmp_path / old)
    handoff_register.register_fx_shot(depth, shot, replace=True, dest="assets/again")
    alpha = np.zeros((64, 96, 4), dtype=np.uint8)
    alpha[16:48, 24:72] = (90, 90, 90, 255)
    cutout = _packet(tmp_path, "cutout", Image.fromarray(alpha))
    handoff_unpack.unpack_packet(cutout)
    assert handoff_register.register_fx_shot(cutout, shot, prefix="hero_")["slots"] == ["assets.masks.hero_cutout"]

    pytest.importorskip("cv2")
    from mv_pipeline.fx.spec import load_spec
    assets = load_spec(shot).data["assets"]
    assert assets["depth"]["normalize"] == "none" and assets["depth"]["near"] == "white"
    assert (tmp_path / assets["depth"]["path"]).is_file() and "hero_cutout" in assets["masks"]


def test_layers_fill_background_and_refuse_other_files_at_the_destination(tmp_path):
    base = np.full((64, 96, 4), 90, dtype=np.uint8)
    base[..., 3] = 255
    front = np.zeros_like(base)
    front[16:48, 24:72] = (200, 40, 40, 255)
    folder = tmp_path / "layers_in"
    folder.mkdir()
    Image.fromarray(base).save(folder / "a.png")
    Image.fromarray(front).save(folder / "b.png")
    Image.new("RGB", (96, 64), (90, 90, 90)).save(tmp_path / "base.png")
    job = _write(tmp_path / "layers.json", {"schema_version": "image-job/0.1", "kind": "layers",
                                            "inputs": [{"role": "base", "path": "base.png"}]})
    _, packet = handoff_job.take_result(job, folder)
    handoff_unpack.unpack_packet(packet)
    shot = _shot(tmp_path)
    (tmp_path / "plates").mkdir()
    (tmp_path / "plates/background_plate.png").write_bytes(b"mine")
    before = shot.read_bytes()
    with pytest.raises(PipelineError, match="別のファイル"):
        handoff_register.register_fx_shot(packet, shot, dest="plates")
    assert shot.read_bytes() == before and [p.name for p in (tmp_path / "plates").iterdir()] == ["background_plate.png"]
    slots = handoff_register.register_fx_shot(packet, shot)["slots"]
    assert "assets.background" in slots and "assets.masks.foreground_union" in slots


def test_assets_json_through_the_cli(tmp_path, capsys):
    packet = _packet(tmp_path)
    manifest = tmp_path / "assets.json"
    assert cli.main(["handoff", "register", str(packet), "--assets-json", str(manifest), "--id", "a1", "--dest", "stills/a1.png"]) == 0
    assert json.loads(manifest.read_text(encoding="utf-8"))["assets"][0]["path"] == "stills/a1.png"
    assert cli.main(["handoff", "register", str(packet), "--assets-json", str(manifest)]) != 0
    capsys.readouterr()
