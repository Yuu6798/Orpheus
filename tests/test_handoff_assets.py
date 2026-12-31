"""`mv_pipeline.handoff_assets`（完了済みパケット → `contracts/assets.schema.json` エントリ書き出し）のテスト。"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import handoff_assets, handoff_job
from mv_pipeline.io import PipelineError, sha256
from mv_pipeline.runner import project_lock

REPO_ROOT = Path(__file__).resolve().parents[1]
STANDIN_SCRIPT = REPO_ROOT / "scripts" / "image_standin.py"


def _write_rgb(path: Path, color=(90, 130, 180), size=(120, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def _standin_adapter(path: Path) -> Path:
    cfg = {
        "tool": "image-standin",
        "version": "0.1",
        "argv": [sys.executable, str(STANDIN_SCRIPT), "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"],
        "sends_data": False,
    }
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_build_asset_entry_and_upsert_validates_against_contracts_schema(tmp_path):
    _write_rgb(tmp_path / "ref.png", size=(128, 96))
    job = {
        "schema_version": "image-job/0.1",
        "kind": "generate",
        "inputs": [{"role": "reference", "path": "ref.png", "label": "char"}],
        "prompt": "clean turnaround sheet",
        "settings": {"image_size": "2K", "aspect_ratio": "16:9"},
    }
    job_path = tmp_path / "job_gen.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    adapter = _standin_adapter(tmp_path / "adapter.json")

    pkt = tmp_path / "pkt_gen"
    handoff_job.run_job(job_path, adapter, out=pkt)

    proj = tmp_path / "proj"
    proj.mkdir()
    entry = handoff_assets.build_asset_entry(
        pkt,
        asset_id="turnaround_01",
        dest_rel="assets/turnaround_01.png",
        project_dir=proj,
        reference_asset_ids=["char_ref_01"],
    )
    assert entry["asset_id"] == "turnaround_01"
    assert entry["path"] == "assets/turnaround_01.png"
    assert entry["source"] == "generated"
    assert entry["prompt"] == "clean turnaround sheet"
    assert entry["reference_asset_ids"] == ["char_ref_01"]
    assert entry["generator"] == "standin"
    assert entry["generation_params"]["job_kind"] == "generate"
    assert entry["generation_params"]["setting_image_size"] == "2K"
    assert (proj / "assets" / "turnaround_01.png").is_file()

    # assets.json へ追記 -> 同 ID は --replace なしで拒否 -> --replace で上書き
    assets_json = proj / "assets.json"
    doc1 = handoff_assets.upsert_assets_json(assets_json, entry)
    assert doc1["schema_version"] == "0.1" and len(doc1["assets"]) == 1
    with pytest.raises(PipelineError, match="--replace"):
        handoff_assets.upsert_assets_json(assets_json, entry)

    entry2 = dict(entry, prompt="updated prompt")
    doc2 = handoff_assets.upsert_assets_json(assets_json, entry2, replace=True)
    assert len(doc2["assets"]) == 1 and doc2["assets"][0]["prompt"] == "updated prompt"


def test_handoff_assets_cli_and_rejects_bad_id_or_path_escape(tmp_path, capsys):
    _write_rgb(tmp_path / "base.png")
    job = {
        "schema_version": "image-job/0.1",
        "kind": "cutout",
        "inputs": [{"role": "base", "path": "base.png"}],
    }
    jpath = tmp_path / "job.json"
    jpath.write_text(json.dumps(job), encoding="utf-8")
    pkt = tmp_path / "pkt"
    handoff_job.run_job(jpath, _standin_adapter(tmp_path / "ad.json"), out=pkt)

    proj = tmp_path / "proj"
    proj.mkdir()
    assets_json = proj / "assets.json"
    rc = handoff_assets.main([
        str(pkt),
        "--asset-id", "cut_01",
        "--dest-rel", "img/cut_01.png",
        "--project-dir", str(proj),
        "--assets-json", str(assets_json),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["assets_count"] == 1 and out["entry"]["asset_id"] == "cut_01"

    # レシピに記載された旧モジュール名でも、別プロセスから同じ成果物を書き出せる。
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "mv_pipeline.handoff_assets", str(pkt),
         "--asset-id", "cut_01", "--dest-rel", "img/cut_01.png",
         "--project-dir", str(proj), "--assets-json", str(assets_json), "--replace"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60, check=True,
    )
    assert json.loads(completed.stdout) == out

    with pytest.raises(PipelineError, match="asset_id"):
        handoff_assets.build_asset_entry(pkt, asset_id="bad id!", dest_rel="a.png", project_dir=proj)
    with pytest.raises(PipelineError):
        handoff_assets.build_asset_entry(pkt, asset_id="ok_id", dest_rel="../escape.png", project_dir=proj)


@pytest.fixture
def registrations(tmp_path):
    job = tmp_path / "generate.json"
    job.write_text(json.dumps({"schema_version": "image-job/0.1", "kind": "generate", "prompt": "portrait"}))
    project = tmp_path / "project"
    manifest = project / "assets.json"
    packets = []
    for index, color in enumerate([(25, 50, 75), (175, 150, 125)]):
        img = _write_rgb(tmp_path / f"source{index}.png", color, (12, 8))
        _, packet = handoff_job.take_result(job, img, out=tmp_path / f"packet{index}")
        packets.append(packet)

    def register(index, *extra, asset_id="portrait", dest="art.png"):
        return handoff_assets.main([
            str(packets[index]), "--project-dir", str(project), "--dest-rel", dest,
            "--assets-json", str(manifest), "--asset-id", asset_id, *extra,
        ])

    return register, project, manifest


def test_registration_checks_permissions_and_hashes_before_changing_files(registrations):
    register, project, manifest = registrations
    art = project / "art.png"
    assert register(0) == 0
    old_image, old_manifest = art.read_bytes(), manifest.read_bytes()
    assert register(1) == 1
    assert register(1, "--replace", "--no-copy") == 1
    assert register(1, asset_id="other") == 1
    assert (art.read_bytes(), manifest.read_bytes()) == (old_image, old_manifest)

    assert register(1, "--replace") == 0
    assert art.read_bytes() != old_image
    entry = json.loads(manifest.read_text(encoding="utf-8"))["assets"][0]
    assert entry["sha256"] == sha256(art)
    assert entry["generation_params"]["pixel_sha256"] == handoff_job.pixel_sha256(art)
    assert register(1, "--no-copy", "--replace") == 0


def test_manifest_write_error_rolls_back_replacement_and_new_file(registrations, monkeypatch):
    register, project, manifest = registrations
    art = project / "art.png"
    assert register(0) == 0
    old_image, old_manifest = art.read_bytes(), manifest.read_bytes()

    def fail_write(path, doc):
        raise OSError("manifest write failed")

    monkeypatch.setattr(handoff_assets, "atomic_json", fail_write)
    assert register(1, "--replace") == 1
    assert register(1, asset_id="new", dest="new.png") == 1
    assert (art.read_bytes(), manifest.read_bytes()) == (old_image, old_manifest)
    assert not (project / "new.png").exists()


def test_busy_project_leaves_image_and_registration_untouched(registrations):
    register, project, manifest = registrations
    with project_lock(project):
        assert register(0) == 1
    assert not manifest.exists() and not (project / "art.png").exists()
    assert register(0) == 0
