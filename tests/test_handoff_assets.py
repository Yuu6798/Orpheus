"""`mv_pipeline.handoff_assets`（完了済みパケット → `contracts/assets.schema.json` エントリ書き出し）のテスト。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import handoff_assets, handoff_job
from mv_pipeline.io import PipelineError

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
    ref_path = _write_rgb(tmp_path / "ref.png", size=(128, 96))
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
    base_path = _write_rgb(tmp_path / "base.png")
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

    with pytest.raises(PipelineError, match="asset_id"):
        handoff_assets.build_asset_entry(pkt, asset_id="bad id!", dest_rel="a.png", project_dir=proj)
    with pytest.raises(PipelineError):
        handoff_assets.build_asset_entry(pkt, asset_id="ok_id", dest_rel="../escape.png", project_dir=proj)
