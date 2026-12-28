"""Synthetic shot, signed ledger, independent executables and final colour/depth evidence."""

import os
import shutil
from pathlib import Path

import numpy as np
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import encode
from mv_pipeline.decompile import recast
from mv_pipeline.io import atomic_json, read_json, sha256

ROOT = Path(__file__).resolve().parents[1]


def test_two_cut_separate_process_recast(tmp_path):
    executables = {}
    for tool in ("daedalus", "aether", "terpsichore"):
        folder = ROOT / "tools" / tool / ".venv"
        binary = folder / "Scripts" / (tool + ".exe") if os.name == "nt" else folder / "bin" / tool
        assert binary.is_file(), f"run uv sync --locked --project tools/{tool}"
        executables[tool] = binary
    from test_decompile_pose import boot

    image, mark = boot()
    movie = tmp_path / "check.mp4"
    encode.write_video(movie, iter([image] * 8), (320, 180), 24, 1 / 3, 8)
    near = {**mark, "area_px2": {}, "frame": 5, "face_height_ratio": 0.61, "head_yaw_deg": 0}
    table, ledger = tmp_path / "marks.json", tmp_path / "ledger"
    atomic_json(table, dict(source_sha256=sha256(movie), anchors=[mark, near]))
    code, _, err = run_cli(
        "decompile",
        movie,
        "--category",
        "self_rendered",
        "--creator-signature",
        "test",
        "--starts",
        0,
        4,
        "--marks",
        table,
        "--out",
        ledger,
    )
    assert code == 0, err
    examples = ROOT / "tools" / "daedalus" / "examples"
    spec = read_json(examples / "move_spec.json")
    shutil.copyfile(examples / spec["recipe"], tmp_path / spec["recipe"])
    take = tmp_path / "take"
    spec.update(recast=True, motion=dict(gait=["stand"], fps=[24, 1]))
    atomic_json(tmp_path / "model.json", spec)
    recast.run(executables["daedalus"], "build", tmp_path / "model.json", take)
    profile = ROOT / "examples" / "recast" / "profile.json"
    args = ["decompile-recast", ledger, take, profile]
    for name, binary in executables.items():
        args.extend(["--" + name, binary])
    results = []
    for key in ("a", "b"):
        out = tmp_path / key
        code, summary, err = run_cli(*args, "--out", out)
        assert code == 0, err
        assert not summary["accepted"]
        report = read_json(out / "recast.json")
        assert report["video_sha256"] == sha256(out / "recast.mp4")
        assert report["obstructed_frames"] == 0 and report["iris_frames"] > 0
        assert [c["render_mode"] for c in report["cuts"]] == ["foreshortened_3d", "closeup_25d"]
        assert [r["frame"] for r in report["samples"]] == list(range(8))
        assert report["max_mesh_inside_mm"] <= 1e-8
        assert all(c["max_chain_inside_mm"] <= c["chain_limit_mm"] + 1e-8 for c in report["cuts"])
        with Image.open(out / "frames_depth" / "000008.png") as im:
            assert im.mode == "I;16" and np.asarray(im).max() > 0
        results.append({p.relative_to(out): sha256(p) for p in out.rglob("*") if p.is_file()})
    assert results[0] == results[1]
    (ledger / "cameras.json").write_bytes(b"{}")
    assert run_cli(*args, "--out", tmp_path / "broken")[0] != 0
    assert not (tmp_path / "broken").exists()
