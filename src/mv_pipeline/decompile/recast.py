"""Render a signed performance ledger with separate, explicitly chosen tool processes."""

import json
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..adapters.external import resolve_executable
from ..encode import write_video
from ..io import PipelineError, atomic_json, read_json, run_captured, safe_path, sha256
from ..validate import require
from . import scene


def run(executable, command, *args, score_diagnostics=False):
    binary = resolve_executable(str(executable))
    require(binary.suffix.lower() not in (".cmd", ".bat"), "独立ツールの実行ファイルを指定してください")
    # Keep the engines' command/accepted contract inside the outer mv response.
    env = os.environ.copy()
    env.pop("ORPHEUS_AGENT", None)
    result = run_captured([binary, command, *args], default_timeout=7200, env=env)
    diagnostic = score_diagnostics and command == "score" and result.returncode == 1
    if result.returncode and not diagnostic:
        message = (result.stderr or result.stdout or "")[-1600:]
        raise PipelineError(f"{binary.name} {command} の実行に失敗しました。{message}")
    record = json.loads(result.stdout)
    require(
        record.get("ok") is (not diagnostic)
        and record.get("command") == command
        and record.get("accepted") is False
        and (not diagnostic or record.get("technical_pass") is False),
        f"{binary.name} の結果を確認できません",
    )
    return record


def inputs(ledger, take, profile):
    from .ledger import SCHEMA, provenance

    files = [ledger / name for name in ("video_ledger.json", "key_anchors.npz", "cameras.json")]
    files.extend([take / "manifest.json", profile])
    require(all(p.is_file() for p in files), "確認済みの演出台帳とモデル、差し替え設定が必要です")
    checkpoint = [sha256(p) for p in files]
    data = read_json(files[0], finite_floats=True)
    require(
        data["schema_version"] == SCHEMA and data["accepted"] is False and "landmarks" in data,
        "関節とキメを確認した台帳を指定してください",
    )
    source = data["source_provenance"]
    provenance(source["category"], source["creator_signature"])
    require(
        checkpoint[1:3] == [data["anchors_sha256"], data["cameras_sha256"]], "台帳と資料のハッシュが一致しません"
    )
    plan = read_json(profile, finite_floats=True)
    require(plan["schema_version"] == "orpheus-recast/0.1", "差し替え設定の形式が不正です")
    ids = {s["shot_id"] for s in data["shots"]}
    require(
        set(plan.get("fields", {})) <= {str(i) for i in ids} and set(plan.get("spin_shots", [])) <= ids,
        "設定に存在しないショットがあります",
    )
    return data, plan, checkpoint


def evidence(folder, root, shot, report, size):
    manifest = read_json(folder / "manifest.json", finite_floats=True)
    require(
        manifest["schema_version"] == "aether-manifest/0.1"
        and manifest["command"] == "render"
        and manifest["accepted"] is False
        and sha256(folder / "render.json") == manifest["files"]["render.json"],
        "Aether の描画記録が一致しません",
    )
    payload = read_json(folder / "render.json", finite_floats=True)
    start, stop = shot["frame_range"]
    samples = payload["samples"]
    require(
        payload["accepted"] is False and len(samples) == stop - start + 1 and payload["resolution"] == size,
        "描画コマ数またはサイズが一致しません",
    )
    records = []
    for t, row in enumerate(samples, 1):
        optics = row["recast"]
        require(
            row["T"] == t and row["f"] == start + t and optics["remaining_samples"] == 0,
            "瞳を遮る前景または欠落コマがあります",
        )
        record = dict(frame=start + t - 1, shot_id=shot["shot_id"], **optics)
        for name, key, label in (
            ("frames_beauty", "file", "rgb_sha256"),
            ("frames_depth", "depth", "depth_sha256"),
        ):
            source = safe_path(folder, row[key])
            dest = root / name / f"{start + t:06d}.png"
            require(not dest.exists() and source.parent.name == name, "コマの出力先が重複しています")
            with Image.open(source) as image:
                require(
                    image.format == "PNG"
                    and list(image.size) == size
                    and image.mode == ("RGB" if key == "file" else "I;16"),
                    "カラーと16ビット深度の組が必要です",
                )
                image.load()
            record[label] = sha256(source)
            require(record[label] == manifest["files"][row[key]], "画像のハッシュが描画記録と一致しません")
            if key == "file":
                require(record[label] == row["sha256"], "カラー画像のハッシュが一致しません")
            source.rename(dest)
        records.append(record)
    report["iris_frames"] = sum(int(f["iris_pixels"] > 0) for f in records)
    report["petal_targets"] = payload.get("petal_targets", [])
    report["character_splats"] = payload["character_splats"]
    return records


def draw_all(root, table, take, plan, report, backend, aether):
    draw = root / "cast"
    cameras = read_json(draw / "cameras.json", finite_floats=True)
    with np.load(draw / "poses.npz", allow_pickle=False) as data:
        poses, fps = data["matrices"], data["fps"]
    for name in ("frames_beauty", "frames_depth"):
        (root / name).mkdir()
    render = partial(run, aether)
    records = []
    with TemporaryDirectory(dir=root.parent, prefix="recast-") as scratch:
        folder = Path(scratch)
        if any(s["render_mode"] != "closeup_25d" for s in table["shots"]):
            scene.build_static(take, folder, plan, render)
        for shot, cut in zip(table["shots"], report["cuts"], strict=True):
            require(
                cut["shot_id"] == shot["shot_id"] and cut["render_mode"] == shot["render_mode"],
                "差し替え後のカット番号が台帳と一致しません",
            )
            size = scene.shot_inputs(folder, draw, plan, shot, cut, cameras, poses, fps)
            with TemporaryDirectory(dir=folder) as sub:
                output = Path(sub) / "render"
                render("render", folder / "scene.json", output, "--backend", backend)
                records.extend(evidence(output, root, shot, cut, size))
    return records


def encode(root, count, size, fps):
    def stream():
        for t in range(1, count + 1):
            with Image.open(root / "frames_beauty" / f"{t:06d}.png") as image:
                yield np.array(image)

    write_video(root / "recast.mp4", stream(), size, fps, 16, count)


def check_physics(report, plan):
    require(
        report["accepted"] is False
        and 0 <= report["max_mesh_inside_mm"] <= 1e-8
        and 0 <= report["max_abs_sole_mm"] <= 1e-5,
        "衣装または靴底の検査が未解決です",
    )
    limit = plan.get("lookahead", {}).get("limit_mm", 0.5)
    require(
        report["cuts"]
        and all(
            c["chain_limit_mm"] == limit
            and 0 <= c["max_chain_inside_mm"] <= limit + 1e-8
            and 0 <= c["max_mesh_inside_mm"] <= 1e-8
            for c in report["cuts"]
        ),
        "補正後の衣装または揺れ物の鎖が許容範囲を超えています",
    )


def recast(ledger, take, profile, out, *, terpsichore, daedalus, aether, backend):
    from .ledger import new_folder

    ledger, take, profile = (Path(p).resolve() for p in (ledger, take, profile))
    table, plan, before = inputs(ledger, take, profile)
    source = table["source_provenance"]
    with new_folder(Path(out).absolute()) as root:
        run(terpsichore, "recast", ledger, take, profile, root / "body")
        run(daedalus, "recast", take, ledger, root / "body", profile, root / "cast")
        report = read_json(root / "cast" / "recast.json", finite_floats=True)
        check_physics(report, plan)
        for name, expected in report["files"].items():
            require(sha256(safe_path(root / "cast", name)) == expected, "動作の検査記録と実ファイルが一致しません")
        frames = draw_all(root, table, take, plan, report, backend, aether)
        count = source["total_frames"]
        require([f["frame"] for f in frames] == list(range(count)), "全コマが連続していません")
        size = plan.get("resolution", source["resolution"])
        encode(root, count, size, source["fps"])
        require(inputs(ledger, take, profile)[2] == before, "処理中に入力が変更されました")
        summary = dict(
            accepted=False,
            frames=count,
            shots=len(table["shots"]),
            fps=source["fps"],
            resolution=size,
            backend=backend,
            iris_frames=sum(int(f["iris_pixels"] > 0) for f in frames),
            obstructed_frames=sum(int(f["remaining_samples"] > 0) for f in frames),
            before_mesh_mm=report["before_mesh_mm"],
            max_mesh_inside_mm=report["max_mesh_inside_mm"],
            max_abs_sole_mm=report["max_abs_sole_mm"],
            video_sha256=sha256(root / "recast.mp4"),
        )
        atomic_json(root / "recast.json", dict(summary, cuts=report["cuts"], samples=frames, inputs_sha256=before))
    return dict(summary, directory=str(out))
