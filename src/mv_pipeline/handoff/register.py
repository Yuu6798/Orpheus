"""完了した束の出力を、次の工程の台帳へ登録する（`mv handoff register`）。送信はしない。

- `assets.json`（`contracts/assets.schema.json`）: `handoff_assets` の処理をそのまま使う。
- 世界の台帳の入力（`mv story propose` に渡す `world.json`）: ファイルを置き、`assets` に 1 件足す。特徴（`features`）は書かず、確認済みにもしない
  （`verified` は人が確かめて付ける）。採用は `mv story propose` と `review` で行う。
- fx ショットの設定（`fx-shot`）: `mv handoff unpack` の結果を `assets` の枠（base・background・depth・masks）に入れる。描き方は変えない。
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from ..io import PipelineError, atomic_json, read_json, safe_path, sha256
from ..runner import project_lock
from . import job as handoff_job
from . import video as handoff_video
from .packet import REQUEST_NAME, RESULT_NAME, safe_packet_file


def _completed(packet, result_path=None):
    """→ (束, 依頼, 結果, 動画か)。結果が ok でなければ止まる。"""
    root = Path(packet).resolve()
    request = read_json(root / REQUEST_NAME) if (root / REQUEST_NAME).is_file() else None
    video = isinstance(request, dict) and request.get("schema_version") == handoff_video.REQUEST_SCHEMA
    if video:
        read = handoff_video.read_result
        digest = sha256(root / REQUEST_NAME)
    else:
        read = handoff_job.read_result
        root, request, digest = handoff_job._load_packet_from_target(packet)
    result = read(Path(result_path).resolve() if result_path else root / RESULT_NAME, digest, root)
    if result["status"] != "ok" or not result["outputs"]:
        raise PipelineError(f"結果が ok ではないため登録できません（status={result['status']}, reason={result.get('reason')}）")
    return root, request, result, video


def _taken(source: Path, target: Path) -> bool:
    """置き場所に、中身の違うものが既にあるか。"""
    return target.exists() and (not target.is_file() or sha256(target) != sha256(source))


def _place(files: list[tuple[Path, Path]]) -> list[Path]:
    """(元, 置き場所) を写す。同じ中身が既にあれば使い、違うファイルがあれば何も写さずに止まる。→ 新しく作ったファイル。"""
    for source, target in files:
        if _taken(source, target):
            raise PipelineError(f"同じ配置先に別のファイルがあります。--dest で別の場所を指定してください: {target}")
    made: list[Path] = []
    try:
        for source, target in files:
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            shutil.copyfile(source, partial)
            made.append(partial)
            partial.replace(target)
            made[-1] = target
    except OSError:
        _remove(made)
        raise
    return made


def _remove(paths):
    for path in paths:
        path.unlink(missing_ok=True)


def register_world(packet, world_path, *, asset_id, eras, subjects, output_index=0, kind=None, dest=None, depends=(),
                   verified=False, replace=False, result_path=None) -> dict:
    from ..story import world as ledger

    world_path = Path(world_path).resolve()
    root, request, result, video = _completed(packet, result_path)
    if not 0 <= output_index < len(result["outputs"]):
        raise PipelineError(f"--output-index は 0〜{len(result['outputs']) - 1} にしてください")
    output = result["outputs"][output_index]
    source = safe_packet_file(root, output["file"])
    tool = result["tool"]
    entry = {
        "id": asset_id, "kind": kind or ("clip" if video else "image"), "path": dest or f"assets/{asset_id}{source.suffix.lower()}",
        "source": f"mv handoff {result['request_sha256'][:16]} / {tool.get('model') or tool['name']}",
        "subjects": list(subjects), "eras": list(eras), "features": {}, "verified": bool(verified), "sha256": output["sha256"],
        **({"depends": list(depends)} if depends else {}),
    }
    with project_lock(world_path.parent):
        world = read_json(world_path)
        if not isinstance(world, dict) or not isinstance(world.get("assets"), list):
            raise PipelineError(f"mv story propose に渡す world.json を指定してください: {world_path.name}")
        assets = list(world["assets"])
        index = next((i for i, item in enumerate(assets) if item.get("id") == asset_id), None)
        if index is None:
            assets.append(entry)
        elif replace:
            if not dest and _taken(source, safe_path(world_path.parent, entry["path"])):
                # 作り直した絵。前の絵はほかの設定が使っていることがあるので上書きせず、中身で決まる新しい名前で置く
                entry["path"] = f"assets/{asset_id}-{output['sha256'][:12]}{source.suffix.lower()}"
            assets[index] = entry        # 特徴と確認の記録は前の絵のものなので引き継がない
        else:
            raise PipelineError(f"素材 {asset_id} は登録済みです。差し替えるなら --replace を付けてください")
        updated = {**world, "assets": assets}
        ledger.validate_world(updated)
        made = _place([(source, safe_path(world_path.parent, entry["path"]))])
        try:
            atomic_json(world_path, updated)
        except BaseException:
            _remove(made)
            raise
    previous = world["assets"][index].get("path") if index is not None else None
    return {"registered": "world", "world": str(world_path), "asset": entry, "replaced": index is not None,
            **({"previous_file": previous} if previous and previous != entry["path"] else {}),
            "next": "mv story propose LEDGER WORLD.json --note ..."}


def _fx_files(root, request, result, unpacked) -> tuple[dict, dict]:
    """→ (assets の枠の名前 → ファイル, マスクの id → ファイル)。"""
    kind = request["kind"]
    if kind == "generate":
        return {"base": safe_packet_file(root, result["outputs"][0]["file"])}, {}
    if kind not in ("layers", "cutout", "depth", "upscale"):
        hint = "範囲の外を戻した絵を mv handoff check --job --restore で作り、assets.base に指定してください" if kind == "edit" else "fx ショットに渡す枠がありません"
        raise PipelineError(f"kind={kind} の結果は fx ショットへ登録できません。{hint}")
    folder = Path(unpacked).resolve() if unpacked else root / "unpacked"
    if not (folder / "unpack_report.json").is_file():
        raise PipelineError(f"展開した結果がありません。先に mv handoff unpack を実行してください: {folder}")
    report = read_json(folder / "unpack_report.json")
    if report.get("request_sha256") != result["request_sha256"]:
        raise PipelineError("展開した結果が別の依頼のものです。mv handoff unpack をやり直してください")
    current = [item["sha256"] for item in result["outputs"]]
    if report.get("result_outputs_sha256", current) != current:
        raise PipelineError("展開した後に絵が作り直されています。mv handoff unpack をやり直してください")
    files = {item["role"]: folder / item["file"] for item in report["outputs"]}
    for item in report["outputs"]:
        if not (folder / item["file"]).is_file() or sha256(folder / item["file"]) != item["sha256"]:
            raise PipelineError(f"展開したファイルが記録と一致しません: {item['file']}")
    slots = {slot: files[role] for slot, role in (("background", "background_plate"), ("depth", "depth_16bit"),
                                                  ("base", "upscaled_aligned")) if role in files}
    masks = {role.removeprefix("mask_"): path for role, path in files.items() if role.startswith("mask_")}
    return slots, masks


def register_fx_shot(packet, shot_path, *, unpacked=None, dest=None, prefix="", replace=False, result_path=None) -> dict:
    from ..fx import spec

    shot_path = Path(shot_path).resolve()
    root, request, result, video = _completed(packet, result_path)
    if video:
        raise PipelineError("動画は fx ショットの assets に入りません。mv fx clips か、世界の台帳（--world）を使ってください")
    slots, masks = _fx_files(root, request, result, unpacked)
    folder = dest or f"assets/handoff_{result['request_sha256'][:12]}"
    with project_lock(shot_path.parent):
        shot = read_json(shot_path)
        if not isinstance(shot, dict) or not isinstance(shot.get("assets"), dict):
            raise PipelineError(f"assets のある fx ショットの設定を指定してください: {shot_path.name}")
        assets = {**shot["assets"], "masks": dict(shot["assets"].get("masks") or {})}
        files, written = [], []
        if replace and not dest and any(_taken(path, safe_path(shot_path.parent, f"{folder}/{path.name}")) for path in (*slots.values(), *masks.values())):
            # 同じ依頼の絵を作り直した。前の絵は上書きせず、中身で決まる新しいフォルダーに置く
            folder += "-" + hashlib.sha256("".join(item["sha256"] for item in result["outputs"]).encode()).hexdigest()[:12]

        def fill(table, key, source, label, extra):
            rel = f"{folder}/{source.name}"
            files.append((source, safe_path(shot_path.parent, rel)))
            old = table.get(key)
            old_path = old.get("path") if isinstance(old, dict) else old
            if old is not None and old_path != rel and not replace:
                raise PipelineError(f"{label} は指定済みです（{old_path}）。差し替えるなら --replace を付けてください")
            # 深度の領域やマスクのぼかしなど、利用者が足した設定は残す
            table[key] = {**old, "path": rel, **extra} if isinstance(old, dict) else ({"path": rel, **extra} if extra else rel)
            written.append(label)

        for slot, path in slots.items():
            fill(assets, slot, path, f"assets.{slot}", {"near": "white"} if slot == "depth" else {})
        for name, path in masks.items():
            fill(assets["masks"], prefix + name, path, f"assets.masks.{prefix + name}", {})
        if not assets["masks"]:
            del assets["masks"]
        updated = {**shot, "assets": assets}
        spec.parse_spec(updated, shot_path.parent, shot_path)
        made = _place(files)
        try:
            atomic_json(shot_path, updated)
        except BaseException:
            _remove(made)
            raise
    return {"registered": "fx-shot", "shot": str(shot_path), "slots": written, "folder": folder}
