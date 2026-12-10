"""完了済みの `mv handoff` パケット（`image-job-result/0.1`）から、`contracts/assets.schema.json`（v0.1）準拠の
`assets.json` エントリを組み立てて書き出す補助モジュール。

- `contracts/assets.schema.json` は変更せず、既存の `source: "generated"` / `prompt` / `reference_asset_ids` /
  `generator` / `generation_params` へそのまま収める。
- ネットワーク通信は行わない。`cv2` に依存しない。
- 単体でも `uv run python -m mv_pipeline.handoff_assets PACKET --asset-id ID --dest-rel REL --project-dir DIR` で実行できる。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import jsonschema
from PIL import Image

from . import handoff_job
from .io import PipelineError, atomic_json, read_json, safe_path, schema_lines, sha256

ASSET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
ASSETS_SCHEMA_VERSION = "0.1"
_CONTRACTS_SCHEMA = Path(__file__).resolve().parents[2] / "contracts" / "assets.schema.json"


def _load_assets_schema() -> dict:
    if not _CONTRACTS_SCHEMA.is_file():
        raise PipelineError(f"contracts/assets.schema.json が見つかりません: {_CONTRACTS_SCHEMA}")
    return json.loads(_CONTRACTS_SCHEMA.read_text(encoding="utf-8"))


def _flatten_generation_params(request: dict, result: dict, output_item: dict) -> dict:
    """contracts/assets.schema.json の generation_params（プリミティブ値のみの辞書）へ要約する。"""
    params: dict[str, str | int | float | bool | None] = {
        "job_kind": str(request.get("kind") or ""),
        "request_sha256": str(result["request_sha256"]),
    }
    if output_item.get("pixel_sha256"):
        params["pixel_sha256"] = str(output_item["pixel_sha256"])
    tool = result.get("tool") or {}
    if tool.get("model"):
        params["model"] = str(tool["model"])
    if tool.get("version"):
        params["tool_version"] = str(tool["version"])
    for key, val in (request.get("settings") or {}).items():
        if isinstance(val, (str, int, float, bool)) or val is None:
            params[f"setting_{key}"] = val
        elif isinstance(val, list) and all(isinstance(v, (str, int, float, bool)) for v in val):
            params[f"setting_{key}"] = ",".join(str(v) for v in val)
    usage = result.get("usage")
    if isinstance(usage, dict):
        for uk in ("total_input_tokens", "total_output_tokens", "total_thought_tokens", "total_tokens"):
            if isinstance(usage.get(uk), (int, float)):
                params[uk] = int(usage[uk])
    return params


def build_asset_entry(
    packet_or_job,
    *,
    asset_id: str,
    dest_rel: str,
    project_dir: Path,
    output_index: int = 0,
    reference_asset_ids: list[str] | None = None,
    source: str = "generated",
    result_path: Path | None = None,
    copy_file: bool = True,
) -> dict:
    """完了済みパケットの出力画像を project_dir/dest_rel へ配置し、assets.schema.json 準拠の 1 エントリを返す。"""
    if not ASSET_ID_RE.match(asset_id):
        raise PipelineError(f"asset_id は英数字で始まり英数字・_・- のみにしてください: {asset_id!r}")
    if source not in ("generated", "imported"):
        raise PipelineError(f"source は 'generated' か 'imported' にしてください: {source!r}")
    refs = list(reference_asset_ids or [])
    for ref_id in refs:
        if not ASSET_ID_RE.match(ref_id):
            raise PipelineError(f"reference_asset_id の形式が不正です: {ref_id!r}")

    project_root = Path(project_dir).resolve()
    dest_path = safe_path(project_root, dest_rel)
    rel_posix = dest_path.relative_to(project_root).as_posix()

    packet_dir, request, request_sha = handoff_job._load_packet_from_target(packet_or_job)
    res_file = Path(result_path).resolve() if result_path else (packet_dir / handoff_job.RESULT_NAME)
    result = handoff_job.read_result(res_file, request_sha, packet_dir=packet_dir)
    if result["status"] != "ok" or not result["outputs"]:
        raise PipelineError(f"結果が ok ではないため asset 化できません（status={result['status']}, reason={result.get('reason')}）")
    if not (0 <= output_index < len(result["outputs"])):
        raise PipelineError(f"output_index が範囲外です（0..{len(result['outputs']) - 1}、指定 {output_index}）")

    out_item = result["outputs"][output_index]
    src_file = handoff_job._safe_packet_file(packet_dir, out_item["file"])
    if not src_file.is_file():
        raise PipelineError(f"出力画像が見つかりません: {src_file}")

    if copy_file:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest_path)
    elif not dest_path.is_file():
        raise PipelineError(f"--no-copy ですが配置先ファイルが存在しません: {dest_path}")

    with Image.open(dest_path) as img:
        w, h = img.size

    tool = result.get("tool") or {}
    generator = tool.get("model") or tool.get("name") or None
    prompt = request.get("prompt")
    if isinstance(prompt, str) and not prompt.strip():
        prompt = None

    entry = {
        "asset_id": asset_id,
        "path": rel_posix,
        "sha256": sha256(dest_path),
        "width": int(w),
        "height": int(h),
        "source": source,
        "prompt": prompt,
        "reference_asset_ids": refs,
        "generator": str(generator) if generator else None,
        "generation_params": _flatten_generation_params(request, result, out_item),
    }

    validate_assets_doc({"schema_version": ASSETS_SCHEMA_VERSION, "assets": [entry]})
    return entry


def validate_assets_doc(doc: dict) -> None:
    schema = _load_assets_schema()
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(doc),
        key=lambda e: [str(p) for p in e.absolute_path],
    )
    if errors:
        raise PipelineError("assets.json が contracts/assets.schema.json に合いません:\n" + "\n".join(schema_lines(errors)))


def upsert_assets_json(assets_json_path: Path, entry: dict, *, replace: bool = False) -> dict:
    """assets.json（無ければ新規作成）へ entry を追加または置換し、contracts/assets.schema.json で検証して保存する。"""
    path = Path(assets_json_path).resolve()
    if path.is_file():
        doc = read_json(path)
        validate_assets_doc(doc)
        items = list(doc["assets"])
    else:
        items = []

    existing_idx = next((i for i, a in enumerate(items) if a["asset_id"] == entry["asset_id"]), None)
    if existing_idx is not None:
        if not replace:
            raise PipelineError(
                f"asset_id {entry['asset_id']!r} はすでに {path.name} に存在します（上書きする場合は --replace を付けてください）"
            )
        items[existing_idx] = entry
    else:
        items.append(entry)

    updated = {"schema_version": ASSETS_SCHEMA_VERSION, "assets": items}
    validate_assets_doc(updated)
    atomic_json(path, updated)
    return updated


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mv_pipeline.handoff_assets",
        description="Build or upsert a contracts/assets.schema.json entry from a completed mv handoff packet.",
    )
    parser.add_argument("packet", type=Path, help="handoff packet dir, request.json, or job.json")
    parser.add_argument("--asset-id", required=True, help="asset_id (^[A-Za-z0-9][A-Za-z0-9_-]*$)")
    parser.add_argument("--dest-rel", required=True, help="relative destination path inside --project-dir")
    parser.add_argument("--project-dir", required=True, type=Path, help="project root directory")
    parser.add_argument("--assets-json", type=Path, help="optional assets.json path to upsert the built entry into")
    parser.add_argument("--output-index", type=int, default=0, help="index in result.json outputs (default: 0)")
    parser.add_argument("--ref", action="append", default=[], dest="refs", help="reference_asset_ids entry (repeatable)")
    parser.add_argument("--source", choices=("generated", "imported"), default="generated")
    parser.add_argument("--result", type=Path, help="override result.json path")
    parser.add_argument("--no-copy", action="store_true", help="do not copy file (assume dest-rel already exists)")
    parser.add_argument("--replace", action="store_true", help="replace existing asset_id in --assets-json")
    args = parser.parse_args(argv)

    try:
        entry = build_asset_entry(
            args.packet,
            asset_id=args.asset_id,
            dest_rel=args.dest_rel,
            project_dir=args.project_dir,
            output_index=args.output_index,
            reference_asset_ids=args.refs,
            source=args.source,
            result_path=args.result,
            copy_file=not args.no_copy,
        )
        out: dict = {"entry": entry}
        if args.assets_json is not None:
            doc = upsert_assets_json(args.assets_json, entry, replace=args.replace)
            out["assets_json"] = str(args.assets_json.resolve())
            out["assets_count"] = len(doc["assets"])
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except PipelineError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
