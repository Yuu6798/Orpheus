"""描画前の数値報告と指定された現物を照合する。報告内のパスは開かず、描画もしない。"""

import hashlib
import json
import re
from pathlib import Path

from ..io import PipelineError, atomic_json, sha256
from . import coverage

SOURCE = "daedalus-preflight/0.1"
SCHEMA = "gate-preflight-report/0.1"
REPORT_NAME = "preflight_report.json"
CHECKS = ("collision_bars", "iris_occlusion", "grounding_and_motion", "interpolation_risk")
SURFACE = ("surface_contacts", "motion_limits", *CHECKS[1:])
UNFINISHED = {"not_run", "not_recorded", "partial", "skip"}
STATES = {"pass", "warn", "fail", "info"} | UNFINISHED
FILES = ("poses", "keys", "cloth", "surface_plan", "camera", "beats", "anchors", "drawing_poses")
# The caller selects a current take. A report can never select an arbitrary file to open.
MEMBERS = {"take": "manifest.json", "skeleton": "skeleton.json", "model": "model.npz",
           "spec": "source/spec.json", "rig": "recast.json"}


def _object(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError("duplicate JSON key")
    if item.get("accepted", False) is not False:
        raise ValueError("accepted must be false")
    if "images_opened" in item and (type(item["images_opened"]) is not int or item["images_opened"] != 0):
        raise ValueError("images_opened must be zero")
    return item


def _read(path):
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_object)
        json.dumps(data, allow_nan=False)
    except (OSError, ValueError, RecursionError) as exc:
        raise PipelineError(f"描画前の検査報告を読み込めません（{path.name}）: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SOURCE:
        raise PipelineError(f"描画前の検査報告は {SOURCE} を指定してください")
    if (data.get("accepted") is not False or data.get("images_opened") != 0
            or type(data.get("technical_pass")) is not bool or not isinstance(data.get("inputs"), dict)
            or data.get("status") not in ("pass", "pass_with_warnings", "incomplete", "fail")):
        raise PipelineError("描画前の検査報告の必須欄を確認してください")
    return data, hashlib.sha256(raw).hexdigest()


def _checks(data):
    rows = data.get("checks")
    if data.get("profile", "bars") not in ("bars", "surface"):
        raise PipelineError("未対応の描画前検査です")
    expected = SURFACE if data.get("profile") == "surface" else CHECKS
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise PipelineError(f"描画前の検査には {len(expected)} 行の結果が必要です")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.get("check") not in expected or row["check"] in seen
                or not isinstance(row.get("status"), str) or row["status"] not in STATES
                or not isinstance(row.get("summary"), str) or not isinstance(row.get("metrics"), dict)
                or not isinstance(row.get("problems"), list)):
            raise PipelineError("描画前の検査名・重複・結果・要約・数値・問題の欄を確認してください")
        seen.add(row["check"])
    return rows


def _plan(data):
    plan = data.get("key_plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("events"), list):
        raise PipelineError("描画前の検査に key_plan と events が必要です")
    count = data.get("frames")
    if count is not None and (type(count) is not int or count < 1):
        raise PipelineError("frames は正の整数です")
    for key in ("recommended_direct_frames", "unkeyed_risk_frames"):
        frames = plan.get(key)
        if (not isinstance(frames, list)
                or any(type(f) is not int or f < 0 or (count is not None and f >= count) for f in frames)
                or len(set(frames)) != len(frames)):
            raise PipelineError(f"key_plan.{key} は重複のない 0 始まりのコマの並びです")
    if not set(plan["unkeyed_risk_frames"]) <= set(plan["recommended_direct_frames"]):
        raise PipelineError("直接描画の推奨に含まれないコマが漏れの一覧にあります")
    return plan


def _freshness(inputs, key, path):
    entry = inputs.get(key)
    if entry is not None and not isinstance(entry, dict):
        raise PipelineError(f"inputs.{key} の記録はオブジェクトにしてください")
    expected = entry.get("sha256") if entry else None
    try:
        actual = sha256(path)
    except OSError as exc:
        raise PipelineError(f"照合する {key} を読み込めません（{path.name}）") from exc
    if expected is None:
        status, summary = "not_recorded", f"{key} の SHA-256 が記録されていません"
    elif not isinstance(expected, str) or not re.fullmatch("[0-9a-fA-F]{64}", expected) or expected.lower() != actual:
        status, summary = "fail", f"{key} の SHA-256 が違います。現在の入力で再検査してください"
    else:
        status, summary = "pass", f"{key} の SHA-256 が一致しました"
    return {"check": key + "_sha256", "status": status, "summary": summary, "name": path.name,
            "recorded": expected, "sha256": actual}


def _status(rows, fail_on_warn=False):
    states = {r["status"] for r in rows}
    if "fail" in states or (fail_on_warn and "warn" in states):
        return "fail"
    if UNFINISHED & states:
        return "incomplete"
    return "pass_with_warnings" if "warn" in states else "pass"


def _take_root(take):
    """Accept Daedalus demo folders too. Never use a path recorded in the report."""
    if take is None:
        return None
    root = Path(take).resolve()
    manifest = root / MEMBERS["take"]
    if manifest.exists() or manifest.is_symlink():
        return root
    nested = root / "take"
    if nested.resolve() != nested:
        raise PipelineError("照合する take 内のリンクは使えません（take）")
    return nested if (nested / MEMBERS["take"]).is_file() else root


def _targets(data, paths, take):
    """Match the inputs that were actually used, including optional corrections and plans."""
    required = {"poses", "keys"}
    if data.get("profile") == "surface":
        required.add("surface_plan")
    inputs = data["inputs"]
    if set(inputs) - set(FILES) - MEMBERS.keys():
        raise PipelineError("未対応の検査入力を含むため、すべての現物を照合できません")
    for key, path in paths.items():
        if path is not None or key in required or inputs.get(key) is not None:
            yield key, Path(path) if path is not None else None, key
    root = _take_root(take)
    for key, filename in MEMBERS.items():
        if inputs.get(key) is None and not (key == "take" and root is not None):
            continue
        path = root / filename if root is not None else None
        if path is not None and path.resolve() != path:
            raise PipelineError(f"照合する take 内のリンクは使えません（{filename}）")
        yield key, path, "take"


def measure(report, poses=None, keys=None, *, cloth=None, surface_plan=None, camera=None, beats=None,
            anchors=None, drawing_poses=None, take=None, strict=True, fail_on_warn=False):
    source = Path(report)
    data, digest = _read(source)
    rows, plan = _checks(data), _plan(data)
    # An inconsistent summary must never turn a failed or missing measurement into a pass.
    state = _status(rows)
    risk = next(r for r in rows if r["check"] == "interpolation_risk")
    # Older producers reported "info" for a missing plan and even "pass" for [].
    # Keep their recommendation, but never certify an unmeasured reach.
    metrics = risk["metrics"]
    if risk["status"] in ("pass", "warn", "info") and (
            ("predicted_reach" in metrics and metrics["predicted_reach"] != "measured")
            or ("planned_keys" in metrics and not metrics["planned_keys"])):
        rows.append({"check": "predicted_reach", "status": "not_run",
                     "summary": "到達距離が未測定です。空でない --keys を使って再検査してください"})
    if plan["unkeyed_risk_frames"] and risk["status"] not in ("warn", "fail"):
        rows.append({"check": "key_plan", "status": "fail", "summary": "直接描画の漏れが中割りの検査結果に反映されていません"})
    # Earlier reports used technical_pass=True even for incomplete measurements.
    if data["status"] != state or (state != "incomplete" and data["technical_pass"] != (state != "fail")):
        rows.append({"check": "report_status", "status": "fail", "summary": "検査行の結果と報告の集計が一致しません"})
    if strict is not True:
        rows.append({"check": "strict", "status": "not_run", "summary": "描画前検査には --strict を指定してください"})
    paths = dict(poses=poses, keys=keys, cloth=cloth, surface_plan=surface_plan,
                 camera=camera, beats=beats, anchors=anchors, drawing_poses=drawing_poses)
    for key, path, option in _targets(data, paths, take):
        if path is None:
            rows.append({"check": key + "_sha256", "status": "not_run",
                         "summary": f"{key} の現物を照合するため --{option.replace('_', '-')} を指定してください"})
        else:
            rows.append(_freshness(data["inputs"], key, path))
    status = _status(rows, fail_on_warn)
    return {"schema_version": SCHEMA, "accepted": False, "technical_pass": status in ("pass", "pass_with_warnings"),
            "images_opened": 0,
            "source": {"name": source.name, "sha256": digest}, "status": status, "checks": rows, "key_plan": plan,
            "fail_on_warn": fail_on_warn}


def run(report, out=None, poses=None, keys=None, *, cloth=None, surface_plan=None, camera=None, beats=None,
        anchors=None, drawing_poses=None, take=None, strict=True, fail_on_warn=False):
    source = Path(report)
    out = Path(out) if out else source.with_name(source.stem + "_gate_report")
    target = out / REPORT_NAME
    paths = dict(poses=poses, keys=keys, cloth=cloth, surface_plan=surface_plan,
                 camera=camera, beats=beats, anchors=anchors, drawing_poses=drawing_poses)
    root = _take_root(take)
    if (any(target.resolve() == Path(p).resolve() for p in (source, *paths.values()) if p is not None)
            or (root is not None and target.resolve().is_relative_to(root))):
        raise PipelineError("preflight_report.json を入力と別の場所に書いてください")
    result = measure(source, **paths, take=root, strict=strict, fail_on_warn=fail_on_warn)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(target, result)
    return result, out


def summary(report, out):
    return {"status": report["status"], "technical_pass": report["technical_pass"],
            "accepted": False, "report": str(out / REPORT_NAME),
            "checks": [{k: r[k] for k in ("check", "status", "summary")} for r in report["checks"]]}


def configured(value, base, out, *, strict=True):
    """gate.json の preflight 内だけでパスを解決する。外側の poses はつなぎ目の別形式。"""
    if isinstance(value, str):
        value = {"report": value}
    if (not isinstance(value, dict) or "report" not in value or set(value) - {"report", "take", *FILES}
            or any(not isinstance(v, str) or not v.strip() for v in value.values())):
        raise PipelineError("preflight には report と検査に使った各入力のパスを指定してください")
    paths = {k: base / v for k, v in value.items()}
    report, _ = run(out=out, strict=strict, **paths)
    status = {"fail": "fail", "incomplete": "skip", "pass_with_warnings": "warn", "pass": "pass"}[report["status"]]
    problems = [{"text": r["check"], "detail": r["summary"]} for r in report["checks"]
                if r["status"] not in ("pass", "info")]
    row = {"check": coverage.KEYS["preflight"][0], "status": status,
           "summary": f"描画前の検査 {report['status']}（詳細は {REPORT_NAME}）", "problems": problems,
           "has_warnings": any(r["status"] == "warn" for r in report["checks"])}
    return row, {"report": REPORT_NAME, "status": report["status"], "technical_pass": report["technical_pass"]}
