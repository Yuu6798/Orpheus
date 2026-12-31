"""描画前の数値報告を JSON だけで検査する。入力に書かれたパスを開いたり描画したりしない。"""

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
# 報告が inputs に記録する入力。1 つずつ渡すものと、take のフォルダーで渡すもの（開くのは、この決まった名前だけ）。
FILES = ("poses", "keys", "cloth", "surface_plan", "camera", "beats")
TAKE = {"take": "manifest.json", "skeleton": "skeleton.json", "spec": "source/spec.json", "rig": "recast.json", "model": "model.npz"}
SEALED = {"anchors"}       # 予定キーのファイルが SHA-256 を持ち、中割りを描く側が照合する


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


def _uncompared(key, how):
    """記録はあるのに、今のファイルが渡されなかった入力。古いかどうか分からないので、合格に数えない。"""
    return {"check": key + "_sha256", "status": "not_run", "summary": f"{key} が今のファイルと同じかを見ていません（{how}）"}


def _compared(inputs, files, take):
    """報告が記録した入力ごとに、今のファイルと同じかを 1 行ずつ出す。"""
    rows = []
    for key in FILES:
        if files.get(key) is not None:
            rows.append(_freshness(inputs, key, Path(files[key])))
        elif inputs.get(key) is not None:
            rows.append(_uncompared(key, f"--{key.replace('_', '-')} で渡してください"))
    members = [key for key in TAKE if inputs.get(key) is not None]
    if take is not None:
        folder = Path(take)
        if not (folder / "manifest.json").is_file() and (folder / "take" / "manifest.json").is_file():
            folder /= "take"
        rows += [_freshness(inputs, key, folder / TAKE[key]) for key in members or ["take"]]
    elif members:
        rows.append(_uncompared("take", "--take でフォルダーを渡してください"))
    known = {*FILES, *TAKE, *SEALED}
    return rows + [_uncompared(key, "照合する指定がまだありません") for key in sorted(set(inputs) - known) if inputs[key] is not None]


def _status(rows, fail_on_warn=False):
    states = {r["status"] for r in rows}
    if "fail" in states or (fail_on_warn and "warn" in states):
        return "fail"
    if UNFINISHED & states:
        return "incomplete"
    return "pass_with_warnings" if "warn" in states else "pass"


def measure(report, poses=None, keys=None, *, cloth=None, surface_plan=None, camera=None, beats=None, take=None,
            fail_on_warn=False):
    source = Path(report)
    data, digest = _read(source)
    rows, plan = _checks(data), _plan(data)
    # An inconsistent summary must never turn a failed or missing measurement into a pass.
    state = _status(rows)
    risk = next(r for r in rows if r["check"] == "interpolation_risk")
    if plan["unkeyed_risk_frames"] and risk["status"] not in ("warn", "fail"):
        rows.append({"check": "key_plan", "status": "fail", "summary": "直接描画の漏れが中割りの検査結果に反映されていません"})
    if data["status"] != state or data["technical_pass"] != (state != "fail"):
        rows.append({"check": "report_status", "status": "fail", "summary": "検査行の結果と報告の集計が一致しません"})
    rows += _compared(data["inputs"], {"poses": poses, "keys": keys, "cloth": cloth, "surface_plan": surface_plan,
                                       "camera": camera, "beats": beats}, take)
    status = _status(rows, fail_on_warn)
    return {"schema_version": SCHEMA, "accepted": False, "technical_pass": status != "fail", "images_opened": 0,
            "source": {"name": source.name, "sha256": digest}, "status": status, "checks": rows, "key_plan": plan,
            "fail_on_warn": fail_on_warn}


def run(report, out=None, poses=None, keys=None, *, cloth=None, surface_plan=None, camera=None, beats=None, take=None,
        fail_on_warn=False):
    source = Path(report)
    out = Path(out) if out else source.with_name(source.stem + "_gate_report")
    target = out / REPORT_NAME
    if any(target.resolve() == Path(p).resolve() for p in (source, poses, keys, cloth, surface_plan, camera, beats) if p is not None):
        raise PipelineError("preflight_report.json を入力と別の場所に書いてください")
    result = measure(source, poses, keys, cloth=cloth, surface_plan=surface_plan, camera=camera, beats=beats, take=take,
                     fail_on_warn=fail_on_warn)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(target, result)
    return result, out


def summary(report, out):
    return {"status": report["status"], "accepted": False, "report": str(out / REPORT_NAME),
            "checks": [{k: r[k] for k in ("check", "status", "summary")} for r in report["checks"]]}


def configured(value, base, out):
    """gate.json の preflight 内だけでパスを解決する。外側の poses はつなぎ目の別形式。"""
    if isinstance(value, str):
        value = {"report": value}
    if (not isinstance(value, dict) or "report" not in value or set(value) - {"report", "take", *FILES}
            or any(not isinstance(v, str) or not v.strip() for v in value.values())):
        raise PipelineError(f"preflight は報告のパスか、report と、照合する入力（take・{'・'.join(FILES)}）のパスを持つ辞書にしてください")
    paths = {k: base / v for k, v in value.items()}
    report, _ = run(out=out, **paths)
    status = {"fail": "fail", "incomplete": "skip", "pass_with_warnings": "warn", "pass": "pass"}[report["status"]]
    problems = [{"text": r["check"], "detail": r["summary"]} for r in report["checks"]
                if r["status"] not in ("pass", "info")]
    row = {"check": coverage.KEYS["preflight"][0], "status": status,
           "summary": f"描画前の検査 {report['status']}（詳細は {REPORT_NAME}）", "problems": problems,
           "has_warnings": any(r["status"] == "warn" for r in report["checks"])}
    return row, {"report": REPORT_NAME, "status": report["status"]}
