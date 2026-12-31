"""One-shot motion ledger exchange. The two engines never import each other."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from ..io import atomic_json, read_json, sha256
from ..validate import require
from .ledger import new_folder, provenance
from .recast import run


def _inputs(ledger, track):
    ledger_file = ledger / "video_ledger.json"
    table = read_json(ledger_file, finite_floats=True)
    source = table["source_provenance"]
    provenance(source["category"], source["creator_signature"])
    require(
        table["schema_version"] == "orpheus-video-ledger/0.1" and table["accepted"] is False,
        "入力の演出台帳の形式が一致しません",
    )
    anchors = sha256(ledger / "key_anchors.npz")
    require(anchors == table["anchors_sha256"], "キメの配列が変わりました")
    if "cameras_sha256" in table:
        require(sha256(ledger / "cameras.json") == table["cameras_sha256"], "カメラが変わりました")
    points = read_json(track, finite_floats=True)
    require(
        isinstance(points, dict) and points.get("schema_version") == "terpsichore-sway-track/1.0"
        and points.get("source_sha256") == source["source_sha256"],
        "観測点と台帳が同じ映像に属していません",
    )
    shot = points["shot_id"]
    require(type(shot) is int and 1 <= shot <= len(table["shots"]), "カット番号が不正です")
    selected = table["shots"][shot - 1]
    first, last = selected["frame_range"]
    require(type(source["fps"]) in (int, float), "動画のフレームレートが不正です")
    rate = Fraction(str(source["fps"])).limit_denominator(100_000)
    require(selected["shot_id"] == shot and 1 <= rate <= 240, "カットと動画の時刻情報が一致しません")
    identifiers = dict(
        source_sha256=source["source_sha256"], ledger_sha256=sha256(ledger_file),
        track_sha256=sha256(track), anchors_sha256=anchors, shot_id=shot,
    )
    return identifiers, dict(
        fps=[rate.numerator, rate.denominator], frame_range=[first, last],
        frames=round((last - first + 1) * 240 / rate),
    )


def _outputs(folder, names):
    require(
        not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(names)
        and all((folder / name).is_file() and not (folder / name).is_symlink() for name in names),
        "ツールの出力に不足または想定外のファイルがあります",
    )
    return {name: sha256(folder / name) for name in names}


def _solve(binary, plan, dest, jobs):
    before = sha256(plan)
    reply = run(binary, "score", plan, dest, "--jobs", str(jobs), score_diagnostics=True)
    files = _outputs(dest, ("score.json", "preview.npz", "report.json"))
    report_digest = files.pop("report.json")
    report = read_json(dest / "report.json", finite_floats=True)
    require(
        report["schema_version"] == "daedalus-sway-score-report/1.0"
        and report["accepted"] is False
        and report["technical_pass"] is reply["technical_pass"] is reply["ok"]
        and report["technical_pass"] is (not report["failures"])
        and report["contacts_tested"] is False
        and report["input_sha256"] == before == sha256(plan)
        and files == report["files"],
        "譜面の入力または再生記録の照合に失敗しました",
    )
    return report, report_digest


def _wins(check):
    if check["count"] == 0:
        return False
    return 0 <= check["rmse_mm"] < min(check["linear_rmse_mm"], check["pchip_rmse_mm"])


def compile_score(ledger, track, out, *, terpsichore, daedalus, jobs):
    """Leave the reviewed source, editorial cuts and all pose anchors untouched."""
    ledger, track = Path(ledger).resolve(), Path(track).resolve()
    require(type(jobs) is int and 1 <= jobs <= 8, "--jobs は 1〜8 で指定してください")
    expected, interval = _inputs(ledger, track)
    with new_folder(out) as root:
        conversion = run(terpsichore, "sway", ledger, track, root / "input")
        plan = root / "input" / "plan.json"
        require(
            all(conversion[key] == value for key, value in (expected | interval).items())
            and _outputs(plan.parent, ("plan.json",))["plan.json"] == conversion["plan_sha256"],
            "追跡点の変換記録が一致しません",
        )
        fit, report_digest = _solve(daedalus, plan, root / "fit", jobs)
        require(
            fit["mode"] == "fit" and fit["frames"] == interval["frames"]
            and fit["check"]["beats_both"] is _wins(fit["check"]),
            "観測点または補間の比較値が一致しません",
        )
        with TemporaryDirectory(dir=root) as temp:
            replay, _ = _solve(daedalus, root / "fit" / "score.json", Path(temp) / "copy", 1)
            require(
                replay["mode"] == "replay" and replay["files"] == fit["files"]
                and replay["technical_pass"] is fit["technical_pass"]
                and all(replay[key] == fit[key] for key in ("frames", "pins", "max_penetration_mm", "failures")),
                "係数から再計算した譜面と軌道が一致しません",
            )
        sealed = {**fit["files"], "report.json": report_digest}
        require(
            _inputs(ledger, track) == (expected, interval)
            and _outputs(plan.parent, ("plan.json",))["plan.json"] == fit["input_sha256"]
            and _outputs(root / "fit", sealed) == sealed,
            "処理中に入力または検算結果が変わりました",
        )
        summary = dict(
            accepted=False, technical_pass=fit["technical_pass"], replay_verified=True,
            shot_id=expected["shot_id"], terms=fit["terms"], check=fit["check"],
            future_check=fit["future_check"], pins=fit["pins"], failures=fit["failures"],
            wall_tested=fit["wall_tested"], max_penetration_mm=fit["max_penetration_mm"], contacts_tested=False,
            recommendation="review_candidate" if fit["technical_pass"] and fit["check"]["beats_both"] else "keep_source",
        )
        record = dict(
            schema_version="orpheus-sway-ledger/1.0", **summary,
            provenance=expected, **interval,
            files={"input/plan.json": fit["input_sha256"], **{f"fit/{k}": v for k, v in sealed.items()}},
        )
        atomic_json(root / "score_ledger.json", record)
    return dict(summary, ledger=str(Path(out) / "score_ledger.json"), score=str(Path(out) / "fit" / "score.json"))
