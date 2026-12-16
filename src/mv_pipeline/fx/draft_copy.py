"""Make a local viewing copy of a draft, keeping the original review files intact."""
import shutil
from contextlib import contextmanager
from pathlib import Path

from ..creation import project_build
from ..io import PipelineError, atomic_json, read_json, sha256
from ..validate import require
from .draft_files import CUT_SHEET, EVIDENCE, LYRIC_SHEET, REPORT, SHEET, VIDEO


def _source(work, name):
    # Resolve only fixed local names. Never follow paths supplied by evidence.
    path = work / name
    require(not path.is_symlink() and path.is_file(), f"下書きの通常ファイルが必要です: {path}")
    return path


def _check(path, digest):
    require(sha256(path) == digest, f"書き出し時の記録と一致しません: {path.name}")


def _destination(out, *allowed):
    if not out.exists():
        return
    require(out.is_dir(), f"出力先はフォルダーにしてください: {out}")
    require(all(path in allowed for path in out.iterdir()),
            f"コピー先が使用中か、ファイルが残っています。空のフォルダーを指定してください: {out}")


@contextmanager
def _copy_folder(out):
    # Elect one writer before making a stage. Otherwise two simultaneously
    # created stages can each make the other's empty-folder check fail.
    out.mkdir(parents=True, exist_ok=True)
    reserved = out / ".draft-copy"
    try:
        reserved.mkdir()
    except FileExistsError:
        raise PipelineError("コピー先は使用中です。空のフォルダーを指定してください") from None
    try:
        with project_build(out) as staged:
            yield staged
            _destination(out, reserved, staged)
            require({p.name for p in staged.iterdir()} == {VIDEO, REPORT}, "コピー対象が変わりました")
    finally:
        reserved.rmdir()


def _annotations(items, flag):
    require(isinstance(items, (list, tuple)) and all(isinstance(s, str) and s.strip() for s in items),
            f"{flag} には空でない文字列を指定してください")


def _receipt(out, video_hash, report_hash, report):
    """Verify the two installed files, including any notes added to the report."""
    _check(_source(out, VIDEO), video_hash)
    _check(_source(out, REPORT), report_hash)
    require(read_json(_source(out, REPORT)) == report, "コピー先の報告書の内容が一致しません")
    require({p.name for p in out.iterdir()} == {VIDEO, REPORT}, "コピー先のファイルが変わりました")
    return {"matched_output_files": [VIDEO, REPORT], "report_sha256": report_hash,
            "report_counts": {key: len(report[key]) for key in ("tools", "skipped", "notes")}}


def copy_draft(work, out, *, notes=(), tools=(), skipped=(), receipt=False):
    """Check local records and optionally recheck the installed copy without decoding."""
    work = Path(work).resolve()
    require(not Path(out).is_symlink(), "コピー先にリンクは使えません")
    out = Path(out).resolve()
    require(not out.is_relative_to(work) and not work.is_relative_to(out),
            "作業用とコピー先は重ならないフォルダーを指定してください")
    _annotations(notes, "確認メモ --note")
    _annotations(tools, "--tool")
    _annotations(skipped, "--skipped")
    _destination(out)
    evidence = _source(work, EVIDENCE)
    identity = sha256(evidence)
    data = read_json(evidence)
    require(isinstance(data, dict) and data.get("schema_version") == "orpheus-fx-draft/0.1"
            and data.get("technical_pass") is True and isinstance(data.get("verification"), dict)
            and data["verification"].get("pass") is True,
            "技術検査に通過した下書きの記録が必要です")
    _check(_source(work, SHEET), data.get("sheet_sha256"))
    if "review" in data:
        require(isinstance(data["review"], dict), "試写の記録を確認してください")
        _check(_source(work, LYRIC_SHEET), data["review"].get("lyrics_sha256"))
    review = data.get("review", {})
    if ("cut_sheet" in review or "cuts_sha256" in review or "cut_samples" in review
            or (work / CUT_SHEET).exists() or (work / CUT_SHEET).is_symlink()):
        require(review.get("cut_sheet") == CUT_SHEET, "切り替えの一覧と試写の記録を確認してください")
        _check(_source(work, CUT_SHEET), review.get("cuts_sha256"))
    # Only new files are allowed here. Exclusive installation prevents overwrites
    # without creating, moving or unlinking a project lock in the viewing folder.
    with _copy_folder(out) as staged:
        for name, field in ((REPORT, "report_sha256"), (VIDEO, "video_sha256")):
            shutil.copyfile(_source(work, name), staged / name)
            _check(staged / name, data.get(field))
        report = read_json(staged / REPORT)
        require(isinstance(report, dict) and set(report) == {"tools", "skipped", "notes"}
                and all(isinstance(v, list) and all(isinstance(s, str) for s in v) for v in report.values()),
                "下書きの報告書を確認してください")
        if receipt or tools or skipped or notes:
            if receipt:
                report["tools"].append("Orpheus mv fx draft-copy")
            report["tools"].extend(f"作業者申告 {name.strip()}" for name in tools)
            report["skipped"].extend(f"未実施（作業者） {s.strip()}" for s in skipped)
            report["notes"].extend(f"確認メモ（作業者） {n.strip()}" for n in notes)
            atomic_json(staged / REPORT, report)
        report_hash = sha256(staged / REPORT) if receipt else None
        _check(_source(work, EVIDENCE), identity)
    if receipt:
        # External changes after installation may be someone else's files.
        # Fail the check without deleting or rolling back those files.
        try:
            checked = _receipt(out, data["video_sha256"], report_hash, report)
        except (OSError, ValueError, PipelineError) as exc:
            raise PipelineError(f"コピー先の照合に失敗しました。ファイルを確認してください: {exc}") from exc
        return {**checked, "video_sha256": data["video_sha256"], "notes_added": len(notes),
                "matched_review_files": "review" in data, "human_review": "pending"}
    return {"video": str(out / VIDEO), "video_sha256": data["video_sha256"], "report": str(out / REPORT),
            "notes_added": len(notes), "matched_review_files": "review" in data, "human_review": "pending"}
