"""Make a local viewing copy of a draft, keeping the original review files intact."""
import shutil
from pathlib import Path

from ..creation import project_build
from ..io import atomic_json, read_json, sha256
from ..validate import require
from .draft_files import EVIDENCE, LYRIC_SHEET, REPORT, SHEET, VIDEO


def _source(work, name):
    # Resolve only fixed local names. Never follow paths supplied by evidence.
    path = work / name
    require(not path.is_symlink() and path.is_file(), f"下書きの通常ファイルが必要です: {path}")
    return path


def _check(path, digest):
    require(sha256(path) == digest, f"書き出し時の記録と一致しません: {path.name}")


def _destination(out, staged=None):
    if not out.exists():
        return
    require(out.is_dir(), f"出力先はフォルダーにしてください: {out}")
    require(all(path == staged for path in out.iterdir()),
            f"コピー先が使用中か、ファイルが残っています。空のフォルダーを指定してください: {out}")


def copy_draft(work, out, *, notes=()):
    """Check the footage and review artifacts against local records, without another encode or decode."""
    work = Path(work).resolve()
    require(not Path(out).is_symlink(), "コピー先にリンクは使えません")
    out = Path(out).resolve()
    require(not out.is_relative_to(work) and not work.is_relative_to(out),
            "作業用とコピー先は重ならないフォルダーを指定してください")
    require(isinstance(notes, (list, tuple)) and all(isinstance(n, str) and n.strip() for n in notes),
            "--note に確認メモを指定してください")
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
    # Only new files are allowed here. Exclusive installation prevents overwrites
    # without creating, moving or unlinking a project lock in the viewing folder.
    with project_build(out) as staged:
        for name, field in ((REPORT, "report_sha256"), (VIDEO, "video_sha256")):
            shutil.copyfile(_source(work, name), staged / name)
            _check(staged / name, data.get(field))
        report = read_json(staged / REPORT)
        require(isinstance(report, dict) and set(report) == {"tools", "skipped", "notes"}
                and all(isinstance(v, list) and all(isinstance(s, str) for s in v) for v in report.values()),
                "下書きの報告書を確認してください")
        if notes:
            report["notes"].extend(f"確認メモ（作業者） {n.strip()}" for n in notes)
            atomic_json(staged / REPORT, report)
        _check(_source(work, EVIDENCE), identity)
        _destination(out, staged)
        require({p.name for p in staged.iterdir()} == {VIDEO, REPORT}, "コピー対象が変わりました")
    return {"video": str(out / VIDEO), "video_sha256": data["video_sha256"], "report": str(out / REPORT),
            "notes_added": len(notes), "matched_review_files": "review" in data, "human_review": "pending"}
