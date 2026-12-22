"""Atomic files, hashes, and strictly project-relative paths."""
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Collection
from pathlib import Path, PurePosixPath

from orpheus_catalog.resources import ROOT as REPO

from . import process
from .live_log import LiveLog


class PipelineError(Exception):
    pass


def require_renderer():
    """Remotion entry points belong to the source checkout and its Node environment."""
    if not (REPO / "renderer" / "render.mjs").is_file():
        raise input_error(
            "Remotion にはソース一式と Node.js が必要です。リポジトリのルートで "
            "pnpm install --frozen-lockfile を実行し、uv run mv から操作してください。"
            "Python 配布版では mv fx を利用できます。",
            id="renderer", kind="dependency", status="missing", code="DEPENDENCY_ERROR",
            allow_resume=False)


class RecoveryError(PipelineError):
    """A producer's known input/runtime fault; never inferred from error text."""
    def __init__(self, message, *, inputs=(), actions=(), code="PIPELINE_ERROR",
                 allow_resume=True, retryable=True, details=None):
        super().__init__(message)
        self.recovery_inputs = list(inputs)
        self.recovery_actions = list(actions)
        self.recovery_code = code
        self.allow_resume = allow_resume
        self.recovery_retryable = retryable
        self.recovery_details = details or {}


class JsonReadError(RecoveryError):
    """Malformed JSON content; cache readers may explicitly rebuild it."""
    def __init__(self, message, *, path, evidence=None):
        from .recovery import requirement
        super().__init__(message, code="INVALID_JSON", inputs=[
            requirement("input", "json", "invalid", message, path=path, evidence=evidence)])


def input_error(message, *, id="input", kind="file", status="invalid", path=None,
                field=None, evidence=None, code="INVALID_INPUT", allow_resume=True):
    from .recovery import requirement
    return RecoveryError(message, code=code, allow_resume=allow_resume,
        inputs=[requirement(id, kind, status, message, path=path, field=field, evidence=evidence)])


def schema_error(message, errors, *, path=None):
    from .recovery import schema_requirements
    return RecoveryError(message, code="SCHEMA_ERROR", inputs=schema_requirements(errors, path=path))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path, *, finite_floats=False):
    path = Path(path)

    def invalid(value):
        raise JsonReadError(f"{path.name} の数値 {value[:40]} を有限の値に直してください。", path=path)

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            invalid(value)
        return parsed

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise JsonReadError(f"{path.name} を UTF-8 で読み込めません。文字コードを確認してください。",
                            path=path, evidence={"encoding": error.encoding}) from error
    try:
        # Project journals must round-trip through atomic_json. Other readers
        # can use their own field-specific diagnostics for out-of-range floats.
        return json.loads(text, parse_constant=invalid, parse_float=number if finite_floats else None)
    except json.JSONDecodeError as error:
        message = f"{path.name} の JSON の書き方を確認してください（{error.lineno} 行 {error.colno} 列、{error.msg}）。"
        raise JsonReadError(message, path=path, evidence={"line": error.lineno, "column": error.colno}) from error
    except RecursionError as error:
        raise JsonReadError(f"{path.name} の JSON の入れ子が深すぎます。構造を確認してください。", path=path) from error
    except ValueError as error:
        # int() may reject a valid integer token that exceeds Python's digit limit.
        raise JsonReadError(f"{path.name} の数値を読み込めません。桁数を確認してください。", path=path) from error


def read_json_file(path, missing, invalid):
    """spec・計画・設定の JSON のファイルを読む（read_json）。ファイルが無ければ文言 missing、JSON として読めなければ
    「invalid: 読めなかった理由」の PipelineError。文言は呼ぶ側が渡す。"""
    path = Path(path)
    if not path.is_file():
        raise input_error(missing, status="missing", path=path, kind="json", code="FILE_NOT_FOUND")
    try:
        return read_json(path)
    except RecoveryError as error:
        raise RecoveryError(f"{invalid}: {error}", inputs=error.recovery_inputs,
                            code=error.recovery_code, details=error.recovery_details) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise PipelineError(f"{invalid}: {error}") from error


def schema_lines(errors, message=None):
    """jsonschema の誤り（並べたもの）の先頭 8 つを「  場所: 文言」の行にする。場所は道を . でつないだもの（無ければ (top)）、
    文言は誤りの message の先頭 200 字（message を渡せば message(誤り)）。"""
    return [f"  {'.'.join(str(p) for p in e.absolute_path) or '(top)'}: {e.message[:200] if message is None else message(e)}"
            for e in errors[:8]]


def spec_version(raw: object, versions: Collection[str], label: str, *, path=None) -> str:
    """受け付ける版を実際の読み込み先と揃え、値が配列や辞書でも修正する欄を返す。"""
    if not isinstance(raw, dict):
        raise input_error(f"{label}の設定全体を JSON オブジェクトで指定してください。",
                          kind="json", path=path, field="", code="SCHEMA_ERROR")
    version = raw.get("schema_version")
    if not isinstance(version, str) or version not in versions:
        choices = list(versions)
        options = "、".join(repr(v) for v in choices)
        if len(choices) > 1:
            options += " のいずれか"
        raise input_error(
            f"{label}の schema_version には {options} を指定してください。",
            kind="json", path=path, field="/schema_version",
            status="missing" if version is None else "invalid",
            code="SCHEMA_ERROR", evidence={"choices": choices},
        )
    return version


def spec_error(label: str, detail: str, errors, *, path=None, message=None) -> RecoveryError:
    """最初の修正箇所を案内し、検証器の詳細と復旧用の JSON Pointer を残す。"""
    first = errors[0]
    location = [str(part) for part in first.absolute_path]
    if first.validator == "required" and isinstance(first.instance, dict):
        missing = next((key for key in first.validator_value if key not in first.instance), None)
        if missing is not None:
            location.append(missing)
    where = ".".join(location) or "設定全体"
    action = "を追加してください" if first.validator == "required" else "を確認してください"
    lines = schema_lines(errors, message)
    if len(errors) > len(lines):
        lines.append(f"  残り {len(errors) - len(lines)} 件")
    # Retain the original diagnostic heading and validator output for tools that read the log.
    return schema_error(f"{label}の {where} {action}。\n{detail} is invalid:\n" + "\n".join(lines),
                        errors, path=path)


def replace_file(source, target):
    """os.replace。Windows では、相手が読んでいる一瞬（mv status・ウイルス検査など）だけ断られるので、短く待ってやり直す。"""
    attempts = 20 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            return os.replace(source, target)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}   # 見るための画像（mv sheet・mv fx guides）の拡張子 → Pillow の形式
JPEG_QUALITY = 90
JPEG_MAX_SIDE = 65535                                                # JPEG の規格の上限


def image_format(path, option="--out"):
    """拡張子から形式（"PNG" か "JPEG"）を決める。大文字小文字は見ない。ほかの拡張子は、中身と食い違う名前で書かないよう止める。"""
    suffix = Path(path).suffix.lower()
    if suffix not in IMAGE_FORMATS:
        raise PipelineError(f"{option} の拡張子は {' / '.join(IMAGE_FORMATS)} にしてください: {Path(path).name}")
    return IMAGE_FORMATS[suffix]


def atomic_image(path, image, option="--out"):
    """uint8 の画像（H×W×3 か H×W）を、拡張子で決めた形式（image_format。JPEG は品質 90）で一時名に書いて置き換える。形式を返す。

    一時名は <名前>.tmp（mkstemp と違い、ふつうの権限のファイルになる。`mv sheet` の以前の書き方と同じ）。"""
    from PIL import Image
    path = Path(path)
    kind = image_format(path, option)
    height, width = image.shape[:2]
    if kind == "JPEG" and max(width, height) > JPEG_MAX_SIDE:
        raise PipelineError(f"JPEG は 1 辺 {JPEG_MAX_SIDE} 画素までです（{width}x{height}）。.png で書くか、画像を小さくしてください: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as stream:
            Image.fromarray(image).save(stream, format=kind, **({"quality": JPEG_QUALITY} if kind == "JPEG" else {}))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return kind


def safe_path(root, value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise PipelineError(f"プロジェクト内の相対パスを / 区切りで指定してください（指定値 {value!r}）")
    rel = PurePosixPath(value)
    if rel.is_absolute() or ".." in rel.parts:
        raise PipelineError(f"プロジェクトの中にあるファイルかフォルダーを指定してください（指定値 {value!r}）")
    root = Path(root).resolve()
    result = (root / value).resolve()
    if not result.is_relative_to(root) or result == root:
        raise PipelineError(f"プロジェクトの中にあるファイルかフォルダーを指定してください（指定値 {value!r}）")
    return result


def same_file(path):
    """同じファイルかを比べるための形（絶対パスにして、Windows では大文字と小文字をそろえる）。出力が入力と同じファイルに
    ならないかの確かめに使う（audio・deliver・subtitles・fx の clips・masks・points）。絵は変えない。"""
    return os.path.normcase(str(Path(path).resolve()))


def _render_error_summary(stderr):
    """Keep the renderer's cause visible before the truncated stderr tail."""
    def short(value):
        return value.strip().splitlines()[0][:300] if isinstance(value, str) and value.strip() else ""

    prefix = "[orpheus-render-error] "
    for line in stderr.splitlines():
        if not line.startswith(prefix):
            continue
        try:
            record = json.loads(line[len(prefix):])
        except (ValueError, RecursionError):
            continue
        if not isinstance(record, dict):
            continue
        error = record.get("error")
        if not isinstance(error, (dict, str)):
            continue
        causes, no_space = [], ""
        while isinstance(error, (dict, str)):
            if isinstance(error, str):
                error = {"message": error}
            detail = ": ".join(filter(None, (short(error.get("code"))[:80], short(error.get("message")))))
            detail = detail or short(error.get("name"))
            if detail:
                causes.append(detail)
            # Remotion can wrap ENOSPC in a multiline message without .code/.cause.
            for text in (error.get("message"), error.get("stack")):
                if not isinstance(text, str):
                    continue
                for cause_line in text.splitlines():
                    match = re.search(r"\bENOSPC\b", cause_line)
                    if match:
                        no_space = cause_line[max(0, match.start() - 80):match.end() + 300].strip()
                        break
            if error.get("code") == "ENOSPC" and not no_space:
                no_space = detail
            error = error.get("cause")
        # Bound the CLI summary while retaining the innermost cause. The log is complete.
        details = causes if len(causes) <= 4 else causes[:1] + causes[-3:]
        if no_space and no_space not in details:
            details.insert(0, no_space)
        phase = short(record.get("phase"))[:80] or "unknown"
        return f"render {phase}: " + " <- ".join(details or ["unknown error"])
    return ""


def run_captured(args, *, binary=False, default_timeout=process.DEFAULT_TIMEOUT):
    """FFmpeg の情報照会は終了コードが 0 以外でも stderr に情報を返す。"""
    limit = process.seconds(default=default_timeout)
    result, expired = process.capture([str(a) for a in args], None, None, limit, binary=binary)
    if expired:
        raise process_timeout(args, limit, result.returncode)
    return result


def process_timeout(args, limit, returncode, *, cwd=None, log=None, log_error=None, adapter=None):
    from .recovery import absolute, action
    evidence = {"executable": Path(args[0]).name, "cwd": absolute(cwd or Path.cwd()),
                "timeout_s": limit, "process_ended": returncode is not None}
    if log and not log_error:
        evidence["log"] = absolute(log)
    if adapter:
        message = f"{adapter}が {limit:g} 秒で終わりませんでした。"
        if "log" in evidence:
            message += f"ログを確認してください。{evidence['log']}"
    else:
        message = f"{Path(args[0]).name} が制限時間（{limit:g} 秒）を超えたため、処理を中断しました。"
    if returncode is None:
        message += "外部プログラムの終了は確認できていません。"
    if log_error:
        message += "\n" + log_error
    return RecoveryError(message, code="PROCESS_TIMEOUT", allow_resume=False, retryable=None, details=evidence,
                        actions=[action("inspect_process", "manual",
                            "ログと出力を確認し、必要なら環境変数 ORPHEUS_PROCESS_TIMEOUT_S を調整してください。アダプターの timeout_s があればそちらが優先です。")])


def run(args, log=None, cwd=None, *, timeout=None, default_timeout=process.DEFAULT_TIMEOUT, extra_env=None):
    limit = process.seconds(timeout, default_timeout)
    # 出力は UTF-8 で読む。Windows の Python の子はパイプへ ANSI コードページ（cp932 など）で書くので、
    # 子の標準入出力を UTF-8 にそろえる（利用者が PYTHONIOENCODING を決めていればそれを使う）。
    env = {**os.environ, **(extra_env or {})}
    env.setdefault("PYTHONIOENCODING", "utf-8")
    live = LiveLog(log) if log else None
    try:
        result, expired = process.capture([str(a) for a in args], cwd, env, limit, log=live)
    except FileNotFoundError as error:
        from .recovery import absolute
        # filename can be an executable searched on PATH, or an absent cwd.
        # Keep the actual launch inputs; do not fabricate a cwd-relative binary.
        raise input_error(str(error), id="process_launch", kind="dependency", status="missing",
            code="DEPENDENCY_ERROR", evidence={"argv": [str(a) for a in args],
            "cwd": absolute(cwd or Path.cwd()), "filename": os.fsdecode(error.filename) if error.filename else None}) from error
    log_error = None
    if live:
        try:
            live.finish(result.stdout + result.stderr)
        except OSError as error:
            if not result.returncode and not expired:
                raise
            log_error = f"Could not write log {log}: {error}"
    if expired:
        raise process_timeout(args, limit, result.returncode, cwd=cwd, log=log, log_error=log_error)
    if result.returncode:
        from .recovery import absolute, action
        details = [_render_error_summary(result.stderr), result.stderr[-2500:], log_error]
        evidence = {"argv": [str(a) for a in args], "cwd": absolute(cwd or Path.cwd()),
                    "returncode": result.returncode}
        if log and not log_error:
            evidence["log"] = absolute(log)
        raise RecoveryError(f"{Path(args[0]).name} exited {result.returncode}: "
                            + "\n".join(detail for detail in details if detail),
                            code="PROCESS_FAILED", allow_resume=False, retryable=None,
                            details=evidence, actions=[action("inspect_process", "manual",
                            "終了コードと出力の詳細を確認し、原因を取り除いてからもう一度実行してください。")])
    return result.stdout
