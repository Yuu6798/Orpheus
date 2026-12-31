"""制作の途中で各道具が書いた記録を、同じ形で読む（mv workflow の証跡の共通の読み取り口）。

記録ごとに欄の名前は違っても、確かめることは同じ: 成功したか・何を入力にしたか（sha256）・何を出したか（sha256）・どの区間か。
読めない種類は理由を付けて断る。ここでは採否も出来も見ない。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import format_id
from ..io import PipelineError, read_json, safe_path, sha256
from ..validate import require

RECORD_FILES = ("manifest.json", "run_record.json", "draft.evidence.json", "compile.json", "run.json")     # フォルダーを渡されたとき
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm")
UNSUPPORTED = {
    "render": "1 ショットの版を見比べる描画（mv fx render）です。timeline にまとめて mv fx timeline render で描いてください",
    "compare": "比較用の並べた動画です。制作の工程には使えません",
    "legacy": "外部の描画をつないだ旧来の経路（mv fx legacy）です。設定の先の素材が記録に無いので照合できません。描いた動画を timeline の素材にしてください",
    "deliver-review": "閲覧用に縮めた動画の記録です。元の master の記録（deliver join）を渡してください",
    "deliver-split": "容量で分割した記録です。元の master の記録（deliver join）を渡してください",
    "fx-quick": "一式の記録です。中の timeline.json を対象に、描いた run の記録を渡してください",
    "story-draft": "下書きの素材の記録です。mv fx draft で描いた下書きの記録（draft.evidence.json）を渡してください",
}


@dataclass(frozen=True)
class Step:
    """1 つの記録。state は succeeded・review（人の確認待ち）・failed・running。"""
    kind: str
    record: Path
    state: str
    inputs: dict[str, str]                                   # 名前 → sha256
    outputs: dict[str, tuple[Path, str]]                     # 名前 → (今の場所, 記録の sha256)
    data: dict[str, Any] = field(repr=False)
    start: float = 0.0
    frames: int | None = None
    fps: float | None = None
    size: list[int] | None = None
    scale: float = 1.0
    notes: tuple[str, ...] = ()

    @property
    def video(self) -> tuple[Path, str] | None:
        """最後の動画。複数あれば最後に書いたもの。"""
        return next((item for item in reversed(list(self.outputs.values())) if item[0].suffix.lower() in VIDEO_SUFFIXES), None)


def digests(value, name="", skip=()) -> dict[str, str]:
    """入れ子の記録から、sha256 の欄を {場所: 値} で集める。"""
    found: dict[str, str] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in skip:
                found.update(digests(item, f"{name}.{key}" if name else key, skip))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.update(digests(item, f"{name}[{index}]", skip))
    elif isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef"):
        found[name] = value
    return found


def _object(value, label) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} が JSON オブジェクトではありません。記録を確かめてください。")
    return value


def _fx_run(path, data):
    kind = data.get("kind")
    if kind in UNSUPPORTED:
        raise PipelineError(f"{kind} の記録は制作の工程の確認に使えません。{UNSUPPORTED[kind]}（{path}）")
    interval, output = _object(data.get("interval"), "interval"), _object(data.get("output"), "output")
    variants = _object(data.get("variants"), "variants")
    outputs = {}
    for name, item in variants.items():
        require(item.get("technical_pass") is True, f"{name} が技術検査を通っていません（{path}）")
        outputs[name] = (safe_path(path.parent, item["path"]), item["sha256"])
    state = "succeeded" if data.get("status") == "succeeded" and data.get("technical_pass") is True else str(data.get("status"))
    return Step(kind, path, state, digests(data, skip=("variants", "engine", "libraries", "key", "run_id", "normalized_sha256", "grid")),
                outputs, data, interval["start"], interval["frames"], interval["fps"], output["size"], output["scale"],
                tuple(str(note) for note in data.get("warnings") or ()))


def _join(path, data, base):
    master = _object(data.get("master"), "master")
    inputs = digests({"segments": data.get("segments"), "audio": data.get("audio")})
    where = (base / master["path"]).resolve()
    return Step("deliver-join", path, "succeeded" if data.get("technical_pass") is True else "failed", inputs,
                {"master": (where, master["sha256"])}, data, 0.0, data["frames"], data["fps"])


def _model3d(path, data):
    outputs = {f"{step['id']}.{name}": ((path.parent / item["path"]).resolve(), item["sha256"])
               for step in data["steps"] for name, item in step["artifacts"].items()}
    inputs = {**digests({"recipe": data["recipe"], "inputs": data["inputs"]})}
    notes = [f"{step['id']}: {text}" for step in data["steps"] for text in step["unresolved"]]
    state = "review" if data["status"] == "needs_review" else data["status"]
    return Step("model3d-run", path, state, inputs, outputs, data, notes=(*notes, *data["warnings"]))


def _draft(path, data):
    # 記録の中の場所は書いたときの絶対パス。フォルダーごと移した後は、記録の隣の同じ名前を見る
    beside = {name: (path.parent / Path(data[name]).name, data[f"{name}_sha256"]) for name in ("report", "sheet", "video")}
    return Step("fx-draft", path, "succeeded" if data.get("technical_pass") is True else "failed",
                dict(data["inputs"]), beside, data, 0.0, data["frames"], data["fps"], list(data["size"]),
                notes=tuple(str(note) for note in data.get("warnings") or ()))


def _compile(path, data):
    outputs = {name: (safe_path(path.parent, name), digest) for name, digest in data["files"].items()}
    notes = tuple(str(note) for note in data.get("warnings") or ())
    return Step("story-compile", path, "succeeded", {"board": data["board"], "audio": data["audio_sha256"]},
                outputs, data, notes=(*notes, *(["仮の絵を使った書き出しです"] if data.get("provisional") else [])))


def _terpsichore(path, data):
    outputs = {name: (safe_path(path.parent, item["file"]), item["sha256"]) for name, item in data["outputs"].items()}
    top, bottom = data["fps"]
    return Step("terpsichore-run", path, "succeeded", dict(data["inputs"]), outputs, data, 0.0, data["frames"], top / bottom)


READERS = {"fx-run": _fx_run, "model3d-run": _model3d, "orpheus-fx-draft": _draft, "story-compile": _compile, "terpsichore-run": _terpsichore}


def read_step(path, base=None) -> Step:
    """記録のファイルか、記録を含むフォルダー。base は、記録の中の相対パスの起点（既定は今の作業フォルダー）。"""
    path = Path(path).resolve()
    if path.is_dir():
        found = [path / name for name in RECORD_FILES if (path / name).is_file()]
        require(len(found) == 1, f"フォルダーの中の記録を 1 つに決められません。記録の JSON を直接指定してください（{path}）")
        path = found[0]
    require(path.is_file(), f"記録が見つかりません（{path}）")
    data = _object(read_json(path), path.name)
    name = format_id.format_name(data)
    require(name is not None, f"形式の名前の無い JSON です。各道具が書いた記録を指定してください（{path}）")
    assert name is not None
    family = format_id.split(name)[0]
    try:
        if family == "deliver-join":
            return _join(path, data, Path(base or Path.cwd()))
        if family in READERS:
            return READERS[family](path, data)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise PipelineError(f"{name} の記録に必要な欄がないか、型が違います（{path}: {type(error).__name__} {error}）") from error
    reason = UNSUPPORTED.get(family, f"読める記録: {', '.join(sorted([*READERS, 'deliver-join']))}")
    raise PipelineError(f"{name} は工程の記録として使えません。{reason}（{path}）")


def verify_outputs(step: Step) -> None:
    """出力が記録したときのまま残っているか。"""
    require(bool(step.outputs), f"{step.kind} の記録に出力がありません（{step.record}）")
    for name, (path, digest) in step.outputs.items():
        require(path.is_file(), f"{step.kind} の出力 {name} が見つかりません（{path}）")
        require(sha256(path) == digest, f"{step.kind} の出力 {name} が、記録したときから変わっています（{path}）")


def links(steps: list[Step]) -> list[set[int]]:
    """それぞれの記録が、どの記録の出力を入力に使ったか（sha256 で照合。順番は問わない）。"""
    made: dict[str, set[int]] = {}
    for index, step in enumerate(steps):
        for _, digest in step.outputs.values():
            made.setdefault(digest, set()).add(index)
    return [set().union(*(made.get(digest, set()) for digest in step.inputs.values())) - {index} if step.inputs else set()
            for index, step in enumerate(steps)]


def ordered(steps: list[Step]) -> list[int]:
    """入力になる記録が先に来る順。輪になっていれば止める。"""
    left, result, uses = set(range(len(steps))), [], links(steps)
    while left:
        ready = sorted(index for index in left if not uses[index] & left)
        require(bool(ready), "記録どうしが互いの出力を入力にしています。同じ記録を 2 回渡していないか確かめてください。")
        result += ready
        left -= set(ready)
    return result
