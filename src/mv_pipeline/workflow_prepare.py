"""Prepare FX workflow settings from explicitly selected, content-bound records.

Only local JSON, hashes and image alpha are read. Rendering, gate, inspection,
confirmation and artwork acceptance are separate actions. Interrupted publication
and hand-edited generated files are protected by the small preparation journal.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path

from . import recovery
from .io import PipelineError, atomic_json, read_json, sha256

SCHEMA = "orpheus-workflow-prepare/0.1"
STATE_SCHEMA = "orpheus-workflow-prepare-state/0.1"
FILES = {"workflow.json", "fx-evidence.json", "gate.json", "gate-timeline.json"}
PATH_OPTIONS = ("target", "from_plan", "run", "overlay_run", "deliver", "fx_evidence", "gate_config", "audio",
                "lyrics_project", "lyric_timeline", "measured_lines", "confirmed", "props", "hints", "record_base",
                "faces", "overlay_layers")
OPTIONS = (*PATH_OPTIONS, "audio_start", "lyrics", "inspection")
_NO_DIGEST = object()
_OTHER_WORKFLOW = "この制作計画の保存場所は準備記録の対象外です。準備したフォルダー内の計画を指定してください。"


def _path(value, base=None):
    if value is None:
        return None
    return (Path(base or Path.cwd()) / value).resolve()


def _relative(path, base):
    try:
        return os.path.relpath(path, base).replace(os.sep, "/")
    except ValueError:
        return str(path)


def _object(path):
    value = read_json(path)
    if not isinstance(value, dict) or not value:
        raise PipelineError(f"空でない JSON オブジェクトが必要です。内容を確認してください（{path}）。")
    return value


def _argv(options, out):
    argv = recovery.cli_argv("workflow", "prepare")
    if options.get("target"):
        argv.append(str(options["target"]))
    argv.extend(["--out", str(out)])
    for key in OPTIONS:
        if key == "target" or options.get(key) is None:
            continue
        if key == "lyrics":
            argv.append("--lyrics" if options[key] else "--no-lyrics")
        else:
            argv.extend(["--" + key.replace("_", "-"), str(options[key])])
    return argv


def _state_options_problem(options):
    if any(key not in OPTIONS for key in options):
        return "準備記録に未対応のオプションがあります。"
    for key, value in options.items():
        if key in PATH_OPTIONS and (not isinstance(value, str) or not Path(value).is_absolute()):
            return "準備記録のファイルかフォルダーの指定が正しくありません。"
        if key == "lyrics" and not isinstance(value, bool):
            return "準備記録の歌詞の有無の指定が正しくありません。"
        if key == "inspection" and value not in {"required", "optional"}:
            return "準備記録の検品の指定が正しくありません。"
        if key == "audio_start" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            return "準備記録の音声の開始時刻が正しくありません。"
    return None


def _state_policy_problem(out, state, policy_only):
    if "local_policy" in state:
        policy = state["local_policy"]
        if not isinstance(policy, dict) or set(policy) != {"omissions"} or not isinstance(policy["omissions"], dict):
            return "準備記録に保存された工程の省略設定が正しくありません。"
        from .workflow import OMITTABLE
        if any(stage not in OMITTABLE or not isinstance(reason, str) or not reason.strip()
               for stage, reason in policy["omissions"].items()):
            return "準備記録に保存された工程の省略理由が正しくありません。"
        if "workflow.json" not in state["outputs"] or _object(out / "workflow.json").get("omissions", {}) != policy["omissions"]:
            return "準備記録とその記録から作成した制作計画で、工程の省略設定が一致しません。"
    if policy_only:
        from .workflow import _load
        if "workflow.json" not in state["outputs"] or _load(out / "workflow.json")[1].get("prepare_state") != "prepare-state.json":
            return "準備記録に対応する制作計画の省略設定を確認できません。"
    return None


def _state_problem(out, *, policy_only=False):
    """Validate the journal and outputs, or just its owned policy for fresh recovery."""
    state_path = out / "prepare-state.json"
    if not state_path.exists():
        if any((out / name).exists() for name in FILES):
            return "準備した設定と同じ名前のファイルがありますが、準備記録がありません。既存ファイルを保護するため、新しい保存先を指定してください。"
        return None
    try:
        state = _object(state_path)
        if (state.get("schema_version") != STATE_SCHEMA or state.get("phase") != "ready"
                or not isinstance(state.get("options"), dict) or not isinstance(state.get("outputs"), dict)
                or state.get("status") not in {"prepared", "partial", "blocked"}
                or not set(state["outputs"]) <= FILES):
            return "準備記録が不完全か、形式が正しくありません。"
        source = state.get("source_plan")
        if source is not None and (not isinstance(source, dict) or set(source) != {"path", "sha256"}
                or not isinstance(source.get("path"), str) or not Path(source["path"]).is_absolute()
                or source["path"] != state["options"].get("from_plan")
                or not isinstance(source.get("sha256"), str) or len(source["sha256"]) != 64):
            return "準備記録と元の制作計画との対応を確認できません。"
        if state["status"] == "prepared" and set(state["outputs"]) != FILES:
            return "準備記録に、作成した設定の一部が載っていません。"
        problem = _state_options_problem(state["options"]) or _state_policy_problem(out, state, policy_only)
        if problem:
            return problem
        for name, digest in state["outputs"].items():
            path = out / name
            if not isinstance(digest, str) or len(digest) != 64:
                return f"準備したファイルの照合用ハッシュが正しくありません（{path}）。"
            if not policy_only or name == "workflow.json":
                if not path.is_file() or sha256(path) != digest:
                    return f"準備したファイルが変更されたか、見つかりません（{path}）。"
        if not policy_only and any((out / name).exists() and name not in state["outputs"] for name in FILES):
            return "設定の準備後に、記録にないファイルが出力先に追加されました。"
    except (PipelineError, OSError, ValueError, TypeError, KeyError):
        return "準備記録を読み取れないか、内容を照合できません。"
    return None


def state_problem(plan_path):
    """Only plans carrying a prepare journal reference acquire this check."""
    plan_path = Path(plan_path).resolve()
    plan = _object(plan_path)
    if plan.get("prepare_state") != "prepare-state.json":
        return None
    if plan_path != plan_path.parent / "workflow.json":
        return _OTHER_WORKFLOW
    if not (plan_path.parent / "prepare-state.json").is_file():
        return "prepare-state.json が見つかりません。準備したファイル一式を確認してください。"
    return _state_problem(plan_path.parent)


def _usable_recorded_option(out, state, key, value):
    """Do not reimport a damaged generated file as an original record input."""
    if key not in PATH_OPTIONS or Path(value).parent != out or Path(value).name not in FILES:
        return True
    path = Path(value)
    try:
        return path.is_file() and state["outputs"].get(path.name) == sha256(path)
    except OSError:
        return False


def update_prepared_policy(plan_path, stage, reason):
    """Apply one explicit omit/restore operation to a valid owned preparation.

    The transaction changes only the plan's omissions and its recorded hash.
    Other generated hashes and the inherited source-plan binding stay unchanged.
    A failed plan or final journal write leaves in_progress, never a false ready.
    """
    from . import workflow
    from .io import RecoveryError
    path, plan, _ = workflow._load(plan_path)
    out, state_path = path.parent, path.parent / "prepare-state.json"

    def conflict(message):
        return RecoveryError(message, code="OUTPUT_CONFLICT", allow_resume=False, retryable=False,
            inputs=[recovery.requirement("prepare_outputs", "output", "blocked", message, path=path)])

    if path != out / "workflow.json" or plan.get("prepare_state") != "prepare-state.json":
        raise conflict(_OTHER_WORKFLOW)
    problem = state_problem(path)
    if problem:
        raise conflict(problem)
    state = _object(state_path)
    previous_digest = state["outputs"].get("workflow.json")
    if previous_digest is None or sha256(path) != previous_digest:
        raise conflict("省略設定を更新する前に制作計画が変わりました。変更内容を確認してください。")
    if stage not in workflow.OMITTABLE:
        raise PipelineError(f"工程 {stage} は省略対象に指定できません。対象の工程名を確認してください。")
    if reason is None:
        plan["omissions"].pop(stage, None)
    else:
        plan["omissions"][stage] = workflow._reason(reason)
    # Match atomic_json's serialization, and record only these intended bytes.
    # A concurrent edit after the write must not become an approved new hash.
    intended = (json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    intended_digest = hashlib.sha256(intended).hexdigest()
    state.update(phase="in_progress", pending_outputs=["workflow.json"],
                 local_policy={"omissions": copy.deepcopy(plan["omissions"])})
    atomic_json(state_path, state)
    if sha256(path) != previous_digest:
        raise conflict("省略設定を更新している間に制作計画が変わりました。変更内容を確認してください。")
    atomic_json(path, plan)
    if sha256(path) != intended_digest:
        raise conflict("保存した制作計画が指定した省略設定と一致しません。")
    state["outputs"]["workflow.json"] = intended_digest
    state["phase"] = "ready"
    state.pop("pending_outputs")
    atomic_json(state_path, state)
    return plan


def _new_output(out):
    index = 1
    candidate = out.with_name(out.name + "-recovered")
    while candidate.exists():
        index += 1
        candidate = out.with_name(out.name + f"-recovered-{index}")
    return candidate


def _protected(out, options, reason, *, policy_unknown=False):
    new = _new_output(out)
    req = recovery.requirement("prepare_outputs", "output", "blocked", reason, path=out)
    inputs = [req]
    if policy_unknown:
        inputs.append(recovery.requirement("workflow_policy", "workflow_plan", "unconfirmed",
            "現在の省略設定を確認できません。記録時のファイルに戻すか、確認済みの計画を選んで別の場所に準備し直してください。",
            path=out / "workflow.json"))
        action = recovery.action("select_policy", "manual", "新しい設定を用意する前に、省略する工程と理由を確認してください。")
    else:
        action = recovery.action("new_output", "command", "既存のファイルを残したまま、別のフォルダーに設定を準備します。",
                                 argv=_argv(options, new), cwd=Path.cwd())
    return {"schema_version": SCHEMA, "status": "blocked", "requirements_met": False, "accepted": False, "out": str(out),
            "plan": str(out / "workflow.json") if (out / "workflow.json").is_file() else None,
            "generated": [], "recovery": recovery.build(inputs, [action], target="workflow prepare", retryable=False)}


class Preparation:
    def __init__(self, options, out, *, local_policy=None):
        self.options, self.out = options, out
        self.local_policy = copy.deepcopy(local_policy)
        self.inputs = {}
        self.actions = []
        self.files = {}
        self.inherited_plan = None
        self.face_check_requested = False
        self.source_plan = None

    def issue(self, id, reason, *, status="missing", kind="file", path=None, evidence=None):
        self.inputs[id] = recovery.requirement(id, kind, status, reason, path=path, evidence=evidence)
        return None

    def attempt(self, id, path, fn):
        try:
            return fn()
        except FileNotFoundError as error:
            return self.issue(id, str(error), path=error.filename or path)
        except (PipelineError, OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as error:
            known = getattr(error, "recovery_inputs", ())
            if known:
                for index, item in enumerate(known):
                    key = id if index == 0 else f"{id}:{index}"
                    self.inputs[key] = {**item, "id": key}
                return None
            return self.issue(id, str(error), status="invalid", path=path)

    def checked_file(self, id, path, digest=_NO_DIGEST):
        if not path or not Path(path).is_file():
            self.issue(id, f"必要なファイルが見つかりません（{path or id}）。", path=path)
            return False
        if digest is not _NO_DIGEST and (not isinstance(digest, str) or len(digest) != 64 or sha256(path) != digest):
            self.issue(id, f"現在のファイルが選んだ記録と一致しません（{path}）。", status="stale", path=path,
                       evidence={"expected_sha256": digest, "actual_sha256": sha256(path)})
            return False
        return True

    def _inherit_from_plan(self):
        options = self.options
        from .workflow import _load
        def load_source():
            digest = sha256(options["from_plan"])
            loaded = _load(options["from_plan"])
            if sha256(options["from_plan"]) != digest:
                raise PipelineError("読み込み中に元の制作計画が変わりました。内容を確認してやり直してください。")
            return loaded, digest
        loaded = self.attempt("from_plan", options["from_plan"], load_source)
        if not loaded:
            return True
        (path, plan, target), digest = loaded
        if plan["purpose"] != "fx-timeline":
            self.issue("from_plan", "設定の自動準備には fx-timeline の計画を指定してください。", status="invalid", path=path)
            return False
        prepared_source = plan.get("prepare_state") == "prepare-state.json"
        if prepared_source:
            problem = (_OTHER_WORKFLOW if path != path.parent / "workflow.json"
                       else _state_problem(path.parent, policy_only=True))
            if problem:
                self.issue("from_plan", problem, status="invalid", path=path)
                return False
            source_state = _object(path.parent / "prepare-state.json")
            if source_state["outputs"].get("workflow.json") != digest:
                self.issue("from_plan", "設定を引き継ぐ間に元の制作計画が変わりました。内容を確認してやり直してください。", status="stale", path=path)
                return False
            # A prepared plan carries its policy; its journal carries the
            # chosen original records. Derived evidence/config files may
            # be exactly the damaged outputs this fresh attempt repairs.
            for key, value in source_state["options"].items():
                if key not in {"target", "from_plan", "lyrics", "inspection"} and _usable_recorded_option(path.parent, source_state, key, value):
                    options.setdefault(key, value)
        self.inherited_plan = copy.deepcopy(plan)
        self.source_plan = {"path": str(path), "sha256": digest}
        options.setdefault("target", str(target))
        for key in ("lyrics", "inspection"):
            if plan.get(key) is not None:
                options.setdefault(key, plan[key])
        if not prepared_source:
            evidence_value = plan.get("fx_evidence", "fx-evidence.json")
            evidence_path = _path(evidence_value, path.parent)
            if evidence_path.is_file() or evidence_value != "fx-evidence.json":
                options.setdefault("fx_evidence", str(evidence_path))
        return True

    def inherit(self):
        options = self.options
        if options.get("from_plan") and not self._inherit_from_plan():
            return
        if options.get("fx_evidence"):
            evidence_path = Path(options["fx_evidence"])
            evidence = self.attempt("fx_evidence", evidence_path, lambda: _object(evidence_path))
            if evidence:
                if evidence.get("schema_version") != "orpheus-fx-evidence/0.1":
                    self.issue("fx_evidence", "fx の工程記録が未対応の形式です。schema_version を確認してください。", status="invalid", path=evidence_path)
                else:
                    self.face_check_requested = "face_inputs" in evidence
                    fields = {"timeline_run": "run", "overlay_run": "overlay_run", "deliver": "deliver", "audio": "audio",
                              "gate_config": "gate_config", "lyrics_project": "lyrics_project", "record_base": "record_base"}
                    for field, key in fields.items():
                        if evidence.get(field):
                            options.setdefault(key, str(_path(evidence[field], evidence_path.parent)))
                    if "audio_start_s" in evidence:
                        options.setdefault("audio_start", evidence["audio_start_s"])
        options.setdefault("record_base", str(Path.cwd()))

    def timeline(self):
        from .fx import sequence_render, sequence_spec
        options = self.options
        if not options.get("target"):
            return self.issue("target", "元のタイムラインのパスを指定するか、--from-plan で制作計画を指定してください。", kind="argument")
        path = Path(options["target"])
        if not self.checked_file("target", path):
            return None
        timeline = self.attempt("target", path, lambda: sequence_spec.load_timeline(path))
        if timeline is None:
            return None
        size = [timeline.data["output"]["width"], timeline.data["output"]["height"]]
        record = sequence_render.timeline_record(timeline, size)
        shots = self.attempt("assets", path, lambda: sequence_render._shot_records(timeline))
        if shots is None:
            return None
        if timeline.data.get("audio"):
            options.setdefault("audio", str(timeline.resolve(timeline.data["audio"]["path"])))
            options.setdefault("audio_start", timeline.data["audio"]["offset_s"])
        return timeline, record, shots

    def run(self, id, kind, record):
        from .workflow_fx import _run
        value = self.options.get(id)
        if not value:
            return self.issue(id, f"原寸で描画に成功した {kind} の実行結果を --{id.replace('_', '-')} で指定してください。", kind="directory")
        folder = Path(value)
        interval = {**record["interval"], "fps": record["fps"]}
        if kind == "overlay":
            interval["duration"] = interval["frames"] / interval["fps"]
        return self.attempt(id, folder / "manifest.json", lambda: _run(folder, kind, record["size"], interval))

    def _verify_overlay_run(self, background, record):
        options = self.options
        result = self.run("overlay_run", "overlay", record)
        if result is None:
            return None
        overlay_manifest, final = result
        overlay_record = overlay_manifest.get("overlay")
        if not isinstance(overlay_record, dict) or not isinstance(overlay_record.get("base"), dict):
            return self.issue("overlay_run", "合成の記録に背景の情報がありません。", status="invalid", path=options["overlay_run"])
        source = overlay_record["base"]
        if source.get("kind") != "video" or source.get("size") != record["size"]:
            return self.issue("overlay_run", "合成の背景には原寸の背景動画を指定してください。", status="invalid", path=options["overlay_run"])
        if not self.checked_file("overlay_base", background, source.get("sha256")) or not self.checked_file(
                "overlay_base_source", _path(source.get("path"), options["record_base"]), source.get("sha256")):
            return None
        layers = overlay_record.get("layers", [])
        if not isinstance(layers, list) or not layers:
            return self.issue("overlay_layers", "合成の記録にレイヤーの情報がありません。", status="invalid", path=options["overlay_run"])
        for index, layer in enumerate(layers):
            if not isinstance(layer, dict) or not layer.get("path"):
                return self.issue("overlay_layers", "合成レイヤーの記録の形式が正しくありません。", status="invalid", path=options["overlay_run"])
            path = _path(layer["path"], options["record_base"])
            if layer.get("kind") in {"frames", "image"}:
                def verify_layer(path=path, layer=layer):
                    from .fx import overlay
                    current = overlay.select_frames(overlay.describe_layer(path, {**layer.get("options", {}), "image": layer["kind"] == "image"}), record["interval"]["frames"])
                    return {**current, "path": str(path)} == {**layer, "path": str(path)}
                if not self.attempt(f"overlay_layer_{index}", path, verify_layer):
                    self.issue(f"overlay_layer_{index}", "合成レイヤーの画素か設定が変わりました。", status="stale", path=path)
                    return None
            elif layer.get("kind") == "video":
                if not self.checked_file(f"overlay_layer_{index}", path, layer.get("sha256")):
                    return None
            else:
                return self.issue("overlay_layers", "合成レイヤーの種類が不明です。", status="invalid", path=path)
        sound = overlay_record.get("audio")
        if sound and not self.checked_file("overlay_audio", _path(sound.get("path"), options["record_base"]), sound.get("sha256")):
            return None
        return final, layers

    def rendered(self, timeline, record, shots):
        options = self.options
        result = self.run("run", "timeline", record)
        if result is None:
            return None
        manifest, background = result
        folder = Path(options["run"])
        if not self.checked_file("timeline_snapshot", folder / "fx_timeline.json", timeline.sha256):
            return None
        if manifest.get("timeline", {}).get("sha256") != timeline.sha256:
            return self.issue("run", "選んだ実行結果のタイムラインが異なります。", status="stale", path=folder)
        saved_record = self.attempt("run_timeline", folder / "timeline.json", lambda: _object(folder / "timeline.json"))
        if saved_record != record:
            return self.issue("run_timeline", "実行記録のタイムラインが現在選んでいる台本と異なります。", status="stale", path=folder / "timeline.json")
        if manifest.get("shots") != shots:
            return self.issue("assets", "現在のショットか元の素材が描画時と異なります。該当する実行結果を選び直してください。", status="stale", path=folder / "manifest.json")
        if manifest.get("hooks"):
            item = manifest["hooks"]
            if not self.checked_file("hooks", _path(item.get("path"), options["record_base"]), item.get("sha256")):
                return None
        if options.get("overlay_run"):
            return self._verify_overlay_run(background, record)
        if options.get("lyrics") is True:
            self.issue("overlay_run", "歌詞付きの場合は合成の実行結果を指定してください。", kind="directory")
            return None, []
        return background, []

    def delivered(self, final, record, timeline):
        from .deliver import SCHEMA as DELIVER_SCHEMA
        options = self.options
        if not options.get("deliver"):
            return self.issue("deliver", "選択した全尺の動画に対応する mv deliver join の記録を --deliver で指定してください。")
        path = Path(options["deliver"])
        data = self.attempt("deliver", path, lambda: _object(path))
        if data is None:
            return None
        if data.get("schema_version") != DELIVER_SCHEMA or data.get("technical_pass") is not True:
            return self.issue("deliver", "納品動画の技術検査を通過していません。", status="invalid", path=path)
        if data.get("frames") != record["interval"]["frames"] or not math.isclose(data.get("fps", 0), record["fps"], rel_tol=2e-3):
            return self.issue("deliver", "納品動画が全尺の区間かフレームレートと一致しません。", status="invalid", path=path)
        segments = data.get("segments")
        if not isinstance(segments, list) or len(segments) != 1 or not isinstance(segments[0], dict):
            return self.issue("deliver", "納品用の結合には、選んだタイムラインまたは合成結果の全尺の動画だけを指定してください。", status="invalid", path=path)
        segment = segments[0]
        if (final is not None and not self.checked_file("deliver_segment", final, segment.get("sha256"))) or not self.checked_file(
                "deliver_segment_source", _path(segment.get("path"), options["record_base"]), segment.get("sha256")):
            return None
        sound = data.get("audio")
        if not isinstance(sound, dict) or not isinstance(sound.get("path"), str) or not isinstance(sound.get("start_s"), (int, float)):
            return self.issue("deliver", "納品の記録に、実際の音源のパス、ハッシュ、開始時刻が必要です。", status="invalid", path=path)
        audio = _path(sound["path"], options["record_base"])
        options.setdefault("audio", str(audio))
        options.setdefault("audio_start", sound["start_s"])
        if not self.checked_file("deliver_audio", audio, sound.get("sha256")) or not self.checked_file(
                "audio", Path(options["audio"]), sound.get("sha256")):
            return None
        if options["audio_start"] != sound["start_s"]:
            return self.issue("audio_start", "選んだ音声の開始時刻が納品記録と一致しません。", status="stale", kind="argument", evidence={"deliver_audio_start_s": sound["start_s"]})
        if timeline.data.get("audio"):
            source = timeline.data["audio"]
            if not self.checked_file("timeline_audio", timeline.resolve(source["path"]), sound.get("sha256")):
                return None
            if source["offset_s"] != sound["start_s"]:
                return self.issue("audio_start", "タイムラインと納品動画で音声の開始時刻が異なります。", status="stale", kind="argument")
        master = data.get("master")
        if not isinstance(master, dict) or not master.get("path"):
            return self.issue("deliver", "納品記録に最終動画の情報がありません。", status="invalid", path=path)
        path = _path(master["path"], options["record_base"])
        return path if self.checked_file("master", path, master.get("sha256")) else None

    def gate_config(self, master):
        options = self.options
        config: dict[str, object] = {"tail": {}}
        if options.get("gate_config"):
            path = Path(options["gate_config"])
            source = self.attempt("gate_config", path, lambda: _object(path))
            if source:
                config = copy.deepcopy(source)
                for key in ("timeline", "video", "master", "beats", "measured_lines", "confirmed", "faces", "tracks", "poses", "spec"):
                    if isinstance(config.get(key), str) and not (key == "faces" and config[key] == "auto"):
                        config[key] = str(_path(config[key], path.parent))
                if isinstance(config.get("overlay"), dict) and isinstance(config["overlay"].get("layers"), str):
                    config["overlay"]["layers"] = str(_path(config["overlay"]["layers"], path.parent))
                if master and config.get("video") and _path(config["video"]) != master:
                    self.issue("gate_config", "gate の設定が別の最終動画を指しています。検査対象を確認してください。", status="stale", path=path)
                for key in ("measured_lines", "confirmed"):
                    if config.get(key):
                        options.setdefault(key, config[key])
                if options.get("lyrics") and config.get("timeline") and not options.get("lyric_timeline"):
                    old_timeline = self.attempt("gate_timeline", config["timeline"], lambda: _object(config["timeline"]))
                    if old_timeline and (old_timeline.get("measured") or old_timeline.get("lyrics")):
                        options["lyric_timeline"] = config["timeline"]
        if master:
            config["video"] = str(master)
            if "master" in config:
                config["master"] = str(master)
        config["timeline"] = "gate-timeline.json"
        config.setdefault("tail", {})
        if options.get("faces"):
            config["faces"] = options["faces"]
        if options.get("overlay_layers"):
            overlay = config.get("overlay", {})
            if not isinstance(overlay, dict):
                self.issue("overlay_layers", "gate の設定にある overlay の形式を確認してください。", status="invalid")
            else:
                config["overlay"] = {**overlay, "layers": options["overlay_layers"]}
        for key in ("measured_lines", "confirmed"):
            if options.get(key):
                config[key] = str(options[key])
        return config

    def _check_lyrics_project(self):
        options = self.options
        project = Path(options["lyrics_project"])
        analysis = self.attempt("lyrics_project", project / "analysis.json", lambda: _object(project / "analysis.json"))
        self.checked_file("lyrics_project_config", project / "project.json")
        if analysis:
            from . import validate
            self.attempt("lyrics_project", project / "analysis.json", lambda: validate.analysis(analysis, project))
            rows = analysis.get("lyrics", [])
            unresolved = [row.get("id") for row in rows if row.get("start_s") is None or row.get("end_s") is None
                          or row.get("timing_source") == "unknown" or row.get("review_status") != "confirmed"]
            if not rows or unresolved or analysis.get("issues"):
                self.issue("lyrics_confirmation", "歌詞のプロジェクトに未確認の行か未解決の項目が残っています。", status="unconfirmed",
                           path=project / "analysis.json", evidence={"line_ids": unresolved, "issues": analysis.get("issues", [])})
        else:
            self.issue("lyrics_confirmation", "書き出す前に、歌詞の解析結果と各行の時刻を確認してください。", kind="confirmation", path=project / "analysis.json")
        if options.get("props") and not Path(options["props"]).exists():
            self.issue("props", "確認済みの歌詞プロジェクトからコマ単位の描画設定を書き出します。", path=options["props"])
            prerequisites = [key for key in ("lyrics_project", "lyrics_project_config", "lyrics_confirmation") if key in self.inputs]
            if not prerequisites:
                from . import remotion_props
                self.attempt("props_source", project, lambda: remotion_props.build(project, storyboard=False))
                if "props_source" in self.inputs:
                    prerequisites.append("props_source")
            self.actions.append(recovery.action("export_props", "command", "すでに確認した歌詞の行時刻を書き出します。新しい確認記録は作りません。",
                argv=recovery.cli_argv("export", "remotion-props", project, "--out", options["props"], "--no-storyboard"), cwd=Path.cwd(), requires=prerequisites))

    def lyrics(self, background, layers, config):
        options = self.options
        record = copy.deepcopy(background)
        if options.get("lyrics") is False:
            return record
        if options.get("lyrics") is None:
            self.issue("lyrics", "歌詞の有無を --lyrics か --no-lyrics で指定してください。合成記録がない場合も自動では判断しません。", kind="argument")
            return record
        if options.get("lyrics_project") and not options.get("props") and not options.get("lyric_timeline"):
            candidate = self.out / "props.json"
            if candidate.exists():
                candidate = _new_output(candidate)
            options["props"] = str(candidate)
        measured = None
        if options.get("lyric_timeline"):
            measured = self.attempt("lyric_timeline", options["lyric_timeline"], lambda: _object(options["lyric_timeline"]))
        elif options.get("props") and len([x for x in layers if x.get("kind") == "frames"]) == 1:
            from .gate import frames_timeline
            frames = next(x for x in layers if x.get("kind") == "frames")
            folder = _path(frames["path"], options["record_base"])
            result = self.attempt("lyric_timeline", options["props"], lambda: frames_timeline.build(
                [str(folder)], options["props"], config.get("lyric_layer", "band"), options.get("hints")))
            measured = result[0] if result else None
        else:
            self.issue("lyric_timeline", "透過連番から測定した歌詞タイムラインを --lyric-timeline で指定するか、--props と連番を特定できる情報を指定してください。")
        if measured:
            sources = (measured.get("measured") or {}).get("sources", {})
            props = sources.get("props") or {}
            if props.get("path"):
                options.setdefault("props", str(_path(props["path"], options["record_base"])))
            if (sources.get("hints") or {}).get("path"):
                options.setdefault("hints", str(_path(sources["hints"]["path"], options["record_base"])))
            # Do not replace the measured interval before validating it.
            if (measured.get("size") != background["size"] or measured.get("fps") != background["fps"]
                    or measured.get("interval", {}).get("frames") != background["interval"]["frames"]
                    or measured.get("interval", {}).get("start") != 0):
                self.issue("lyric_timeline", "測定した歌詞の寸法、フレームレート、または時刻の範囲が異なります。", status="stale", path=options.get("lyric_timeline"))
            else:
                record.update({key: measured[key] for key in ("lyrics", "lyric_fade", "ui_regions", "measured") if key in measured})
                from .workflow_fx import _lyrics
                if layers:
                    self.attempt("lyric_sources", options.get("lyric_timeline"), lambda: _lyrics(
                        record, layers, Path(options["record_base"]), config, self.out,
                        Path(options["lyrics_project"]) if options.get("lyrics_project") and options.get("audio") else None,
                        Path(options["audio"]) if options.get("audio") else None, options.get("audio_start", 0.0),
                        check_visibility=False, check_confirmation=False))
                else:
                    self.issue("lyric_sources", "測定した歌詞のコマを照合するには、実際に使った合成の実行結果を --overlay-run で先に指定してください。")
        for key in ("measured_lines", "confirmed"):
            path = options.get(key)
            if not path or not self.checked_file(key, path):
                self.issue(key, "歌詞の行ごとの確認記録を指定してください。設定の準備だけでは測定や確認は行いません。", path=path)
            else:
                value = self.attempt(key, path, lambda path=path: read_json(path))
                if not isinstance(value, list) or not value:
                    self.issue(key, "歌詞の記録には空でない行が必要です。", status="invalid", path=path)
        if options.get("lyrics_project"):
            self._check_lyrics_project()
        if measured and all(key not in self.inputs for key in ("lyric_sources", "lyric_timeline", "measured_lines", "confirmed", "lyrics_confirmation")):
            # The sources, project and all frame hashes were checked above. Only
            # confirmation remains. workflow check still replays the full proof.
            from .workflow_fx import _confirmed_lines
            self.attempt("lyrics_evidence", options.get("lyric_timeline"), lambda: _confirmed_lines(record, config, self.out))
        return record

    def _build_workflow_files(self, record, layers, config):
        from . import workflow
        options = self.options
        target = Path(options["target"])
        plan = self.inherited_plan or {"schema_version": workflow.SCHEMA, "purpose": "fx-timeline", "omissions": {}, "scope": workflow.SCOPE}
        if self.local_policy is not None:
            plan["omissions"] = copy.deepcopy(self.local_policy["omissions"])
        plan.update(target=_relative(target, self.out), lyrics=options.get("lyrics"), fx_evidence="fx-evidence.json", prepare_state="prepare-state.json")
        if options.get("inspection"):
            plan["inspection"] = options["inspection"]
        plan["stages"] = workflow._guidance("fx-timeline", target, options.get("lyrics")) + (
            [workflow._inspection_row(options["inspection"])] if options.get("inspection") else [])
        self.files["workflow.json"] = plan
        evidence = {"schema_version": "orpheus-fx-evidence/0.1", "record_base": options["record_base"], "gate_config": "gate.json"}
        explicit_faces = "faces" in config and config["faces"] != "auto"
        if record and (self.face_check_requested or explicit_faces or options.get("overlay_layers")):
            from .workflow_fx import _face_inputs
            # Keep the requirement even when preparation is blocked: the
            # generated plan must not pass verification by dropping it.
            evidence["face_inputs"] = self.attempt("face_inputs", config.get("faces"), lambda: _face_inputs(
                config, self.out, layers, Path(options["record_base"]), record))
        for source, dest in (("run", "timeline_run"), ("overlay_run", "overlay_run"), ("deliver", "deliver"), ("audio", "audio"), ("lyrics_project", "lyrics_project")):
            if options.get(source):
                evidence[dest] = _relative(options[source], self.out)
        if options.get("audio_start") is not None:
            evidence["audio_start_s"] = options["audio_start"]
        self.files["fx-evidence.json"] = evidence

    def execute(self):
        self.inherit()
        options = self.options
        prepared = self.timeline()
        record, master, layers = None, None, []
        if prepared:
            timeline, record, shots = prepared
            rendered = self.attempt("render_records", options.get("run"), lambda: self.rendered(timeline, record, shots))
            if rendered:
                final, layers = rendered
                master = self.attempt("deliver", options.get("deliver"), lambda: self.delivered(final, record, timeline))
        elif not options.get("run"):
            self.issue("run", "原寸で描画に成功したタイムラインの実行結果を --run で指定してください。", kind="directory")
        for key in ("audio", "audio_start"):
            if options.get(key) is None:
                self.issue(key, "音源と開始時刻を --audio と --audio-start で指定するか、両方を照合できる納品記録を --deliver で指定してください。", kind="argument" if key == "audio_start" else "file")
        if options.get("audio"):
            self.checked_file("audio", options["audio"])
        if options.get("audio_start") is not None and (isinstance(options["audio_start"], bool) or not isinstance(options["audio_start"], (int, float))
                or not math.isfinite(options["audio_start"]) or options["audio_start"] < 0):
            self.issue("audio_start", "音声の開始時刻 --audio-start には 0 以上の有限の数値を指定してください。", status="invalid", kind="argument")
        config = self.gate_config(master)
        if record:
            lyric_record = self.attempt("lyrics_evidence", options.get("lyric_timeline"), lambda: self.lyrics(record, layers, config))
            record = lyric_record or record
            self.files["gate-timeline.json"] = record
            self.files["gate.json"] = config
        elif options.get("lyrics") is None:
            self.issue("lyrics", "歌詞の有無を --lyrics か --no-lyrics で指定してください。", kind="argument")
        if options.get("target"):
            self._build_workflow_files(record, layers, config)
        # A missing input is not a failed rendering; invalid/stale evidence is blocked.
        status = "blocked" if any(x["status"] in {"invalid", "stale", "blocked"} for x in self.inputs.values()) else "partial" if self.inputs else "prepared"
        self.out.mkdir(parents=True, exist_ok=True)
        state = {"schema_version": STATE_SCHEMA, "phase": "in_progress", "status": status, "options": options,
                 "outputs": {}, "pending_outputs": sorted(self.files), "source_plan": self.source_plan}
        if self.local_policy is not None:
            state["local_policy"] = self.local_policy
        atomic_json(self.out / "prepare-state.json", state)
        for name, data in self.files.items():
            atomic_json(self.out / name, data)
        state.update(phase="ready", outputs={name: sha256(self.out / name) for name in sorted(FILES) if (self.out / name).is_file()})
        state.pop("pending_outputs")
        atomic_json(self.out / "prepare-state.json", state)
        if status == "prepared":
            argv = recovery.cli_argv("workflow", "check", self.out / "workflow.json")
            self.actions.append(recovery.action("check", "command", "準備した現在の入力で工程を確認します。", argv=argv, cwd=Path.cwd()))
        else:
            argv = _argv(options, self.out)
            for id, item in self.inputs.items():
                self.actions.append(recovery.action("supply_" + id, "manual", item["reason"], requires=[]))
        return {"schema_version": SCHEMA, "status": status, "requirements_met": status == "prepared",
                "accepted": False, "out": str(self.out),
                "face_check": ("invalid" if "face_inputs" in self.inputs else
                               "not_applicable" if not options.get("lyrics") else
                               "not_configured" if not config.get("faces") else
                               "overlay_alpha" if config.get("overlay") else "lyric_boxes"),
                "plan": str(self.out / "workflow.json") if "workflow.json" in self.files else None,
                "generated": [str(self.out / name) for name in self.files],
                "recovery": recovery.build(self.inputs.values(), self.actions, target="workflow check" if status == "prepared" else "workflow prepare",
                    argv=argv, cwd=Path.cwd(), ready=status == "prepared", retryable=status != "blocked")}


def prepare(target=None, *, out, **kwargs):
    unknown = set(kwargs) - set(OPTIONS)
    if unknown:
        raise TypeError(f"未対応の設定があります（{sorted(unknown)}）。")
    supplied = {key: value for key, value in {"target": target, **kwargs}.items() if value is not None}
    for key in PATH_OPTIONS:
        if key in supplied:
            supplied[key] = str(_path(supplied[key]))
    out = Path(out).resolve()
    state_path = out / "prepare-state.json"
    try:
        prior_state = _object(state_path) if state_path.is_file() else {}
    except (PipelineError, OSError, ValueError, TypeError):
        prior_state = {}
    prior_options = prior_state.get("options", {})
    prior_options = prior_options if isinstance(prior_options, dict) else {}
    prior_plan = prior_options.get("from_plan")
    prior_plan = prior_plan if isinstance(prior_plan, str) and Path(prior_plan).is_absolute() else None
    selected_plan = supplied.get("from_plan", prior_plan)
    source_changed = bool(prior_state and "from_plan" in supplied and supplied["from_plan"] != prior_plan)
    if prior_plan:
        binding = prior_state.get("source_plan")
        if "source_plan" not in prior_state:
            source_changed = True  # Older journals cannot prove which policy supplied their resolved choices.
        elif binding is None and prior_state.get("status") == "prepared":
            source_changed = True
        elif binding is not None:
            try:
                source_changed |= (not isinstance(binding, dict) or binding.get("path") != prior_plan
                                   or binding.get("sha256") != sha256(prior_plan))
            except (OSError, ValueError):
                source_changed = True
    if source_changed:
        # Explicitly selecting another plan, or editing the policy at the same
        # path, must never inherit lyrics/run/audio choices resolved from the old
        # plan. Keep this output intact and propose a fresh inheritance instead.
        fresh = {**({"from_plan": selected_plan} if selected_plan else {}), **supplied}
        return _protected(out, fresh, "元の制作計画が変わっています。以前の設定を引き継がず、新しく準備してください。")
    problem = _state_problem(out)
    if problem:
        # A changed generated file does not erase known caller inputs. A damaged
        # journal may supply only well-typed options; never execute raw journal argv.
        try:
            prior = _object(out / "prepare-state.json").get("options", {})
        except (PipelineError, OSError, ValueError, TypeError):
            prior = {}
        safe = {}
        if isinstance(prior, dict):
            for key, value in prior.items():
                if key in PATH_OPTIONS and isinstance(value, str) and Path(value).is_absolute():
                    safe[key] = value
                elif key == "lyrics" and isinstance(value, bool):
                    safe[key] = value
                elif key == "inspection" and isinstance(value, str) and value in {"required", "optional"}:
                    safe[key] = value
                elif key == "audio_start" and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                    safe[key] = value
        fresh = {**safe, **supplied}
        if _state_problem(out, policy_only=True) is None:
            # The policy is still proven even when another generated file is
            # damaged. Inherit this exact policy, including an explicit restore,
            # while retaining the caller's known production input selections.
            state = _object(out / "prepare-state.json")
            fresh = {key: value for key, value in fresh.items()
                     if key in supplied or _usable_recorded_option(out, state, key, value)}
            fresh["from_plan"] = str(out / "workflow.json")
            return _protected(out, fresh, problem)
        return _protected(out, fresh, problem, policy_unknown=True)
    saved_state = _object(out / "prepare-state.json") if (out / "prepare-state.json").is_file() else {}
    options = {**saved_state.get("options", {}), **supplied}
    return Preparation(options, out, local_policy=saved_state.get("local_policy")).execute()
