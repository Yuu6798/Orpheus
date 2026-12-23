import hashlib
import math
import os
import shutil
import sys
import threading
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

from . import __version__, lyric_changes, media, render_code, render_journal, validate
from .creation import project_build
from .io import (
    REPO,
    PipelineError,
    RecoveryError,
    atomic_json,
    input_error,
    read_json,
    require_renderer,
    run,
    safe_path,
    sha256,
)
from .normalize import alignment, apply_edits
from .runner import Runner, cache_key, run_id


def initialize(root, audio, lyrics, start=0, duration=None, fps=30, width=1920, height=1080):
    with project_build(root) as stage:
        _initialize(stage, audio, lyrics, start, duration, fps, width, height)
    return Path(root)


def _initialize(root, audio, lyrics, start, duration, fps, width, height):
    validate.require(math.isfinite(start) and start >= 0 and
                     (duration is None or math.isfinite(duration) and duration > 0), "切り出しの開始は 0 秒以上、長さは 0 より大きい秒数で指定してください。")
    validate.require(fps > 0 and width > 0 and height > 0 and width % 2 == height % 2 == 0, "幅と高さは正の偶数、fps は 0 より大きい値にしてください。")
    for folder in ["inputs", "work/audio", "edits", "runs", "images"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    validate.input_file(audio, "audio", "音源")
    validate.input_file(lyrics, "lyrics", "歌詞")
    source = root / "inputs" / ("source" + Path(audio).suffix.lower())
    shutil.copy2(audio, source)
    lyrics_path = root / "inputs/lyrics.txt"
    shutil.copy2(lyrics, lyrics_path)
    try:
        lines = lyrics_path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as error:
        raise input_error(f"歌詞ファイルは UTF-8 で保存してください: {lyrics}",
                          id="lyrics", path=lyrics, kind="file") from error
    config = {"source_audio": source.relative_to(root).as_posix(), "source_sha256": sha256(source),
              "lyrics_path": "inputs/lyrics.txt", "lyrics_sha256": sha256(lyrics_path),
              "start_s": start, "requested_duration_s": duration, "fps": fps, "width": width, "height": height}
    audio_path = root / "work/audio/clip.wav"
    try:
        metadata = media.normalize(source, audio_path, start, duration)
    except RecoveryError as error:
        # The staging tree is removed on failure. Keep the process evidence,
        # and point the caller to the original audio rather than a vanished log.
        error.recovery_details.pop("log", None)
        error.recovery_details["source_audio"] = str(Path(audio).absolute())
        if error.recovery_code == "PROCESS_FAILED":
            check = "音源を再生できるか、保存先に空きがあるかを確認してください。"
            if start or duration is not None:
                check += "切り出す範囲（--start と --duration）も確認してください。"
            raise RecoveryError(
                f"音源を変換できませんでした（{audio}）。{check}\n{error}",
                code=error.recovery_code, details=error.recovery_details,
                inputs=error.recovery_inputs, actions=error.recovery_actions,
                allow_resume=error.allow_resume, retryable=error.recovery_retryable,
            ) from error
        raise
    atomic_json(root / "project.json", config)
    a = {"schema_version": "0.1", "analysis_id": "analysis-" + uuid.uuid4().hex,
         "audio": {"path": "work/audio/clip.wav", "sha256": sha256(audio_path), "source_sha256": sha256(source),
                   "source_start_s": start, **metadata}, "bpm": None, "beats_s": [], "sections": [],
         "lyrics": [{"id": f"lyric-{i:03d}", "text": text, "alignment_text": text,
                     "start_s": None, "end_s": None, "timing_source": "unknown", "review_status": "unreviewed", "confidence": None}
                    for i, text in enumerate((t.strip() for t in lines if t.strip()), 1)],
         "provenance": [{"stage": "normalize", "tool": "ffmpeg", "version": run([media.ffmpeg(), "-version"], default_timeout=30).splitlines()[0], "model": None}], "issues": []}
    save_analysis(root, a, raw=True)
    runner = Runner(root)
    runner.job["input_hashes"] = {"source_audio": config["source_sha256"], "lyrics": config["lyrics_sha256"]}
    runner.save()
    return root


@contextmanager
def _updating(root, command):
    """解析結果と手直しを書き換える間だけ印を置く。途中で強制終了すると印が残り、書き直すまで描画や取り込みは止まる。"""
    marker = root / validate.UPDATING
    if getattr(_update, "root", None) == root:        # 外側の更新の一部
        yield
        return
    atomic_json(marker, {"command": command})
    _update.root = root
    try:
        yield
        marker.unlink()
    finally:
        _update.root = None


_update = threading.local()


def save_analysis(root, a, raw=False, *, runner=None, command="mv analyze", check_lyrics=True):
    if runner is None:
        runner = Runner(root)
    validate.analysis(a, root, rewriting=True, check_lyrics=check_lyrics)
    edits_path = root / "edits/timings.json"
    result = apply_edits(a, read_json(edits_path)) if edits_path.exists() else a
    validate.analysis(result, root, rewriting=True, check_lyrics=check_lyrics)
    lyric_changes.remember(root)
    with _updating(root, command):
        if raw:
            atomic_json(root / "work/analysis.raw.json", a)
        atomic_json(root / "analysis.json", result)
    runner.record_input("analysis")
    runner.stale("storyboard", "render", "verify")


def analyze(root, structure=False):
    from importlib.metadata import version

    from .adapters.librosa_adapter import analyze_audio
    a = read_json(root / "work/analysis.raw.json")
    validate.analysis(a, root, rewriting=True)
    key = cache_key("analyze", [a["audio"]["sha256"]], version("librosa"))
    def action():
        raw = analyze_audio(safe_path(root, a["audio"]["path"]))
        atomic_json(root / "work/librosa.json", raw)
        return ["work/librosa.json"]
    Runner(root).execute("analyze", key, action)
    raw = read_json(root / "work/librosa.json")
    a.update(bpm=raw["bpm"], beats_s=raw["beats_s"])
    # 前の記録と同じ位置に置く。並びだけが変わると、結果が同じでも絵コンテとの結び付きが切れる
    source = {"stage": "beats", "tool": "librosa", "version": raw["version"], "model": None}
    if not any(p["stage"] == "beats" for p in a["provenance"]):
        a["provenance"].append(source)
    a["provenance"] = [source if p["stage"] == "beats" else p for p in a["provenance"]]
    save_analysis(root, a, raw=True)
    return _structure(root, a) if structure else None


BASED_ON = "based_on_edits_sha256"


def _structure(root, a):
    """構造の候補を work/structure.json に、apply-edits で入れられる下書きを work/sections.edits.json に書く。analysis.json は変えない。"""
    from importlib.metadata import version

    from .audio import beat_structure
    target, draft = root / "work/structure.json", root / "work/sections.edits.json"

    def action():
        result = beat_structure.analyze(safe_path(root, a["audio"]["path"]), a["beats_s"], a["audio"]["duration_s"])
        atomic_json(target, {**result, "audio_sha256": a["audio"]["sha256"], "librosa": version("librosa")})
        return ["work/structure.json"]

    runner = Runner(root)
    runner.execute("structure", cache_key("structure", [a["audio"]["sha256"], a["beats_s"]], [version("librosa"), sha256(beat_structure.__file__)]), action)
    result = read_json(target)
    edits_path = root / "edits/timings.json"
    edits = read_json(edits_path) if edits_path.exists() else {}
    sections = [{name: row[name] for name in ("id", "start_s", "end_s", "label")} for row in result["sections"]]
    # apply-edits は手直し全体の置き換えなので、今の歌詞の手直しも一緒に入れておく。後で手直しが変わったら、この下書きは古い（BASED_ON）
    proposal = {"audio_sha256": a["audio"]["sha256"], BASED_ON: sha256(edits_path) if edits_path.exists() else None,
                "lyrics": edits.get("lyrics", []), "sections": sections or edits.get("sections", [])}
    replaced = len(edits.get("sections", [])) if sections else 0
    if replaced:
        print(f"確認済みの区間が {replaced} 個あります。下書きをそのまま apply-edits で入れると、推定の区間に置き換わります。", file=sys.stderr)
    if draft.exists() and read_json(draft) != proposal:
        os.replace(draft, draft.with_name(f"sections.edits-{run_id()}.json"))
    atomic_json(draft, proposal)
    return {"estimated": True, "structure": "work/structure.json", "edits_draft": "work/sections.edits.json",
            "sections": len(result["sections"]), "replaces_confirmed_sections": replaced, "key": result["key"] and result["key"]["name"]}


def import_alignment(root, path):
    raw = read_json(root / "work/analysis.raw.json")
    imported = read_json(path)
    result = alignment(raw, imported)
    validate.analysis(result, root, rewriting=True)
    runner = Runner(root)
    atomic_json(root / "work/alignment.imported.json", imported)
    save_analysis(root, result, raw=True, runner=runner, command="mv import-alignment")


def import_edits(root, path):
    edits = read_json(path)
    raw = read_json(root / "work/analysis.raw.json")
    result = apply_edits(raw, edits)
    validate.analysis(result, root, rewriting=True)
    validate.require(not any(x["code"].startswith("stale_") for x in result["issues"]), "手直しの元の音源か歌詞が変わりました。現在の入力に合わせて編集内容を確認してください。")
    runner = Runner(root)
    old = root / "edits/timings.json"
    # 元にした版の印は手直しに残さない。残すと、手直しの写しと、それより古い下書きを見分けられない
    kept = {name: value for name, value in edits.items() if name != BASED_ON}
    source = {"file": hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest(), BASED_ON: edits.get(BASED_ON)}
    if BASED_ON in edits:
        now = sha256(old) if old.exists() else None
        applied = root / "work/edits-source.json"
        # 続けて直した同じファイルは、間にほかの手直しが入っていなければ入れてよい。途中で止まった取り込みのやり直しも同じ
        same_file = applied.is_file() and read_json(applied) == {**source, "edits_sha256": now}
        validate.require(edits[BASED_ON] == now or same_file or (old.exists() and read_json(old) == kept),
                         "この下書きを作った後に手直しが変わりました。入れると今の手直しが前の内容に戻ります。"
                         "mv analyze PROJECT --structure で下書きを作り直してください。", id="edits", path=path, field=f"/{BASED_ON}", status="stale")
    with _updating(root, "mv apply-edits"):
        if old.exists():
            shutil.copy2(old, root / "edits" / f"timings-{run_id()}.json")
        atomic_json(old, kept)
        atomic_json(root / "work/edits-source.json", {**source, "edits_sha256": sha256(old)})
        save_analysis(root, raw, runner=runner)


def update_lyrics(root, path):
    config = read_json(root / "project.json")
    raw = read_json(root / "work/analysis.raw.json")
    validate.analysis(raw, root, rewriting=True, check_lyrics=False)
    text = Path(path).read_text(encoding="utf-8-sig")
    edits_path = root / "edits/timings.json"
    edits = read_json(edits_path) if edits_path.exists() else {}
    edited = {row["id"] for row in edits.get("lyrics", [])}
    last = lyric_changes.last_number(root)
    raw["lyrics"], report = lyric_changes.match(raw["lyrics"], [s.strip() for s in text.splitlines() if s.strip()], last)
    report["storyboard_scenes"] = lyric_changes.scenes_to_review(root, raw["lyrics"], [*report["rewritten"], *report["check_repeats"]])
    report["last_number"] = last + len(report["added"])
    validate.analysis(raw, root, rewriting=True, check_lyrics=False)      # 書き始める前に、新しい内容が形式に合うか確かめる
    runner = Runner(root)
    stamp = run_id()
    with _updating(root, "mv update-lyrics"):
        # 使った番号は、それを使う前に残す。project.json の指紋は最後に合わせ、途中で止まれば「歌詞が変わっています」で分かるようにする
        atomic_json(root / lyric_changes.REPORT, report)
        shutil.copy2(root / "inputs/lyrics.txt", root / "edits" / f"lyrics-{stamp}.txt")
        (root / "inputs/lyrics.txt").write_text(text, encoding="utf-8")
        if edited & set(report["removed"]):
            # 消した行の手直しは当て先が無い。残すと、直しようのない未解決の項目になる
            shutil.copy2(edits_path, root / "edits" / f"timings-{stamp}.json")
            atomic_json(edits_path, {**edits, "lyrics": [row for row in edits["lyrics"] if row["id"] not in report["removed"]]})
        config["lyrics_sha256"] = sha256(root / "inputs/lyrics.txt")
        save_analysis(root, raw, raw=True, runner=runner, check_lyrics=False)
        atomic_json(root / "project.json", config)
    runner.job["input_hashes"]["lyrics"] = config["lyrics_sha256"]
    runner.stale("alignment", "storyboard", "render", "verify")
    counts = {name: len(report[name]) for name in ("kept", "rewritten", "added", "removed")}
    print("歌詞  引き継ぎ {kept} 行・書き換え {rewritten} 行・追加 {added} 行・削除 {removed} 行（work/lyrics-update.json）".format(**counts), file=sys.stderr)
    if report["check_repeats"]:
        print(f"同じ歌詞の繰り返しの数が変わりました。時刻がずれていないか確かめてください: {'、'.join(report['check_repeats'])}", file=sys.stderr)


def run_adapter(root, config_path, kind):
    """argv JSON（docs/adapters.md）で指定した既存の同期器・分離器を呼び、出力と来歴を work/ に記録する。

    kind は alignment（work/alignment.adapter.json を作って取り込む）か separation（work/vocals.wav）。
    同じ音源・歌詞・設定なら Runner のキャッシュで再実行しない。設定の argv はシェルを通さずそのまま渡す。
    """
    from .adapters.external import invoke, resolve_executable

    validate.require(kind in {"alignment", "separation"}, f"アダプターの種類 {kind} は使えません。alignment または separation を指定してください。")
    config = read_json(config_path)
    a = read_json(root / "analysis.json")
    validate.analysis(a, root, rewriting=True)
    adapter_audio = safe_path(root, config.get("input_audio", a["audio"]["path"]))
    validate.require(adapter_audio.is_file(), "アダプター用の音源が見つかりません。入力ファイルを確認してください。")
    if config.get("input_audio"):
        validate.require(sha256(adapter_audio) == config.get("input_sha256"), "アダプターの入力音源が記録と一致しません。音源と input_sha256 を確認してください。")
    runner = Runner(root)
    output = root / "work" / ("alignment.adapter.json" if kind == "alignment" else "vocals.wav")

    def action():
        # 失敗しても mv resume --from で同じ設定からやり直せるように、使った設定の場所を残す
        used = Path(config_path).resolve()
        runner.job["stages"][kind]["config_path"] = (used.relative_to(root.resolve()).as_posix() if used.is_relative_to(root.resolve())
                                                     else str(used))
        runner.save()
        # A stale temporary file must never pass as a new adapter result. The name is new for each run: if mv itself was
        # killed, its adapter may still be running and write its (older) result to the old name at any time.
        for old in output.parent.glob(f"pending-*{output.name}"):
            with suppress(OSError):
                old.unlink()
        temporary = output.with_name(f"pending-{run_id()}-{output.name}")
        executable = invoke(config, audio=adapter_audio, lyrics=root / "inputs/lyrics.txt", output=temporary,
               log=root / "work/adapter.log", analysis=root / "work/analysis.raw.json")
        if kind == "alignment":
            validate.analysis(alignment(read_json(root / "work/analysis.raw.json"), read_json(temporary)), root, rewriting=True)
        else:
            validate.require(any(s["codec_type"] == "audio" for s in media.probe(temporary)["streams"]), "音源分離の出力に音声がありません。外部プログラムの設定と出力先を確認してください。")
            validate.require(isinstance(config.get("offset_s"), (int, float)), "音源分離の設定に、時刻の補正量 offset_s を数値で指定してください。")
        temporary.replace(output)
        atomic_json(root / "work" / f"{kind}.provenance.json", {"audio_sha256": a["audio"]["sha256"], "config": config,
                                                                         "executable": str(executable)})
        return [output.relative_to(root).as_posix(), f"work/{kind}.provenance.json"]

    settings = config
    first = next(iter(config.get("argv") or [""]), "")
    if isinstance(first, str) and first and not Path(first).is_absolute():
        # 名前だけの指定は環境で行き先が変わるので、見つかった実体もキャッシュの鍵に入れる
        settings = {**config, "resolved_executable": str(resolve_executable(first))}
    key = cache_key(kind, [a["audio"]["sha256"], sha256(adapter_audio), sha256(root / "inputs/lyrics.txt")], settings)
    runner.execute(kind, key, action)
    if kind == "alignment":
        import_alignment(root, output)
    return output


def import_storyboard(root, path):
    data = read_json(path)
    a = read_json(root / "analysis.json")
    validate.analysis(a, root)
    validate.storyboard(data, a, sha256(root / "analysis.json"))
    runner = Runner(root)
    atomic_json(root / "storyboard.json", data)
    lyric_changes.remember(root)
    runner.record_input("storyboard")
    runner.stale("render", "verify")


def import_assets(root, path):
    data = read_json(path)
    validate.assets(data, root)
    runner = Runner(root)
    old_path = root / "assets.json"
    if old_path.exists():
        old = {a["asset_id"]: a for a in read_json(old_path)["assets"]}
        changed = {a["asset_id"] for a in data["assets"] if a["asset_id"] in old and a["sha256"] != old[a["asset_id"]]["sha256"]}
        # Reimport is explicit review, but list all affected dependents for the run log.
        affected = set(changed)
        while True:
            expanded = affected | {a["asset_id"] for a in data["assets"] if set(a["reference_asset_ids"]) & affected}
            if expanded == affected:
                break
            affected = expanded
        review_file = root / "work/asset-review.json"
        pending = set(read_json(review_file)["review_required"]) if review_file.exists() else set()
        pending &= {a["asset_id"] for a in data["assets"]}
        atomic_json(review_file, {"changed": sorted(changed), "review_required": sorted(pending | (affected - changed))})
    atomic_json(old_path, data)
    runner.record_input("assets")
    runner.stale("render", "verify")


def export_brief(root):
    a = read_json(root / "analysis.json")
    validate.analysis(a, root)
    folder = root / "work/brief"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "analysis.json", folder / "analysis.json")
    shutil.copy2(REPO / "contracts/storyboard.schema.json", folder / "storyboard.schema.json")
    config = read_json(root / "project.json")
    atomic_json(folder / "context.json", {"analysis_sha256": sha256(root / "analysis.json"),
                                         "audio_sha256": a["audio"]["sha256"],
                                         "render": {"fps": config["fps"], "width": config["width"], "height": config["height"],
                                                    "duration_frames": math.ceil(a["audio"]["sample_count"] * config["fps"] / a["audio"]["sample_rate"]), "show_lyrics": True}})
    shutil.copy2(REPO / "prompts/storyboard.md", folder / "instructions.md")
    return folder


def renderer_fingerprint():
    """この描画の結果を決めるコードと依存の版。無関係な道具のコードを直しても、描画のキャッシュは有効なままになる。"""
    require_renderer()
    files, versions = render_code.inputs(REPO)
    return {p.relative_to(REPO.resolve()).as_posix(): sha256(p) for p in files} | versions


def prepare_run(root, profile):
    a, s, images, rows, warnings = validate.bundle(root, profile)
    review_path = root / "work/asset-review.json"
    if review_path.exists():
        pending = read_json(review_path)["review_required"]
        if pending and profile == "final":
            raise PipelineError(f"参照画像が変わりました。関連する画像 {pending} を確認したうえで mv confirm-assets を実行してください。")
        if pending:
            warnings.append(f"Reference image review pending: {pending}")
    timings = root / "edits/timings.json"
    key = cache_key("render", [sha256(root / f"{k}.json") for k in ["project", "analysis", "storyboard", "assets"]],
                    {"profile": profile, "versions": renderer_fingerprint(), "pipeline": __version__,
                     "timings": sha256(timings) if timings.exists() else None, "warnings": warnings})
    return a, s, images, rows, warnings, key


def _frozen_copies(job):
    """以前の run が凍結した素材 {sha256: [相対パス]}。描画の記録にある runs/<run>/public/ の中だけを見る。"""
    copies: dict[str, list[str]] = {}
    for stage in job["stages"].values():
        for path, digest in stage.get("outputs", {}).items():
            parts = path.split("/")
            if len(parts) == 4 and parts[0] == "runs" and parts[2] == "public" and path not in copies.get(digest, ()):
                copies.setdefault(digest, []).append(path)
    return copies


def _freeze(root, source, target, digest, copies):
    """素材を run に凍結する。copies（share_inputs のときだけ渡る）に同じ中身があれば、複製せずハードリンクで共有する。

    共有するのは凍結済みの run どうしだけで、利用者が後から書き換える元の素材とは決して結ばない。前の run の中身は使う前に確かめ、
    リンクを作れない保存先（別のドライブ・FAT など）では今までどおり複製する。共有した run の素材を上書きすると、結んだほかの run でも
    変わる（sha256 の照合で分かり、描き直しになる）。それを避けるため、既定は複製のまま。
    """
    for relative in copies.get(digest, ()):
        try:
            earlier = safe_path(root, relative)
            if earlier.is_file() and not earlier.is_symlink() and sha256(earlier) == digest:
                os.link(earlier, target)
                return
        except (OSError, PipelineError):
            continue
    shutil.copy2(source, target)


def snapshot(root, a, s, images, rows, warnings, profile, *, job=None):
    copies = _frozen_copies(job) if job else {}
    folder = root / "runs" / run_id()
    public = folder / "public"
    public.mkdir(parents=True)
    for name in ["project", "analysis", "storyboard", "assets"]:
        shutil.copy2(root / f"{name}.json", folder / f"{name}.json")
    if (root / "edits/timings.json").exists():
        shutil.copy2(root / "edits/timings.json", folder / "timings.json")
    _freeze(root, safe_path(root, a["audio"]["path"]), public / "audio.wav", a["audio"]["sha256"], copies)
    image_props = {}
    for image in images["assets"]:
        original = safe_path(root, image["path"])
        filename = image["asset_id"] + original.suffix.lower()
        _freeze(root, original, public / filename, image["sha256"], copies)
        image_props[image["asset_id"]] = filename
    atomic_json(folder / "props.json", {"storyboard": s, "assets": image_props, "audio": "audio.wav", "captions": rows})
    atomic_json(folder / "manifest.json", {"profile": profile, "warnings": warnings, "versions": renderer_fingerprint(),
                                          "technical_pass": False, "accepted": False})
    return folder


def render(root, profile="final", studio=False, *, studio_stdout=None, share_inputs=False):
    validate.require(profile in ("preview", "final"), "描画方法は preview または final を指定してください。")
    a, s, images, rows, warnings, key = prepare_run(root, profile)
    runner = Runner(root)
    if studio:
        folder = snapshot(root, a, s, images, rows, warnings, "preview")
        # Foreground process: hold the project lock until Studio exits.
        import subprocess
        cli = REPO / "node_modules/@remotion/cli/remotion-cli.js"
        return subprocess.run([media.node(), str(cli), "studio", str(REPO / "renderer/src/index.tsx"),
                               "--props", str(folder / "props.json"), "--public-dir", str(folder / "public")],
                              cwd=REPO, shell=False, check=True, stdout=studio_stdout)
    for name in ("analysis", "storyboard", "assets"):
        if runner.job["stages"].get(name, {}).get("status") == "waiting_input":
            runner.record_input(name)

    def action():
        folder = snapshot(root, a, s, images, rows, warnings, profile, job=runner.job if share_inputs else None)
        runner.job["stages"]["render"].update(profile=profile, run_id=folder.name)
        runner.save()
        temp = folder / "video.tmp.mp4"
        run([media.node(), REPO / "renderer/render.mjs", folder / "props.json", folder / "public", temp], folder / "render.log", cwd=REPO)
        report = media.verify_video(temp, folder / "public/audio.wav", s["render"])
        validate.require(report.get("technical_pass") is True, "描画後の動画検査に失敗しました。")
        report["warnings"] = warnings
        report["profile"] = profile
        report["input_hashes"] = {k: sha256(root / f"{k}.json") for k in ["analysis", "storyboard", "assets"]}
        report.update(_current_input_status(root, folder, profile))
        report["verified_run_id"] = folder.name
        report["verification_stage"] = "render"
        os.replace(temp, folder / "video.mp4")
        atomic_json(folder / "verification.json", report)
        # Cache validity includes every frozen input, not only the output video.
        return [(folder / "video.mp4").relative_to(root).as_posix()] + [
            p.relative_to(root).as_posix() for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "video.mp4"]
    return render_journal.execute(runner, profile, key, action)


def _current_input_status(root, folder, profile=None):
    """描画runの凍結入力が、現在のprojectと一致するかを自己完結した記録にする。"""
    result = {"current_inputs_match": False}
    try:
        if profile is None:
            profile = read_json(folder / "manifest.json")["profile"]
        validate.bundle(root, profile)
        hashes = {name: {"current": sha256(root / f"{name}.json"),
                         "run": sha256(folder / f"{name}.json")}
                  for name in ["analysis", "storyboard", "assets"]}
        result["current_input_hashes"] = hashes
        result["current_inputs_match"] = all(row["current"] == row["run"] for row in hashes.values())
    except (PipelineError, OSError, KeyError) as error:
        result["current_input_error"] = str(error)
    return result


def verify(root):
    runner = Runner(root)
    current = runner.job["current_run_id"]
    if not current:
        raise PipelineError("検査する動画がありません。先に mv render で動画を書き出してください。")
    folder = safe_path(root, "runs/" + current)
    s = read_json(folder / "storyboard.json")
    report = media.verify_video(folder / "video.mp4", folder / "public/audio.wav", s["render"])
    report.update(_current_input_status(root, folder))
    report["verified_run_id"] = folder.name
    report["verification_stage"] = "recheck"
    # Preserve the original result and its warnings, and do not invalidate cache.
    atomic_json(folder / "recheck.json", report)
    return report


RESUME_STAGES = ("analyze", "separation", "alignment", "render")


def _adapter_config(root, kind):
    """前に run-adapter で使った設定ファイル。記録が無い・ファイルが無いなら、必要な入力を添えて止まる。"""
    recorded = Runner(root).job["stages"].get(kind, {}).get("config_path")
    path = root / recorded if recorded else None         # 絶対パスの記録なら root は使われない
    if path is None or not path.is_file():
        raise input_error(f"{kind} を再開する設定ファイルが分かりません。mv run-adapter PROJECT 設定.json --kind {kind} を実行してください。",
                          id="adapter_config", kind="json", path=path, status="missing")
    return path


def resume(root, start=None):
    """必要な入力を確かめて描画を再開する。start を指定したときだけ、その工程からやり直す（済んだ工程は記録を照合して飛ばす）。

    外部の同期器・分離器は、start で自分から指定したときにだけ動く（既定では決して呼ばない）。start より後の工程でも、
    前に run-adapter で使ったことのないものは動かさない。
    """
    if start not in (None, "render"):
        validate.require(start in RESUME_STAGES, f"再開する工程は {'・'.join(RESUME_STAGES)} から選んでください。")
        recorded = Runner(root).job["stages"]
        for name in RESUME_STAGES[RESUME_STAGES.index(start):-1]:
            if name != start and name not in recorded:
                continue
            print(f"再開  {name}", file=sys.stderr)
            if name == "analyze":
                analyze(root)
            else:
                run_adapter(root, _adapter_config(root, name), name)
    runner = Runner(root)
    for name in ["analysis", "storyboard", "assets"]:
        if not (root / f"{name}.json").exists():
            message = f"{name}.json が必要です。プロジェクトに取り込んでから mv resume を実行してください。"
            runner.waiting(name, message)
            raise PipelineError(message)
    # Never invoke separation, alignment or paid image generation on resume unless named explicitly.
    return render(root, runner.job.get("render_profile", "final"))
