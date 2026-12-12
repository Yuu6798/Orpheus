"""ShortsLyricLayer の差分描画。表示区間・拍・環境が同じときだけ、変更行の通常時と拍の絵を描く。"""
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .fx.runs import content_key_for
from .io import PipelineError, atomic_json, read_json, safe_path, sha256


def _font_inventory():
    """標準フォント置き場のファイル名・サイズ・更新時刻。台帳にはハッシュだけを残す。"""
    if sys.platform == "win32":
        roots = [Path(os.environ["WINDIR"]) / "Fonts", Path(os.environ["LOCALAPPDATA"]) / "Microsoft/Windows/Fonts"]
    elif sys.platform == "darwin":
        roots = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    else:
        roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
                 Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "fonts"]
    files = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                stat = path.stat()
                files.append((str(path), stat.st_size, stat.st_mtime_ns))
    return content_key_for("fonts", {"files": files, "lang": os.environ.get("LANG")})


def fingerprints(props):
    """全行が時間順で非重複のときだけ差分描画に対応。歌詞本文を台帳へ写さない。"""
    try:
        lines = props["lines"]
        beats = props["beats"]["frames"]
        duration = props["duration_frames"]
        if (props["show_lyrics"] is not True or not isinstance(lines, list) or not lines or type(duration) is not int
                or not isinstance(beats, list) or not all(type(frame) is int for frame in beats)):
            return None
        end, intervals, displays = 0, [], []
        for line in lines:
            start, stop = line["start_frame"], line["end_frame"]
            if type(start) is not int or type(stop) is not int or not end <= start < stop <= duration:
                return None
            if not isinstance(line["display"], str):
                return None
            intervals.append([line["id"], start, stop])
            displays.append(content_key_for("shorts-line", {"display": line["display"], "raise_px": line.get("raise_px", 0)}))
            end = stop
        layout = {k: v for k, v in props.items() if k not in ("lines", "sources")}
        return {"layout": content_key_for("shorts-layout", {**layout, "lines": intervals}),
                "lines": displays, "fonts": _font_inventory()}
    except (OSError, KeyError, TypeError):
        return None


def _previous(folder, inputs, duration):
    from .layer import frames_manifest
    try:
        manifest = read_json(safe_path(folder, "manifest.json"))
        layer = manifest["layer"]
        old = layer["inputs"]
        if (manifest["kind"] != "layer-render" or manifest["status"] != "succeeded" or manifest["technical_pass"] is not True
                or manifest["key"] != content_key_for("layer-render", old) or manifest["run_id"] != folder.name
                or not isinstance(layer["browser"], dict) or layer["report"]["remotion_version"] != old["remotion_version"]
                or (layer["twice"] and not layer["deterministic"]["same"])):
            return None
        # props のハッシュと行ごとの表示だけは変わってよい。エントリ、版、拍、public 等は完全一致を求める。
        compatible = {**old, "props": inputs["props"], "shorts": {**old["shorts"], "lines": inputs["shorts"]["lines"]}}
        if compatible != inputs or len(old["shorts"]["lines"]) != len(inputs["shorts"]["lines"]):
            return None
        index = safe_path(folder, "frames.json")
        frames = read_json(index)
        # 台帳中のパスは直接採用せず、連番フォルダーから作り直した名前・番号・ハッシュと全件照合する。
        images = safe_path(folder, "frames")
        if (sha256(index) != layer["frames_manifest"]["sha256"] or frames["count"] != duration
                or manifest["variants"]["frames"]["sha256"] != layer["frames_manifest"]["sha256"]
                or any(path.is_symlink() for path in images.iterdir()) or frames_manifest(images) != frames):
            return None
        return layer, frames["frames"]
    except (OSError, TypeError, KeyError, ValueError, PipelineError):
        return None


def _compact(props, old, new):
    """変更行を最大2コマずつに縮め、元のコマから短縮版のコマへの対応を返す。"""
    beats = set(props["beats"]["frames"])
    lines, pulses, replace = [], [], {}
    count = 0
    for line, before, after in zip(props["lines"], old, new):
        if before == after:
            continue
        start, states = count, {}
        for i in range(line["start_frame"], line["end_frame"]):
            pulse = i in beats
            if pulse not in states:
                states[pulse] = count
                if pulse:
                    pulses.append(count)
                count += 1
            replace[i] = states[pulse]
        lines.append({**line, "start_frame": start, "end_frame": count})
    return {**props, "lines": lines, "duration_frames": count,
            "beats": {**props["beats"], "frames": pulses, "downbeat_frames": []}}, replace


def render(previous, inputs, props, destination, draw):
    """新規の連番だけを書き、前の run のファイルとは共有しない。不適合なら通常の描画へ戻す。"""
    from .layer import browser_digest, browser_version, frames_manifest
    began = time.monotonic()
    folder = Path(previous).resolve()
    source = _previous(folder, inputs, props["duration_frames"])
    if not source:
        return None
    layer, frames = source
    compact, replace = _compact(props, layer["inputs"]["shorts"]["lines"], inputs["shorts"]["lines"])
    if not replace:
        return None
    with TemporaryDirectory(dir=destination.parent) as tmp:
        temp = Path(tmp)
        atomic_json(temp / "props.json", compact)
        (temp / "frames").mkdir()
        report = draw(temp / "props.json", temp / "frames")
        browser = report.get("browser") or {}
        previous_browser = layer.get("browser") or {}
        if (not browser.get("path") or browser["path"] != previous_browser.get("path")
                or not previous_browser.get("sha256") or browser_digest(browser["path"]) != previous_browser["sha256"]
                or not previous_browser.get("version") or browser_version(browser["path"]) != previous_browser["version"]
                or report.get("remotion_version") != inputs["remotion_version"]):
            return None
        rendered = frames_manifest(temp / "frames")
        if rendered["count"] != compact["duration_frames"] or report.get("duration_frames") != rendered["count"]:
            return None
        expected = []
        for i, frame in enumerate(frames):
            if i in replace:
                source_frame = rendered["frames"][replace[i]]
                src = temp / "frames" / source_frame["name"]
            else:
                source_frame = frame
                src = folder / "frames" / frame["name"]
            expected.append(source_frame["sha256"])
            shutil.copyfile(src, destination / frame["name"])
    return {**report, "duration_frames": len(frames), "frames": len(frames), "seconds": round(time.monotonic() - began, 3),
            "expected_hashes": expected,
            "incremental": {"source_run_id": folder.name, "rendered_frames": rendered["count"],
                            "replaced_frames": len(replace), "reused_frames": len(frames) - len(replace)}}
