"""dance の run・キャッシュ・静止画シート。run の形と accept は fx と共通（fx/runs.py）。

出力先 <out> の構成（既定は spec のあるディレクトリの dance_runs/）:

    <out>/<UTC run_id>/   spec.json（写し）manifest.json timeline.json dance.mp4 render.log
    <out>/index.json      キャッシュ key -> run_id
    <out>/acceptance.jsonl  人間の判定（追記のみ。`mv dance accept`）
    <out>/stills-<key8>.png
    <out>/analysis/       fit の解析のキャッシュ（内容のハッシュの名前。fit.py）
"""
import shutil
import time
from pathlib import Path

from .. import dance
from ..fx import probe, timeline
from ..fx import runs as fxruns
from ..fx.codeprint import drawing
from ..io import PipelineError, atomic_json, sha256
from . import VARIANT
from . import spec as dancespec
from .hooks import Hooks


def default_out(sp):
    return sp.base_dir / "dance_runs"


def describe_assets(sp):
    """{役割: {path, sha256}}。素材が無ければ原因つきで止める。"""
    out = {}
    for role, rel in dancespec.asset_refs(sp.data).items():
        path = sp.resolve(rel)
        if not path.is_file():
            raise PipelineError(f"素材が見つかりません（{role}）: {rel}")
        out[role] = {"path": rel, "sha256": sha256(path)}
    return out


def _key(kind, sp, assets, extra, hooked=False):
    return fxruns.content_key_for(kind, {"spec": sp.data, "assets": {r: a["sha256"] for r, a in assets.items()},
                                         "engine": drawing("dance", hooked), **extra})


def _audio(ctx, start, n_frames):
    """write_video の audio 引数。fit・end_s・フェードの値が既定なら fx と同じ形。"""
    path = ctx.audio_path()
    if path is None:
        return None
    audio = ctx.spec.data["audio"]
    seconds = n_frames / ctx.fps
    plan = {"path": path, "start": audio["offset_s"] + start, "duration": seconds}
    if not path.is_file():
        raise PipelineError(f"音声が見つかりません: {audio['path']}")
    if audio["fit"] == "strict" and audio["end_s"] is None and audio["fade_in_s"] == dancespec.AUDIO_FADE_IN_S \
            and audio["fade_out_s"] == dancespec.AUDIO_FADE_OUT_S:
        return plan
    length = seconds if audio["end_s"] is None else min(seconds, audio["end_s"] - start)
    available = probe.media_seconds(path)
    remaining = seconds if available is None else available - plan["start"]
    if audio["fit"] == "pad":
        length = min(length, remaining)
    if length <= 0:
        return {**plan, "silent": True}
    # strict で素材が end_s まで届かないときは埋めない（足りないことを technical_pass で止める）
    pad = length < seconds and (audio["fit"] == "pad" or remaining >= length)
    return {**plan, "length": length, "fade_in": audio["fade_in_s"], "fade_out": audio["fade_out_s"], "pad": pad}


def _meter(say, total):
    """render の進み具合を約 5% ごとに知らせる関数を返す（say が None なら何もしない）。"""
    if say is None:
        return lambda done: None
    began = time.monotonic()
    every = max(1, round(total / 20))

    def report(done):
        if done % every == 0 or done == total:
            spent = time.monotonic() - began
            say(f"[dance] {done}/{total} コマ 経過 {spent:.1f} 秒 残り約 {spent / done * (total - done):.1f} 秒")
    return report


def _hooks_record(hooks):
    """hooks の {path, sha256}。ファイルが無ければ原因つきで止める（キャッシュの判定の前に読むので、Python はまだ実行しない）。"""
    if hooks is None:
        return None
    path = Path(hooks)
    if not path.is_file():
        raise PipelineError(f"hooks のファイルが見つかりません: {hooks}")
    return {"path": str(hooks), "sha256": sha256(path)}


def render_run(spec_path, start=0.0, duration=None, out=None, scale=1.0, force=False, progress=None, quiet=False, hooks=None, *,
               jobs=1, reuse_shots=False, encoding=None):
    """spec から dance.mp4 を描き、run として記録する。同じ入力で成功済みなら再利用する。hooks は仕上げの hooks ファイル（hooks.py）。
    jobs・reuse_shots は fx/segments.py（画素は変わらない）、encoding は encode_formats の設定。"""
    from .. import encode_formats
    from ..fx import outputs
    from ..fx import render as fxrender
    from ..fx import segments as fxsegments
    from . import compose, segments

    began = time.monotonic()
    say = progress or (lambda message: None)
    sp = dancespec.load_spec(spec_path)
    start, duration, n_frames = fxruns.resolve_interval(sp, start, duration)
    size = compose.scaled_size(sp, scale)
    assets = describe_assets(sp)
    libraries = fxrender.library_versions()
    fps = sp.data["output"]["fps"]
    finish = _hooks_record(hooks)
    output = encode_formats.resolve(encoding)
    key = _key("dance-render", sp, assets, {"start": start, "duration": duration, "frames": n_frames, "size": list(size),
                                            "scale": float(scale), "libraries": libraries, "hooks": finish and finish["sha256"],
                                            **({} if output is None else {"encoding": output.record()})}, finish is not None)
    out = (Path(out) if out else default_out(sp)).resolve()
    with fxruns.Session(out, key, "dance-render", "render.log", say=say, tag="[dance]", force=force) as session:
        if session.reused:
            return fxruns.summarize(session.reused_dir, session.reused, reused=True)
        run = session.run
        shutil.copyfile(sp.path, run.dir / "spec.json")
        run.manifest.update(
            spec=fxruns.spec_record(sp), assets=assets, engine=fxruns.engine_record(dance, "dance"), libraries=libraries,
            interval={"start": start, "duration": duration, "fps": fps, "frames": n_frames},
            output={"size": list(size), "scale": float(scale), "crf": sp.data["output"]["crf"]},
            variants={}, grid=None, warnings=[], hooks=finish)
        run.save()
        run.log(f"render start key={key} start={start:g} duration={duration:g} frames={n_frames} size={size[0]}x{size[1]}")
        ctx = compose.prepare(sp, scale, out, None if hooks is None else Hooks(hooks))
        try:
            run.manifest["warnings"] = list(ctx.warnings)
            run.manifest["analysis"] = [{"path": item["file"], "sha256": item["sha256"]} for item in ctx.analysis]
            for warning in ctx.warnings:
                run.log(f"warning: {warning}")
            atomic_json(run.dir / "timeline.json", compose.timeline_record(ctx, start, duration, n_frames))
            audio = _audio(ctx, start, n_frames)
            meter = _meter(None if quiet else progress, n_frames)

            def frames():
                for i in range(n_frames):
                    yield compose.frame(ctx, timeline.frame_time(i, fps, start))
                    meter(i + 1)

            drawer = None
            if jobs not in (None, 1) or reuse_shots:
                chunks, keys = segments.plan(ctx, assets, start, n_frames, {
                    "engine": drawing("dance", finish is not None), "size": list(size), "scale": float(scale), "libraries": libraries,
                    "hooks": finish and finish["sha256"]})
                opener = ("mv_pipeline.dance.segments", "open_source", {
                    "path": str(sp.path), "digest": sp.sha256, "scale": scale, "out": str(out),
                    "hooks": None if hooks is None else str(hooks), "start": start})
                drawer = fxsegments.Segments(opener, chunks, keys, size, out, f"dance:{sp.path.name}", jobs=jobs, reuse=reuse_shots,
                                             say=lambda text: say(f"[dance] {text}"))
            stream = frames() if drawer is None else fxsegments.metered(drawer.frames(), meter)
            item, _ = outputs.write(run, VARIANT, stream, size, fps, ctx.crf, n_frames, audio, output)
            if drawer is not None:
                run.manifest["segments"] = drawer.report
        finally:
            ctx.close()
        checks = item["checks"]
        run.manifest["variants"][VARIANT] = item
        run.save()
        run.log(f"{VARIANT}: {checks['frames']} frames technical_pass={checks['pass']} {checks['failures']}")
        say(f"[dance] {checks['frames']} フレーム（{item['render_seconds']:.1f} 秒）technical_pass={checks['pass']}")
        if not checks["pass"]:
            message = f"技術検査に失敗しました（{checks['failures']}）。詳細: {run.dir / 'manifest.json'}"
            run.finish(False, message)
            raise PipelineError(message)
        session.succeed()
    result = fxruns.summarize(run.dir, run.manifest, reused=False)
    result["timeline"] = str(run.dir / "timeline.json")
    result["seconds"] = round(time.monotonic() - began, 1)
    return result


def _visible(line, t):
    return line.start <= t < line.end


def _guides(image, ctx, t, mode):
    """UI 枠（赤）と字の箱（シアン。層名つき）、fit の地面の線（緑）、seams の pivot（黄の十字）を重ねた写しを返す。mode "all" は全行の箱を描く。"""
    import cv2

    out = image.copy()
    width, height = ctx.size
    thick = max(1, round(width / 540))
    for region in ctx.spec.data["lyrics"]["ui_regions"]:
        x0, y0, x1, y1 = region["box"]
        cv2.rectangle(out, (int(x0 * width), int(y0 * height)), (int(x1 * width) - 1, int(y1 * height) - 1), (255, 40, 40), 2)
    for line in ctx.lines:
        if mode == "all" or _visible(line, t):
            box = line.box_px
            cv2.rectangle(out, (box[0], box[1]), (max(box[0], box[2] - 1), max(box[1], box[3] - 1)), (40, 230, 255), thick)
            cv2.putText(out, line.layer, (box[0], max(12, box[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, (40, 230, 255), thick, cv2.LINE_AA)
    performer = ctx.spec.data["performer"]
    if performer["fit"] and performer["fit"]["ground"] != "none":
        y = int(round(performer["placement"]["anchor"][1] * height))
        cv2.line(out, (0, y), (width - 1, y), (60, 255, 90), thick)
    for pivot in ctx.camera.state(t).pivots:
        center = (int(round(pivot[0] * width)), int(round(pivot[1] * height)))
        cv2.drawMarker(out, center, (255, 230, 60), cv2.MARKER_CROSS, max(12, width // 30), thick)
    return out


def _flat(layers, size):
    """字の層を重ねた、黒い背景の uint8 の画。"""
    import numpy as np

    from ..fx.color import to_srgb8
    out = np.zeros((size[1], size[0], 3), np.float32)
    for _, color, alpha in layers:
        out = color + out * (1.0 - alpha[..., None])
    return to_srgb8(out)


def _layer_cells(ctx, t):
    """1 時刻の列「完成・stage・人物のアルファ・後ろの字・前の字」。"""
    import numpy as np

    from ..fx.color import to_srgb8
    from . import compose
    L = compose.layers(ctx, t)
    alpha = np.zeros((ctx.size[1], ctx.size[0]), np.float32) if L.performer is None else L.performer[1]
    mask = np.repeat((np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
    return [compose.compose_layers(ctx, L, t), to_srgb8(L.stage), mask, _flat(L.behind, ctx.size), _flat(L.front, ctx.size)]


def stills(spec_path, times, out=None, scale=1.0, guides=None, columns=4, layers=False, hooks=None):
    """指定時刻のフレームを並べたシートを <out>/stills-<key8>.png に書く。

    guides: None = 描かない / "visible" = UI 枠とその時刻に見えている行の箱 / "all" = 全行の箱。
    layers: True なら時刻ごとに 1 列で「完成・stage・人物のアルファ・後ろの字・前の字」を並べる。"""
    import numpy as np

    from ..fx import compare
    from ..fx import render as fxrender
    from . import compose

    began = time.monotonic()
    sp = dancespec.load_spec(spec_path)
    times = fxruns.resolve_times(sp, times)
    size = compose.scaled_size(sp, scale)
    assets = describe_assets(sp)
    finish = _hooks_record(hooks)
    key = _key("dance-stills", sp, assets, {"times": times, "size": list(size), "scale": float(scale), "guides": guides, "layers": layers,
                                            "hooks": finish and finish["sha256"], "libraries": fxrender.library_versions()}, finish is not None)
    out = (Path(out) if out else default_out(sp)).resolve()
    ctx = compose.prepare(sp, scale, out, None if hooks is None else Hooks(hooks))
    try:
        if layers:
            columns = 5
            cells = [cell for t in times for cell in _layer_cells(ctx, t)]
        else:
            cells = [compose.frame(ctx, t) for t in times]
        if guides and not layers:
            cells = [_guides(cell, ctx, t, guides) for cell, t in zip(cells, times)]
    finally:
        ctx.close()
    blank = np.zeros_like(cells[0])
    rows = [cells[i:i + columns] for i in range(0, len(cells), columns)]
    rows = [np.hstack(row + [blank] * (columns - len(row))) for row in rows]
    path = out / f"stills-{key[:8]}.png"
    compare.save_png_atomic(np.vstack(rows), path)
    return {"path": str(path), "times": times, "cell": list(size), "warnings": list(ctx.warnings),
            "seconds": round(time.monotonic() - began, 1)}
