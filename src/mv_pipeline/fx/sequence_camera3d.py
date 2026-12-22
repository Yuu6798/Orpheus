"""One still, multiple FX cuts -> the existing model3d-shot-plan/0.1 camera input.

Only the camera transfers. No hook, external program or network access is required.
What one 3D camera cannot carry stops the export, unless it is named in `allow`:
overlap (xfade and burn become a cut at the start of the incoming shot), images (other stills
of the same size), video (video shots of the same size) and depth (drop the per-pixel parallax,
keep the base plane). The summary lists every such reduction. Camera rotation becomes roll, and
bake_shake writes the shake cues into the keys; neither loses anything on the base plane.
The background plane and render.box_room share the source image's pixel coordinates.
"""

import json
import math
from contextlib import closing
from pathlib import Path

from PIL import Image

from ..creation import install_new_json
from ..io import PipelineError, sha256
from .sequence_cues import active_at
from .sequence_render import Context
from .sequence_spec import load_timeline
from .timeline import frame_count, frame_time

ALLOW = ("overlap", "images", "video", "depth")
EPSILON = 1e-9


def _still_size(image):
    try:
        with Image.open(image) as src:
            if src.getexif().get(274, 1) != 1 or getattr(src, "is_animated", False):
                raise PipelineError("camera3d: 向きが確定した静止画にしてください（EXIF 回転・アニメーションは未対応）")
            return src.size
    except (OSError, ValueError) as exc:
        raise PipelineError(f"camera3d: 基準画像を読めません: {image.name}") from exc


def _reference(timeline, allow=(), bake_shake=False):
    """Only one projection at each instant, on one physical plate. Returns [(source file, size)] per shot and the reductions."""
    sources, reduced, still = [], [], None

    def give_up(kind, message, reduction):
        if kind not in allow:
            raise PipelineError(f"camera3d: {message}（--allow {kind} なら、{reduction}）")
        reduced.append({"kind": kind, "shot": i, "how": reduction})
    if not bake_shake and any(cue["kind"] == "shake" for cue in timeline.data.get("cues", [])):
        raise PipelineError("camera3d: 画面全体を動かす shake は1台のカメラに移せません（--bake-shake なら、位置と寄りのキーに焼き込みます）")
    for i, (shot, spec) in enumerate(zip(timeline.data["shots"], timeline.specs, strict=True)):
        kind = shot["transition_in"]["type"]
        if kind in ("xfade", "burn"):
            give_up("overlap", f"shots[{i}] の {kind} では2台のカメラが重なります。別々に書き出してください", "入ってくるショットの始まりで切り替えます")
        if spec is None or spec.data["assets"].get("video"):
            give_up("video", f"shots[{i}] は動画です。同じ静止画のショットを指定してください", "動画の枠を基準の面とみなします")
            from ..dance.clips import video_size
            path = timeline.resolve(shot["video"]["path"]) if spec is None else spec.resolve(spec.data["assets"]["base"])
            sources.append((path, video_size(path)))
            continue
        path = spec.resolve(spec.data["assets"]["base"])
        if still is not None and path != still:
            give_up("images", f"shots[{i}] の基準画像が異なります。同じ画像の区間で分けてください", "同じ大きさの別の画像を、同じ面に置きます")
        still = path if still is None else still
        sources.append((path, _still_size(path)))
    if not sources:
        raise PipelineError("camera3d: ショットがありません")
    for i, (path, size) in enumerate(sources):
        if size != sources[0][1]:
            raise PipelineError(f"camera3d: shots[{i}] の素材 {size[0]}x{size[1]} が最初の {sources[0][1][0]}x{sources[0][1][1]} と違います。大きさを揃えてください")
    return sources, reduced


def _room(size, focal_px, center_px, origin_px, height_m):
    w, h = size
    focal = max(size) if focal_px is None else focal_px
    center = list(center_px) if center_px is not None else [w / 2, h / 2]
    origin = list(origin_px) if origin_px is not None else [w / 2, h * 0.9]
    if not all(math.isfinite(v) for v in (focal, height_m, *center, *origin)) or min(focal, height_m) <= 0:
        raise PipelineError("camera3d: 部屋の値は有限、--focal-px と --height-m は正の数にしてください")
    if origin[1] <= center[1]:
        raise PipelineError("camera3d: --origin-px の y は水平線（--center-px の y）より下にしてください")
    depth = focal * height_m / (origin[1] - center[1])
    if not 0 < depth < math.inf or not math.isfinite((origin[0] - center[0]) * depth / focal):
        raise PipelineError("camera3d: 床の位置を有限の座標に変換できません")
    return {"focal_px": focal, "center_px": center, "origin_px": origin, "camera_height": height_m, "scale": 1.0}


def _shaken(cues, size, t):
    """The shake cues at t as (zoom, dx, dy) on the output pixels (centre coordinates), in the order they are drawn."""
    from . import impact
    zoom, dx, dy = 1.0, 0.0, 0.0
    for cue in active_at(cues, t):
        if cue["kind"] == "shake":
            matrix = impact.shake_matrix(size, t, min(t, cue["at"]), duration=cue["duration_s"], **cue["options"])
            if matrix is not None:
                scale = float(matrix[0, 0])
                zoom, dx, dy = zoom * scale, dx * scale + float(matrix[0, 2]), dy * scale + float(matrix[1, 2])
    return zoom, dx, dy


def _sample(view, size, allow=(), shaken=(1.0, 0.0, 0.0)):
    if view.path.has_depth_motion and "depth" not in allow:
        raise PipelineError(f"camera3d: shots[{view.index}] は深度で画素ごとの移動量が変わります（--allow depth なら、視差を落として基準の面だけ写します）")
    w, h = size
    x0, y0 = view.point(0, 0)
    x1, y1 = view.point(1, 1)
    rx, ry = view.point(1, 0)
    turn = math.atan2(ry - y0, rx - x0)
    if abs(turn) > EPSILON:         # 回転を戻した座標で同じ照合をする（roll は画と逆に回す）
        cos, sin = math.cos(turn), math.sin(turn)
        x0, y0, x1, y1 = cos * x0 + sin * y0, cos * y0 - sin * x0, cos * x1 + sin * y1, cos * y1 - sin * x1
    # A single focal length cannot stretch just one axis. Balance the errors
    # at the corners when cover rounded the crop to the source pixel grid.
    zoom = ((x1 - x0) + (y1 - y0)) / (w + h)
    error = math.hypot(x1 - x0 - zoom * w, y1 - y0 - zoom * h) / 2
    if not math.isfinite(zoom) or zoom <= 0 or not math.isfinite(error) or error > 0.5:
        raise PipelineError(f"camera3d: shots[{view.index}] の投影差が 0.5 px を超えます。camera.frame=source、plate=full を試してください")
    # View is zero-based at pixel centres, model3d is zero-based at the edge.
    scale, dx, dy = shaken
    target = [p * scale + d + 0.5 for p, d in zip(view.point(0.5, 0.5), (dx, dy), strict=True)]
    key = {"move": [0, 0, 0], "anchor": [w / 2, h / 2], "at": target, "zoom": zoom * scale, "ease": "linear"}
    if abs(turn) > EPSILON:
        key["roll"] = -math.degrees(turn)
    return key, error * scale


def _section(index, first, keys, fps):
    count = len(keys)
    if all(key == keys[0] for key in keys):
        keys = keys[:1]
    else:
        for i, key in enumerate(keys):
            key["u"] = i / count
    return {"name": f"shot-{index + 1}", "until": frame_time(first + count, fps), "keys": keys}


def build(timeline, *, focal_px=None, center_px=None, origin_px=None, height_m=1.0, motion_fps=None, frame0=1.0, allow=(), bake_shake=False):
    unknown = sorted(set(allow) - set(ALLOW))
    if unknown:
        raise PipelineError(f"camera3d: allow は {ALLOW} から選んでください: {unknown}")
    sources, reduced = _reference(timeline, allow, bake_shake)
    source, size = sources[0]
    room = _room(size, focal_px, center_px, origin_px, height_m)
    fps = timeline.data["output"]["fps"]
    motion_fps = fps if motion_fps is None else motion_fps
    if not math.isfinite(motion_fps) or motion_fps <= 0 or not math.isfinite(frame0):
        raise PipelineError("camera3d: --motion-fps は正の有限値、--frame0 は有限値にしてください")
    count = frame_count(timeline.data["duration_s"], fps)
    if not math.isfinite(frame0 + motion_fps * frame_time(count, fps)):
        raise PipelineError("camera3d: 動きのコマ番号が有限の範囲を超えています")
    sections, keys = [], []
    first, worst, flattened = 0, 0.0, []
    with closing(Context(timeline)) as ctx:
        for i in range(count):
            view = ctx.view_at(frame_time(i, fps))
            if view.index != len(sections):
                if view.index != len(sections) + 1 or not keys:
                    raise PipelineError(f"camera3d: shots[{len(sections)}] に出力コマがありません")
                sections.append(_section(len(sections), first, keys, fps))
                first, keys = i, []
            shaken = _shaken(timeline.data["cues"], ctx.size, frame_time(i, fps)) if bake_shake and timeline.data.get("cues") else (1.0, 0.0, 0.0)
            key, error = _sample(view, size, allow, shaken)
            if view.path.has_depth_motion and view.index not in flattened:
                flattened.append(view.index)
            worst = max(worst, error)
            keys.append(key)
        sections.append(_section(len(sections), first, keys, fps))
        if len(sections) != len(timeline.specs):
            raise PipelineError(f"camera3d: shots[{len(sections)}] に出力コマがありません")
        plan = {"schema_version": "model3d-shot-plan/0.1", "fps": fps, "frames": count,
                "room": room, "camera": {"resolution": list(ctx.size)},
                "dance": {"fps": motion_fps, "frame0": frame0}, "shots": sections}
        summary = {"frames": count, "fps": fps, "shots": len(sections), "source_size": list(size),
                   "source_sha256": sha256(source), "max_projection_error_px": worst, "warnings": ctx.warnings}
        reduced += [{"kind": "depth", "shot": i, "how": "深度の視差を落とし、基準の面だけを写します"} for i in flattened]
        if reduced:
            summary["reduced"] = reduced
        if len({path for path, _ in sources}) > 1:
            summary["sources"] = [{"shot": i, "file": path.name, "sha256": sha256(path)} for i, (path, _) in enumerate(sources)]
    return plan, summary


def create(path, out, **options):
    """Protect both source material and any manually edited 3D plan."""
    out = Path(out)
    if out.suffix.lower() != ".json" or out.is_symlink():
        raise PipelineError("camera3d: --out には新しい .json ファイルを指定してください")
    plan, summary = build(load_timeline(path), **options)
    status = "written"
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
            # Do not treat a manually edited boolean as the number 0 or 1.
            same = json.dumps(previous, sort_keys=True) == json.dumps(plan, sort_keys=True)
        except (ValueError, OSError):
            same = False
        if not same:
            raise PipelineError(f"camera3d: {out.name} は既にあります。別の --out を指定してください")
        status = "unchanged"
    else:
        install_new_json(out, plan)
    return {**summary, "status": status, "out": str(out)}
