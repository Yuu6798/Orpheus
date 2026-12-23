"""1 フレームの合成。公開の入口は api.py。

    ctx = prepare(spec, scale=1.0)        # ステージ・字・人物の配置。描画サイズごとに 1 回
    L = layers(ctx, t)                    # 層（FrameLayers）。hooks を掛ける前
    img = compose_layers(ctx, L, t)       # uint8 (H, W, 3) RGB。frame(ctx, t) と同じバイト列。同じ ctx・t なら同じバイト列

重ね順は 背景ステージ → behind の字 → 人物 → フラッシュ → front の字。カメラはステージと人物に掛かる。字は follow_camera の行だけカメラに乗る。
カメラの式は camera.py。ブレは seams の窓の中だけで、カメラに乗る層ごとに変換をずらして平均する。
合成は線形光の float32 で行い、最後に 1 回だけ sRGB の uint8 へ戻す。spec に look があれば fx と同じ look.apply で仕上げる。
"""
import math
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..fx import look as fxlook
from ..fx import timeline
from ..fx.color import color_to_linear, from_srgb_float, to_linear, to_srgb8, to_srgb_float
from ..fx.spec import scaled_size  # fx の render と同じもの（runs もここから読む）
from ..io import PipelineError, sha256
from . import SCHEMA_V01
from . import beats as dancebeats
from . import fit as dancefit
from . import key as dancekey
from . import lyrics as dancelyrics
from .camera import Camera, is_identity
from .camera import camera_matrix as camera_matrix
from .clips import KNOWN_MATRICES, Source, Timeline, check_replacements, smoothstep
from .spec import Spec

FRAME_FIELDS = ["t", "clip", "source_frame", "blend", "zoom", "cx", "cy", "rotate", "shake_x", "shake_y", "blur"]
PLACEMENT_FIELDS = ["p_a", "p_b", "p_tx", "p_c", "p_d", "p_ty"]


@dataclass
class Context:
    spec: Spec
    size: tuple
    stage: "Stage"
    clips: Timeline
    place: list                      # clip ごとの配置（_placement）
    lines: list
    warnings: list = field(default_factory=list)
    flashes: list = field(default_factory=list)
    analysis: list = field(default_factory=list)     # fit の解析の記録（clip ごと。fit を使わない clip は含まない）
    stills: dict = field(default_factory=dict)       # 静止画クリップの切り抜き（clip 番号 -> 色・アルファ）
    camera: object = None            # camera.Camera
    text: dict = field(default_factory=dict)         # z -> [(層名, Line の列)]（層を書いた順）
    hooks: object = None             # hooks.Hooks
    look: object = None              # fx.look.Look
    rows: dict | None = None         # 動画のパス -> 足元と中心の列（fit.rows_for）。hooks を使うか rows=True のときだけ

    @property
    def fps(self):
        return self.spec.data["output"]["fps"]

    @property
    def crf(self):
        return self.spec.data["output"]["crf"]

    @property
    def duration(self):
        return self.spec.data["duration_s"]

    def audio_path(self):
        audio = self.spec.data["audio"]
        return self.spec.resolve(audio["path"]) if audio else None

    def close(self):
        try:
            self.clips.close()
        finally:
            self.stage.close()


def _cover(image, size):
    """uint8 RGB を size へ cover で中央に合わせる。余る側を切る。"""
    width, height = size
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    new = (max(width, int(math.ceil(w * scale))), max(height, int(math.ceil(h * scale))))
    resized = cv2.resize(image, new, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (new[0] - width) // 2, (new[1] - height) // 2
    return resized[y0:y0 + height, x0:x0 + width]


class Stage:
    """ステージ。静止画か動画で、at(t) は線形 float32 (H, W, 3)。読み出しは人物と同じく前方向だけ。"""

    def __init__(self, spec, size):
        stage = spec.data["stage"]
        self.config, self.size, self.source, self.index, self.image = stage, size, None, None, None
        path = spec.resolve(stage["path"])
        if stage["kind"] == "image":
            if not path.is_file():
                raise PipelineError(f"ステージの画像が見つかりません: {stage['path']}")
            with Image.open(path) as image:
                self.image = to_linear(_cover(np.asarray(image.convert("RGB")), size))
        else:
            if not path.is_file():
                raise PipelineError(f"ステージの動画が見つかりません: {stage['path']}")
            self.source = Source(path)
            try:
                self.frames = self.source.count()
            except BaseException:
                self.source.close()
                raise

    def frame_number(self, t):
        """ショット時刻 t のステージのフレーム番号。loop なら折り返し、loop でなければ最後を保つ。"""
        if self.source is None:
            return 0  # A still stage always shows its only frame.
        number = int(math.floor((self.config["source_start"] + t) * self.source.fps + 1e-6))
        return number % self.frames if self.config["loop"] else max(0, min(number, self.frames - 1))

    def at(self, t):
        if self.source is None:
            return self.image
        number = self.frame_number(t)
        if number != self.index:
            self.index, self.image = number, to_linear(_cover(self.source.read(number), self.size))
        return self.image

    def close(self):
        if self.source is not None:
            self.source.close()


def _placement(spec, clip, source, size, analysis=None):
    """1 クリップの縮尺と、縮尺後の左上の出力座標。height は元動画の高さが画面の高さの何倍かを表す。

    analysis があれば fit で合わせる。xs・ys は元のフレームごとの左上（固定なら None で x・y を使う）。"""
    performer = spec.data["performer"]
    place, fit = performer["placement"], performer["fit"]
    width, height = size
    scale = place["height"] * height / source.height
    if analysis is not None and fit["mode"] == "body":
        scale = fit["body_height"] * height / analysis["p90_height"]
    scale *= clip["placement"]["scale"]
    new = (max(2, int(round(source.width * scale))), max(2, int(round(source.height * scale))))
    flip = place["flip_x"] != clip["placement"]["flip_x"]
    pivot_x = 1.0 - place["pivot"][0] if flip else place["pivot"][0]    # 反転しても元動画の同じ点を anchor に合わせる
    x = place["anchor"][0] * width - pivot_x * new[0]
    y = place["anchor"][1] * height - place["pivot"][1] * new[1]
    xs = ys = None
    if analysis is not None:
        sx, sy = new[0] / source.width, new[1] / source.height
        center = lambda value: place["anchor"][0] * width - sx * (source.width - value if flip else value)  # noqa: E731
        if fit["x"] == "median":
            x = center(analysis["median_cx"])
        elif fit["x"] == "track":
            xs = center(np.asarray(analysis["cx"], dtype=np.float64))
        if fit["ground"] == "median":
            y = place["anchor"][1] * height - sy * analysis["median_foot"]
        elif fit["ground"] == "lock":
            ys = place["anchor"][1] * height - sy * np.asarray(analysis["ground"], dtype=np.float64)
    dx, dy = clip["placement"]["offset"][0] * width, clip["placement"]["offset"][1] * height
    return {"scale": scale, "size": new, "x": x + dx, "y": y + dy, "flip": flip, "source": (source.width, source.height),
            "xs": None if xs is None else xs + dx, "ys": None if ys is None else ys + dy}


def _origin(place, number):
    """元のフレーム番号 number のときの、縮尺後の左上の出力座標。"""
    x = place["x"] if place["xs"] is None else float(place["xs"][min(number, len(place["xs"]) - 1)])
    y = place["y"] if place["ys"] is None else float(place["ys"][min(number, len(place["ys"]) - 1)])
    return x, y


def shift_at(clip, t):
    """clip の shift の時刻 t での (dx, dy, ds)。dx・dy は出力の正規化座標、ds は倍率の差。式は非公開の制作のずらしと同じ。"""
    dx = dy = ds = 0.0
    for shift in clip["shift"]:
        full, ease = shift["t"], shift["ease"]
        if ease < full:
            w = 1.0 if t >= full else smoothstep((t - ease) / (full - ease))
        else:
            w = 1.0 if t <= full else 1.0 - smoothstep((t - full) / (ease - full))
        dx += shift["offset"][0] * w
        dy += shift["offset"][1] * w
        ds += shift["scale"] * w
    return dx, dy, ds


def shift_matrix(ctx, index, number, t):
    """clip index の時刻 t の shift を、カメラの前の画面の画素の番号での 3×3 にする。効いていなければ None。
    足元の点（cx_med と足元の列。画素の番号）を中心に 1 + ds 倍して、offset だけ動かす。"""
    clip = ctx.clips.clips[index]
    if not clip["shift"]:
        return None
    dx, dy, ds = shift_at(clip, t)
    if dx == 0 and dy == 0 and ds == 0:
        return None
    move = (dx * ctx.size[0], dy * ctx.size[1])
    if ds == 0:
        return np.array([[1.0, 0.0, move[0]], [0.0, 1.0, move[1]], [0.0, 0.0, 1.0]])
    rows = ctx.rows[clip["path"]]
    n = int(min(max(number, 0), rows["frames"] - 1))
    place = np.asarray(placement_matrix(ctx.place[index], n), dtype=np.float64)
    qx, qy = place[:, :2] @ np.array([rows["cx_med"] + 0.5, rows["ground"][n] + 0.5]) + place[:, 2] - 0.5
    k = 1.0 + ds
    return np.array([[k, 0.0, qx - k * qx + move[0]], [0.0, k, qy - k * qy + move[1]], [0.0, 0.0, 1.0]])


def clip_matrix(ctx, index, number, t):
    """placement_matrix に時刻 t の shift を掛けたもの（画素の端を基準にした座標。元→カメラの前の画面）。"""
    place = placement_matrix(ctx.place[index], number)
    shift = shift_matrix(ctx, index, number, t)
    if shift is None:
        return place
    k = shift[0][0]
    edge = np.array([[k, 0.0, shift[0][2] + 0.5 * (1.0 - k)], [0.0, k, shift[1][2] + 0.5 * (1.0 - k)], [0.0, 0.0, 1.0]])
    return (edge @ np.vstack([np.asarray(place, dtype=np.float64), [0.0, 0.0, 1.0]]))[:2].tolist()


def placement_matrix(place, number):
    """元動画の画素 → カメラの前の画面の画素の 2×3（左右反転を含む）。"""
    x, y = _origin(place, number)
    sx, sy = place["size"][0] / place["source"][0], place["size"][1] / place["source"][1]
    if place["flip"]:
        return [[-sx, 0.0, x + place["size"][0]], [0.0, sy, y]]
    return [[sx, 0.0, x], [0.0, sy, y]]


def _fit_analysis(spec, clips, out):
    """{path: (解析の結果, キャッシュのパス)}。fit を使わない spec では空。"""
    performer = spec.data["performer"]
    fit = performer["fit"]
    if fit is None or (fit["mode"] == "frame" and fit["x"] == "none" and fit["ground"] == "none"):
        return {}
    found = {}
    for clip in performer["clips"]:
        if clip["fit"] and clip["path"] not in found:
            found[clip["path"]] = dancefit.load(clips.sources[clip["path"]], sha256(spec.resolve(clip["path"])),
                                                performer["key"], fit, out, clips.replacements.skipped(clip["path"]))
    return found


def _used_ranges(spec, clips):
    """{動画のパス: [出る元のコマの最小, 最大]}（blend の窓の前のクリップも数える）。"""
    fps = spec.data["output"]["fps"]
    found = {}
    for k in range(timeline.frame_count(spec.data["duration_s"], fps)):
        for index, number, _ in clips.mapping(timeline.frame_time(k, fps)):
            low, high = found.get(clips.clips[index]["path"], (number, number))
            found[clips.clips[index]["path"]] = (min(low, number), max(high, number))
    return found


def _rows(spec, clips, out):
    """({動画のパス: 足元と中心の列}, warnings)。fit の有無にかかわらず全クリップで測る（測定は内容と設定でキャッシュする）。

    どのコマにも人物が測れない動画（全部を replace_frames で差し替えた・key が合わない）は列を作らない（その clip の body は
    None）。列は hooks に渡す手がかりなので、作れなくても描画は止めず、warnings に残す。"""
    performer = spec.data["performer"]
    settings = performer["rows"]
    used = _used_ranges(spec, clips)
    rows, notes = {}, []
    for path, source in clips.sources.items():
        measured, file = dancefit.load_rows(source, sha256(spec.resolve(path)), performer["key"], settings["analysis_scale"], out,
                                            clips.replacements.skipped(path))
        if all(value is None for value in measured["bottom"]):
            notes.append(f"performer.rows: {path} はどのコマにも人物を測れない（全部を replace_frames で差し替えたか、key が合わない）ので、"
                         f"足元と中心の列を作りません（その clip の body は None）")
            continue
        last = measured["frames"] - 1
        low, high = used.get(path, (0, last))
        rows[path] = {**dancefit.rows_for(measured, [min(low, last), min(high, last)], settings), "file": f"analysis/{file.name}"}
    return rows, notes


def prepare(spec, scale=1.0, out=None, hooks=None, rows=None):
    """out は fit の解析のキャッシュを置く場所（既定は spec の隣の dance_runs）。hooks は hooks.Hooks。
    rows は足元と中心の列を作るか（既定は hooks を使うときだけ）。作らなければ描く絵は 0.3 の前と同じ。"""
    size = scaled_size(spec, scale)
    with ExitStack() as cleanup:
        stage = Stage(spec, size)
        cleanup.callback(stage.close)
        clips = Timeline(spec)
        cleanup.callback(clips.close)
        replace_warnings = check_replacements(clips)
        out_dir = Path(out) if out else spec.base_dir / "dance_runs"
        analysis = _fit_analysis(spec, clips, out_dir)
        scaled = [clip["path"] for clip in spec.data["performer"]["clips"] if any(shift["scale"] != 0 for shift in clip["shift"])]
        wanted = (hooks is not None if rows is None else rows) or bool(scaled)            # shift の倍率の中心に足元の列が要る
        body_rows, rows_warnings = _rows(spec, clips, out_dir) if wanted else (None, [])
        missing = sorted({path for path in scaled if body_rows is None or path not in body_rows})
        if missing:
            raise PipelineError(f"dance spec: shift の scale は足元の点を中心に掛けるので足元の列が要りますが、{missing} はどのコマにも"
                                "人物を測れません（全部を replace_frames で差し替えたか、key が合わない）")
        place = [_placement(spec, clip, clips.sources[clip["path"]], size, analysis[clip["path"]][0] if clip["fit"] and clip["path"] in analysis else None)
                 for clip in clips.clips]
        lines, text_warnings = dancelyrics.prepare(spec.data, spec.resolve, size)
        warnings = list(spec.warnings) + replace_warnings + rows_warnings + text_warnings
        for source in (*clips.sources.values(), stage.source):
            if isinstance(source, Source) and source.matrix not in KNOWN_MATRICES:
                warnings.append(f"{source.path.name}: 色の行列のタグ（{source.matrix or 'なし'}）から行列を決められないので BT.601 として読みます。"
                                "BT.709 で作った動画なら色がずれます")
        sizes = {(s.width, s.height) for s in clips.sources.values()}
        if len(sizes) > 1 and not analysis:
            warnings.append(f"performer: 人物動画の寸法がそろっていません {sorted(sizes)}（切れ目で人物の大きさが変わることがあります）")
        flashes = [{**f, "linear": color_to_linear(f["color"]), "display": np.asarray(f["color"], dtype=np.float32) / 255.0}
                   for f in spec.data["flashes"]]
        records = [dancefit.record(path, *found) for path, found in analysis.items()]
        camera = Camera(spec.data["camera"], size, spec.data["output"]["fps"])
        layers = spec.data["lyrics"]["layers"]
        text = {z: [(layer["name"], [line for line in lines if line.layer == layer["name"]]) for layer in layers if layer["z"] == z]
                for z in ("behind", "front")}
        look = fxlook.prepare(spec.data["look"], size, spec.data["output"]["fps"], spec.resolve) if spec.data["look"] is not None else None
        ctx = Context(spec, size, stage, clips, place, lines, warnings, flashes, records, camera=camera, text=text, hooks=hooks, look=look,
                      rows=body_rows)
        if hooks is not None:
            hooks.prepare(ctx)
        cleanup.pop_all()  # The caller now owns the readers via Context.close().
        return ctx


# ---- 1 フレーム ---------------------------------------------------------------

_is_identity = is_identity


def camera_state(camera, t, size=(16, 16), fps=24.0):
    """時刻 t の (zoom, center, rotate_deg)。seams まで含めた値（アクセント・揺れは含む）。"""
    state = Camera(camera, size, fps).state(t)
    return state.zoom * state.seam_zoom, state.center, state.rotate + state.seam_rotate


def _warp_stage(ctx, image, matrix):
    return cv2.warpAffine(image, matrix.astype(np.float32), ctx.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _stage_view(ctx, t, state, samples):
    """カメラ・視差・ブレを掛けたステージ。動かないときは素材の配列そのものを返すので、書き換えない。
    hooks の backdrop はカメラの前に掛ける（ステージのセットを、人物と同じくカメラで動く画面に描くため）。"""
    image, parallax = ctx.stage.at(t), ctx.spec.data["stage"]["parallax"]
    if ctx.hooks is not None:
        image = ctx.hooks.backdrop(image, t, ctx)
    if samples:
        return sum(_warp_stage(ctx, image, ctx.camera.matrix(item, parallax)) for item in samples) / np.float32(len(samples))
    matrix = ctx.camera.matrix(state, parallax)
    return image if is_identity(matrix) else _warp_stage(ctx, image, matrix)


def _cut(ctx, index, image):
    """clip index の 1 枚を緑抜きして配置の大きさにした (前乗算の線形色, アルファ)。静止画は 1 回だけ作る。"""
    if index in ctx.stills:
        return ctx.stills[index]
    place = ctx.place[index]
    color, alpha = dancekey.cutout(image, ctx.spec.data["performer"]["key"])
    method = cv2.INTER_AREA if place["scale"] < 1 else cv2.INTER_LINEAR
    color = cv2.resize(color, place["size"], interpolation=method)
    alpha = cv2.resize(alpha, place["size"], interpolation=method)
    if place["flip"]:
        color, alpha = color[:, ::-1].copy(), alpha[:, ::-1].copy()
    if ctx.clips.clips[index]["kind"] == "image":
        ctx.stills[index] = color, alpha
    return color, alpha


def _warped(ctx, color, alpha, x, y, matrix, shift=None):
    camera = np.vstack([matrix, [0.0, 0.0, 1.0]])
    origin = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64)
    full = camera @ origin if shift is None else camera @ shift @ origin
    warp = full[:2].astype(np.float32)
    color = cv2.warpAffine(color, warp, ctx.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha = cv2.warpAffine(alpha, warp, ctx.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return color, alpha


def _placed(ctx, shown, matrices, t):
    """1 つの素材を画面に置く。matrices が複数ならブレで、前乗算の色とアルファを平均する。shift はカメラの前に掛ける。"""
    color, alpha = _cut(ctx, shown.index, shown.image)
    x, y = _origin(ctx.place[shown.index], shown.frame)
    shift = shift_matrix(ctx, shown.index, shown.frame, t)
    if len(matrices) == 1:
        return _warped(ctx, color, alpha, x, y, matrices[0], shift)
    placed = [_warped(ctx, color, alpha, x, y, matrix, shift) for matrix in matrices]
    count = np.float32(len(placed))
    return sum(item[0] for item in placed) / count, sum(item[1] for item in placed) / count


def _performer(ctx, t, matrix, samples=()):
    """人物の (前乗算の線形色, アルファ) を画面の大きさで返す。人物のいない時刻は None。blend の窓では 2 本を重ねる。"""
    shown = ctx.clips.shown(t)
    if not shown:
        return None
    matrices = [ctx.camera.matrix(item) for item in samples] or [matrix]
    if len(shown) == 1:
        return _placed(ctx, shown[0], matrices, t)
    (old_color, old_alpha), (new_color, new_alpha) = [_placed(ctx, item, matrices, t) for item in shown]
    weight = np.float32(shown[1].weight)
    return old_color + (new_color - old_color) * weight, old_alpha + (new_alpha - old_alpha) * weight


def flash_level(flash, t, fps):
    """時刻 t の 1 つのフラッシュの強さ。効いていなければ None。

    curve_frames: t にいちばん近い出力のコマと、フラッシュの t にいちばん近いコマの差で表を引く（strength × levels）。
    それ以外: strength × exp(−経過/decay_s) を 5·decay_s の間。snap peak は半コマ前から山の値で光る（経過は 0 で数える）。"""
    curve = flash["curve_frames"]
    if curve is not None:
        k = dancebeats.nearest_frame(t, fps) - dancebeats.nearest_frame(flash["t"], fps) - curve["offset"]
        return float(flash["strength"] * curve["levels"][k]) if 0 <= k < len(curve["levels"]) else None
    age = t - flash["t"]
    lead = 0.5 / fps if flash["snap"] == "peak" else 0.0
    if -lead <= age < 5 * flash["decay_s"]:
        return float(flash["strength"] * math.exp(-max(age, 0.0) / flash["decay_s"]))
    return None


def _active_flashes(ctx, t):
    """時刻 t に効いているフラッシュの [(強さ, 色, mode)]。色は lerp_linear なら線形、add_display なら表示用の値 0..1。
    同じ欄（at で展開したもの）の重なりはコマごとに強い方だけ、別の欄は順に重ねる。"""
    active = {}
    for flash in ctx.flashes:
        strength = flash_level(flash, t, ctx.fps)
        if strength is None or (flash["entry"] in active and active[flash["entry"]][0] >= strength):
            continue
        active[flash["entry"]] = (strength, flash["display"] if flash["mode"] == "add_display" else flash["linear"], flash["mode"])
    return list(active.values())


def _flash(out, strength, color, mode):
    if mode == "add_display":
        return from_srgb_float(to_srgb_float(out) + color * np.float32(strength))
    return out + (color - out) * strength


def _following(ctx, line, t, dt, matrix, samples):
    """カメラに乗る行の (前乗算の線形色, アルファ)。"""
    color = np.zeros((ctx.size[1], ctx.size[0], 3), np.float32)
    alpha = np.zeros((ctx.size[1], ctx.size[0]), np.float32)
    dancelyrics.draw(color, line, t, dt, alpha)
    matrices = [ctx.camera.matrix(item) for item in samples] or [matrix]
    warped = [_warped(ctx, color, alpha, 0.0, 0.0, item) for item in matrices]
    count = np.float32(len(warped))
    return sum(item[0] for item in warped) / count, sum(item[1] for item in warped) / count


def _over(out, color, alpha):
    return color + out * (1.0 - alpha[..., None])


class TextLayer:
    """字の 1 層。(層名, 色, アルファ) に展開できる。全画面の色とアルファは展開したときだけ作り、合成では直接描く
    （描画の速さと、0.1 と同じ浮動小数の演算の順を保つため）。"""

    def __init__(self, ctx, name, lines, t, dt, matrix, samples):
        self.ctx, self.name, self.lines = ctx, name, lines
        self.t, self.dt, self.matrix, self.samples = t, dt, matrix, samples
        self.flat = None

    def paint(self, out):
        """out（書き換えてよい配列）に字を描いた配列を返す。"""
        for line in self.lines:
            if line.follow_camera:
                out = _over(out, *_following(self.ctx, line, self.t, self.dt, self.matrix, self.samples))
            else:
                dancelyrics.draw(out, line, self.t, self.dt)
        return out

    def _flatten(self):
        if self.flat is None:
            height, width = self.ctx.size[1], self.ctx.size[0]
            color, alpha = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
            for line in self.lines:
                if line.follow_camera:
                    over_color, over_alpha = _following(self.ctx, line, self.t, self.dt, self.matrix, self.samples)
                    color, alpha = _over(color, over_color, over_alpha), over_alpha + alpha * (1.0 - over_alpha)
                else:
                    dancelyrics.draw(color, line, self.t, self.dt, alpha)
            self.flat = color, alpha
        return self.flat

    def __iter__(self):
        return iter((self.name, *self._flatten()))

    def __getitem__(self, index):
        return tuple(self)[index]

    def __len__(self):
        return 3


def _paint(out, layer):
    if isinstance(layer, TextLayer):
        return layer.paint(out)
    return _over(out, layer[1], layer[2])


@dataclass
class FrameLayers:
    """1 フレームの層（hooks を掛ける前）。すべて float32・線形・出力の大きさで、色は前乗算。

    stage: カメラ・視差・ブレを掛けた後のステージ。書き換えない。
    behind / front: [(層名, 色, アルファ)]。その時刻に見えている層だけ。
    performer: (色, アルファ)。人物のいない時刻は None。
    performer_info: clip・source_frame・placement（元→画面、カメラの前の 2×3）・camera（2×3）・blend（重み。窓の外は None）。人物のいない時刻は None。
    flashes: [(強さ, 色, mode)]。camera: zoom・center・rotate・shake・seams・matrix。
    """
    t: float
    frame_index: int
    stage: np.ndarray
    behind: list
    front: list
    performer: object
    performer_info: object
    flashes: list
    camera: dict


def _text_layers(ctx, z, t, dt, matrix, samples):
    visible = [(name, [line for line in lines if line.start <= t < line.end]) for name, lines in ctx.text[z]]
    return [TextLayer(ctx, name, lines, t, dt, matrix, samples) for name, lines in visible if lines]


def body_info(ctx, index, number, matrix, t):
    """clip index の元のコマ number の足元と中心を、出力の画素（カメラの後）で返す。列が無ければ None。

    feet: 足元の列（ground）と clip の中心の中央値（cx_med）の点。bottom: このコマの最下の行と x の中央値の点。
    scale: 元動画の 1 画素が出力の何画素か（配置の縮尺 × カメラの倍率）。source: 元動画の画素での値。
    座標は画素の番号（画素の中心が整数。img[y, x] で塗れる）。人物の描き方（縮尺して左右反転し、貼ってカメラを掛ける）と同じ対応にする。
    placement_matrix は画素の端を基準にした座標なので、元の画素の中心（番号 + 0.5）を写してから 0.5 を引く。"""
    clip = ctx.clips.clips[index]
    rows = None if ctx.rows is None else ctx.rows.get(clip["path"])
    if rows is None:
        return None
    n = int(min(max(number, 0), rows["frames"] - 1))
    place = np.asarray(clip_matrix(ctx, index, n, t), dtype=np.float64)       # shift を含む
    camera = np.asarray(matrix, dtype=np.float64)
    total = camera[:, :2] @ place[:, :2]

    def screen(x, y):
        before = place[:, :2] @ np.array([x + 0.5, y + 0.5]) + place[:, 2] - 0.5      # カメラの前の画面の画素の番号
        return [float(v) for v in camera[:, :2] @ before + camera[:, 2]]

    source = {"frame": n, "ground": float(rows["ground"][n]), "bottom": float(rows["bottom"][n]), "cx": float(rows["cx"][n]),
              "cx_med": rows["cx_med"]}
    return {"feet": screen(source["cx_med"], source["ground"]), "bottom": screen(source["cx"], source["bottom"]),
            "scale": float(np.sqrt(abs(np.linalg.det(total)))), "source": source}


def layers(ctx, t):
    """時刻 t の層を作る。"""
    dt = 1.0 / ctx.fps
    state = ctx.camera.state(t)
    samples = ctx.camera.blur_states(t)
    matrix = ctx.camera.matrix(state)
    view = ctx.camera.view(state)
    mapped = ctx.clips.mapping(t)
    info = None
    if mapped:
        index, number, weight = mapped[-1]
        info = {"clip": index, "source_frame": number, "placement": clip_matrix(ctx, index, number, t), "camera": matrix.tolist(),
                "blend": weight if len(mapped) == 2 else None, "body": body_info(ctx, index, number, matrix, t)}
    return FrameLayers(t, int(round(t * ctx.fps)), _stage_view(ctx, t, state, samples), _text_layers(ctx, "behind", t, dt, matrix, samples),
                       _text_layers(ctx, "front", t, dt, matrix, samples), _performer(ctx, t, matrix, samples), info, _active_flashes(ctx, t),
                       {"zoom": view.total_zoom, "center": view.center, "rotate": view.total_rotate, "shake": view.shake,
                        "seams": view.seams, "matrix": matrix.tolist()})


def compose_layers(ctx, L, t):
    """層を重ねて uint8 (H, W, 3) RGB にする。順は stage → behind → performer → flashes → front → look。"""
    hooks = ctx.hooks
    out = L.stage if hooks is None else hooks.image("stage", L.stage, t, ctx, L)
    if out is L.stage:
        out = out.copy()
    for layer in L.behind:
        out = _paint(out, layer)
    if hooks is not None:
        out = hooks.image("behind", out, t, ctx, L)
    if L.performer is not None:
        color, alpha = L.performer if hooks is None else hooks.performer(*L.performer, t, ctx, L)
        out = _over(out, color, alpha)
    for flash in L.flashes:
        out = _flash(out, *flash)
    if hooks is not None:
        out = hooks.image("front", out, t, ctx, L)
    for layer in L.front:
        out = _paint(out, layer)
    if hooks is not None:
        out = hooks.image("final", out, t, ctx, L)
    return fxlook.apply(ctx.look, out, t) if ctx.look is not None else to_srgb8(out)


def frame(ctx, t):
    """時刻 t の 1 フレームを uint8 (H, W, 3) RGB で返す。"""
    return compose_layers(ctx, layers(ctx, t), t)


def performer_at(ctx, t):
    """人物だけを作る（gate の字と顔の検査用）。"""
    state = ctx.camera.state(t)
    return _performer(ctx, t, ctx.camera.matrix(state), ctx.camera.blur_states(t))


def _frame_row(ctx, t, fitted):
    """timeline の frames の 1 行。hooks に関わらず spec だけから決まる値。"""
    shown = ctx.clips.mapping(t)
    state = ctx.camera.state(t)
    view = ctx.camera.view(state)
    last = shown[-1] if shown else None
    row = [round(t, 5), None if last is None else last[0], None if last is None else last[1],
           None if len(shown) < 2 else round(shown[-1][2], 5), round(view.total_zoom, 6), round(view.center[0], 6), round(view.center[1], 6),
           round(view.total_rotate, 5), round(view.shake[0], 3), round(view.shake[1], 3), len(ctx.camera.blur_states(t))]
    if fitted:
        matrix = clip_matrix(ctx, last[0], last[1], t) if last else None
        row += [round(v, 4) for r in matrix for v in r] if matrix else [None] * len(PLACEMENT_FIELDS)
    return row


def timeline_record(ctx, start=0.0, duration=None, frames=None):
    """run に残す timeline.json の中身。`mv gate check` はこれを読む（描画の入力ではない）。spec だけから作るので、hooks で時刻と構造は変わらない。"""
    data, (width, height) = ctx.spec.data, ctx.size
    norm = lambda b: [round(b[0] / width, 5), round(b[1] / height, 5), round(b[2] / width, 5), round(b[3] / height, 5)]  # noqa: E731
    length = ctx.duration - start if duration is None else duration
    count = timeline.frame_count(ctx.duration - start, ctx.fps) if frames is None else frames
    record = {
        "schema_version": "dance-timeline/0.1",
        "size": [width, height], "fps": ctx.fps, "duration_s": ctx.duration,
        "interval": {"start": start, "duration": length, "frames": count},
        "lyric_fade": "inside",   # 行は end の直前まで見え、fade_out_s（exit を含む）は end の前で終わる（lyrics.Line.fade）
        "lyrics": [{"layer": line.layer, "text": line.text, "start": line.start, "end": line.end,
                    "fade_in_s": line.style["fade_in_s"], "fade_out_s": line.style["fade_out_s"],
                    "box_px": line.box_px, "box": norm(line.box_px), "overflow": line.overflow} for line in ctx.lines],
        "clips": [{"path": c["path"], "start": c["start"], "end": c["end"]} for c in data["performer"]["clips"]],
        "seams": ctx.clips.seams(),
        "flashes": [f["t"] for f in data["flashes"]],
        "ui_regions": data["lyrics"]["ui_regions"],
    }
    finished = None if ctx.hooks is None else {"hooks": ctx.hooks.record}
    if data["source_schema"] == SCHEMA_V01:
        return {**record, "finished": finished} if finished else record
    clips = data["performer"]["clips"]
    fitted = bool(ctx.analysis)
    audio = data["audio"]
    record.update({
        "schema_version": "dance-timeline/0.2",
        "beats": None if data["beats"] is None else {"beats": data["beats"]["beats"], "downbeats": data["beats"]["downbeats"]},
        "clips": [{"path": c["path"], "start": c["start"], "end": c["end"], "kind": c["kind"], "transition_in": c["transition_in"],
                   "beat_exempt": c["beat_exempt"]} for c in clips],
        "seam_info": [{"t": t, "from": left, "to": right, "kind": clips[right]["transition_in"]["type"], "beat_exempt": clips[right]["beat_exempt"],
                       "align": clips[right]["align"]} for t, left, right in ctx.clips.seam_list()],
        "frames_fields": FRAME_FIELDS + (PLACEMENT_FIELDS if fitted else []),
        "frames": [_frame_row(ctx, timeline.frame_time(i, ctx.fps, start), fitted) for i in range(count)],
        "analysis": ctx.analysis,
        "layers": [{k: layer[k] for k in ("name", "z", "exclusive", "sung", "follow_camera")} for layer in data["lyrics"]["layers"]],
        "camera_seams": [{k: seam[k] for k in ("t", "span_s", "pre_s", "post_s", "zoom", "rotate_deg", "rotate_post_deg", "pivot", "blur")}
                         for seam in data["camera"]["seams"]],
        "accents": data["camera"]["accents"],
        "flash_info": [{k: f[k] for k in ("t", "strength", "decay_s", "mode", "beat_exempt", "align")} for f in data["flashes"]],
        "audio": None if audio is None else {"fit": audio["fit"], "end_s": audio["end_s"]},
        "finished": finished,
    })
    if data["cues"]:
        record["cues"] = data["cues"]       # 曲の出来事の時刻（名前 → 秒の並び）。0.3 の spec に cues があるときだけ
    for row, line in zip(record["lyrics"], ctx.lines, strict=True):
        row.update(sung=line.sung, reveal=line.style["reveal"], exclusive=line.style["exclusive"],
                   fade_in_s=max(line.style["fade_in_s"], line.style["enter"]["dur_s"] if line.style["enter"] else 0.0), fade_out_s=line.fall_s,
                   words=[{"text": word["text"], "t": word["t"], "row": word["row"], "box": norm(word["box_px"])} for word in line.words])
    return record
