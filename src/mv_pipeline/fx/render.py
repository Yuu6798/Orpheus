"""フレーム合成（純関数）と ffmpeg への書き出し。

    ctx = prepare(spec, scale=1.0)                  # 素材の前処理・層・光の形。描画サイズごとに 1 回
    img = frame(ctx, t, "both")                     # uint8 (H, W, 3) RGB。同じ ctx・t・版なら同じバイト列
    render_variant(ctx, "both", "out.mp4", start=0, duration=10)

t は**ショット時刻**（spec の時間軸。start 付きで描いても同じ t は同じ絵）。
版: base = カメラ + 深度視差のみ / layers = + plane と effects / light = + 局所光 / both = 全部。
spec に layers や lights が無ければその機能はどの版でも無効（版は残り、variant_notes に記録される）。
spec に look（色調整・周辺減光・粒状感）があれば、光とレイヤーの後の最終段で**全 4 版に同じものを**掛ける
（look.py）。look が無ければ従来の to_srgb8 の経路で、出力は従来とバイト単位で同じ。
spec に overlays（歌詞の連番・題字のカード）があれば、その時刻に見えるものを look の後・最後の 8 bit への丸めの前に
全 4 版に同じように重ねる（spec_layers.py。実制作と同じ順）。見えるものが無い時刻は、overlays の無い spec とバイト単位で同じ。

CLI や run 管理の担当者向け:
  - write_video(out, frames, size, fps, crf, n_frames, audio=None, log_path=None) は任意のフレーム列
    （グリッド合成など）を同じ書式（libx264 / bt709 / tv / yuv420p / AAC）で書く。失敗時に最終名の
    ファイルを作らない（一時名に書いて成功時だけ置き換える）。本体は cv2 を使わない encode.py にあり、ここからも同じ名前で使える。
  - ctx.warnings は spec と素材の注意（黙って切った割合など）。manifest に入れる。
  - library_versions() は manifest 用のライブラリ版。fx.fingerprint() とあわせて再現性の鍵にする。
"""
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image

from .. import media
from ..encode import FADE_IN_S, FADE_OUT_S, audio_filter, ffmpeg_command, partial_path, write_video  # noqa: F401  # （以前の置き場所）
from ..io import PipelineError
from . import VARIANTS, camera, layers, light, spec_layers, timeline
from . import look as fxlook
from .assets import Assets, load_assets, resolve_pivot
from .color import soft_add, to_srgb8, to_srgb_float
from .spec import Spec, scaled_size  # 以前の置き場所（dance の compose と同じもの）


@dataclass
class Context:
    spec: Spec
    size: tuple
    assets: Assets
    path: camera.CameraPath
    background: np.ndarray
    planes: list
    stack: list                      # z 昇順の Plane / Fog / Particles
    lights: list
    warnings: list = field(default_factory=list)
    hole: object = None              # 背景の穴埋め重み float32 (H, W)。plane が無ければ None
    look: object = None              # look.Look（周辺減光・粒状感は prepare で 1 回だけ作る）。spec に look が無ければ None
    depth_info: dict | None = None   # 深度視差の記録 {pivot, pivot_from, motion}（manifest 用）。深度が無ければ None
    overlays: list = field(default_factory=list)   # spec_layers.Layer の列（spec に overlays が無ければ空）

    @property
    def fps(self):
        return self.spec.data["output"]["fps"]

    @property
    def crf(self):
        return self.spec.data["output"]["crf"]

    @property
    def duration(self):
        return self.spec.data["duration_s"]

    @property
    def has_layers(self):
        return bool(self.stack)

    @property
    def has_lights(self):
        return bool(self.lights)

    def n_frames(self, duration=None, start=0.0):
        return timeline.frame_count(self.duration - start if duration is None else duration, self.fps)

    def audio_path(self):
        audio = self.spec.data["audio"]
        return self.spec.resolve(audio["path"]) if audio else None

    def variant_notes(self):
        """版ごとの {features: 有効な機能, empty: その機能が spec に無く base と同じ映像か}（manifest 用）。"""
        base = ["camera"] + (["depth_parallax"] if self.assets.depth is not None and self.path.has_depth_motion else [])
        base += ["look"] if self.look is not None else []     # look は全 4 版に同じものが掛かる
        base += ["overlays"] if self.overlays else []          # overlays も全 4 版に同じものを重ねる
        notes = {"base": {"features": base, "empty": False}}
        notes["layers"] = {"features": base + ["layers"], "empty": False} if self.has_layers \
            else {"features": base, "empty": True, "note": "spec に layers が無い（または plane/effects が空）ため base と同じ映像"}
        notes["light"] = {"features": base + ["light"], "empty": False} if self.has_lights \
            else {"features": base, "empty": True, "note": "spec に lights が無いため base と同じ映像"}
        both = base + (["layers"] if self.has_layers else []) + (["light"] if self.has_lights else [])
        notes["both"] = {"features": both, "empty": not (self.has_layers or self.has_lights)}
        return notes


def prepare(spec, scale=1.0, size=None):
    """spec から描画に必要な静的データをすべて作る（素材読み込み・背景の穴埋め・霧/火の粉・光の形）。"""
    size = tuple(size) if size else scaled_size(spec, scale)
    data = spec.data
    assets = load_assets(spec, size)
    pivot, pivot_from = resolve_pivot(data["camera"]["pivot"], assets)
    path = camera.CameraPath(data["camera"], data["duration_s"], size, assets.box, pivot, plate=assets.plate_size)
    warnings = list(spec.warnings) + list(assets.warnings)
    bounds = path.out_of_bounds()
    if bounds:
        warnings.append(bounds)
    items, planes, background, hole = [], [], assets.plate, None
    layer_spec = data["layers"]
    layered = bool(layer_spec and (layer_spec["planes"] or layer_spec["effects"]))
    depth_bounds = camera.depth_out_of_bounds(path, assets.depth, [1.0] + ([layer_spec["background"]["parallax"]] if layered else []))
    if depth_bounds:
        warnings.append(depth_bounds)
    depth_info = None if assets.depth is None else {"pivot": round(pivot, 6), "pivot_from": pivot_from,
                                                    "motion": path.has_depth_motion}
    if layered:
        for plane_spec in layer_spec["planes"]:
            if plane_spec.get("image"):
                prgb, alpha = assets.plane_images[plane_spec["id"]]
                if float(alpha.max()) < 0.01:
                    warnings.append(f"plane {plane_spec['id']!r} の画像 {plane_spec['image']!r} がほぼ透明です")
                planes.append(layers.make_image_plane(plane_spec, prgb, alpha))
            else:
                alpha = assets.masks[plane_spec["mask"]]
                if float(alpha.max()) < 0.01:
                    warnings.append(f"plane {plane_spec['id']!r} のマスク {plane_spec['mask']!r} がほぼ空です")
                planes.append(layers.make_plane(plane_spec, alpha, assets.plate))
        bg = layer_spec["background"]
        background, hole = layers.build_background(assets.plate_u8, assets.plate, [p.alpha for p in planes],
                                                   bg["inpaint_px"], size[0] / 1920.0, external_bg=assets.background)
        items = list(planes)
        for effect in layer_spec["effects"]:
            maker = layers.make_fog if effect["type"] == "fog" else layers.make_particles
            items.append(maker(effect, data["seed"], size))
        items.sort(key=lambda item: item.z)  # 安定ソート: 同じ z は plane → effects の宣言順
    lights = light.prepare(data, assets, size, planes) if data["lights"] else []
    for lt in lights:
        if not lt.receivers and lt.glow_w is None:
            warnings.append(f"light {lt.id!r} は receivers も emitter も無く、何も描きません")
    look = fxlook.prepare(data["look"], size, data["output"]["fps"]) if data["look"] is not None else None
    overlays = spec_layers.prepare(spec, size)
    return Context(spec, size, assets, path, background, planes, items, lights, warnings, hole, look, depth_info, overlays)


def frame(ctx, t, variant, deep=False):
    """時刻 t・版 variant の 1 フレームを uint8 (H, W, 3) RGB で返す。ctx は変更しない。
    deep=True なら 8 bit に丸める前の表示の値（float32 の 0..255）を返す（10 bit 以上の形式と、float のままの合成に使う）。"""
    if variant not in VARIANTS:
        raise PipelineError(f"描画の種類（variant）に {variant!r} は使えません。{', '.join(VARIANTS)} から選んでください。")
    use_layers = ctx.has_layers and variant in ("layers", "both")
    active = light.levels(ctx.lights, t) if ctx.has_lights and variant in ("light", "both") else []
    linear = _layered(ctx, t, active) if use_layers else _flat(ctx, t, active)
    visible = spec_layers.at(ctx.overlays, t) if ctx.overlays else []
    if visible:
        # look があれば切り捨ての前の float に重ねてから切り捨てる（実制作と同じ順）。無ければ to_srgb8 の値に重ねて四捨五入する
        # （書き出した版に mv overlay で重ねるのと同じ値）。重ねの外の画素は、どちらも overlays の無い絵と同じ値になる
        scale = min(ctx.size) / 1080.0
        if ctx.look is not None:
            display = spec_layers.composite(fxlook.apply_float(ctx.look, linear, t), visible, scale)
            return np.clip(display, 0, 255) if deep else np.clip(display, 0, 255).astype(np.uint8)
        if deep:
            return np.clip(spec_layers.composite(to_srgb_float(linear) * np.float32(255), visible, scale), 0, 255)
        display = spec_layers.composite(to_srgb8(linear).astype(np.float32), visible, scale)
        return np.clip(display + 0.5, 0, 255).astype(np.uint8)
    if ctx.look is not None:      # linear は ctx.assets.plate そのものでありうる（静止カメラ）。look は新しい配列を返す
        return fxlook.apply_float(ctx.look, linear, t) if deep else fxlook.apply(ctx.look, linear, t)
    return to_srgb_float(linear) * np.float32(255) if deep else to_srgb8(linear)


def _flat(ctx, t, active):
    image = ctx.assets.plate
    if active:
        add, roi = light.compose(active, image, ctx.size, None, "all")
        if add is not None:
            image = soft_add(image, add, roi)
    # camera.plate: full（frame: source だけ。lights とは一緒に使えない）は、縮める写しを面積平均で縮めてから写す
    warp = camera.warp_fine if ctx.spec.data["camera"].get("plate") == "full" else camera.warp_with_depth
    return warp(image, ctx.path.matrix(t, 1.0), ctx.size, ctx.assets.depth, ctx.path.depth_motion(t))


def _layered(ctx, t, active):
    size, path, plate = ctx.size, ctx.path, ctx.assets.plate
    background, plate_lit, hosted, lit_add, lit_roi = ctx.background, None, {}, None, None
    if active:
        plane_masks = {p.mask_id for p in ctx.planes if p.mask_id is not None}
        for lt, _ in active:
            hosted.setdefault(lt.host, set()).add(lt.id)
        add, roi = light.compose(active, background, size, set(ctx.assets.masks) - plane_masks, hosted.get(None, set()))
        if add is not None:
            background = soft_add(background, add, roi)
        lit_add, lit_roi = light.compose(active, plate, size, None, None)
        if lit_add is not None:
            plate_lit = soft_add(plate, lit_add, lit_roi)
    spec_bg = ctx.spec.data["layers"]["background"]
    out = camera.warp_with_depth(background, path.matrix(t, spec_bg["parallax"]), size, ctx.assets.depth, path.depth_motion(t))
    for item in ctx.stack:
        if isinstance(item, layers.Plane):
            lit_for_plane = plate_lit if item.mask_id is not None else None
            glow = None
            if item.id in hosted:
                if item.mask_id is None:
                    # 独立画像は、その画像自身の乗算済み RGB に光点を足す。基準画像の受光は使わない。
                    glow = light.hosted_glow(active, item.premult[..., :3], size, hosted[item.id])
                else:
                    glow = light.hosted_glow(active, plate, size, hosted[item.id], lit_add, lit_roi, plate_lit)
            color, alpha = layers.plane_layer(item, path, t, size, lit_for_plane, glow)
            out = layers.over(out, color, alpha)
        elif isinstance(item, layers.Fog):
            color, alpha = layers.fog_layer(item, path, t, size)
            out = layers.over(out, color, alpha)
        else:
            out = layers.draw_particles(out, item, path, t, size)
    return out


# ---- 書き出し ---------------------------------------------------------------

def audio_for(ctx, start, n_frames):
    """write_video の audio 引数。offset_s + start から n_frames 分（= n/fps 秒）を切る。音声なしなら None。"""
    path = ctx.audio_path()
    if path is None:
        return None
    if not path.is_file():
        raise PipelineError(f"音声が見つかりません: {ctx.spec.data['audio']['path']}")
    return {"path": path, "start": ctx.spec.data["audio"]["offset_s"] + start, "duration": n_frames / ctx.fps}


def variant_frames(ctx, variant, start=0.0, duration=None, progress=None, deep=False):
    """1 つの版の区間 [start, start+duration) のコマを順に返す。deep なら 8 bit に丸める前の表示の値（float32 の 0..255）。"""
    n = ctx.n_frames(duration, start)
    for i in range(n):
        yield frame(ctx, timeline.frame_time(i, ctx.fps, start), variant, deep=deep)
        if progress:
            progress(i + 1, n)


def render_variant(ctx, variant, out_path, start=0.0, duration=None, log_path=None, with_audio=True, progress=None):
    """1 つの版を区間 [start, start+duration) で MP4 に書く。progress(i, n) は 1 フレームごとに呼ばれる。"""
    n = ctx.n_frames(duration, start)
    audio = audio_for(ctx, start, n) if with_audio else None
    result = write_video(out_path, variant_frames(ctx, variant, start, duration, progress), ctx.size, ctx.fps, ctx.crf, n, audio, log_path)
    return {**result, "variant": variant, "start": start, "fps": ctx.fps, "size": list(ctx.size), "audio": audio is not None}


def save_png(image, path):
    """frame() の結果を PNG に保存する（確認用）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def library_versions():
    """manifest 用のライブラリ版（python・numpy・opencv・Pillow・ffmpeg）。"""
    try:
        first = subprocess.run([media.ffmpeg(), "-version"], capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        first = "unknown"
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "pillow": PIL.__version__, "ffmpeg": first}
