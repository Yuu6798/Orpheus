"""fx-timeline の描画: 書き出しの大きさ、動画のショットの読み手、描画の文脈（Context）、記録（timeline.json）、plan の表、run。
mv_pipeline.fx.sequence から以前の名前で読める。cv2 は関数の中でだけ読む。"""
import hashlib
import json
import shutil
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..io import PipelineError, sha256
from . import sequence_audio, sequence_cues, sequence_effects
from . import spec as fxspec
from . import timeline as fxtimeline
from .clipread import KEEP_FRAMES, VideoFrames
from .sequence_plan import blend, burn_at, finish, plan_frame, shot_index, video_positions
from .sequence_spec import (
    KEEP_SHOTS,
    RECORD_SCHEMA,
    _overlap_tail,
    load_timeline,
    shot_name,
    shot_pulse,
)


def output_size(data, scale=1.0):
    """出力の (W, H) × scale を偶数に丸めたもの（fx render と同じ丸め）。"""
    if not 0 < scale <= 4:
        raise PipelineError(f"scale は 0 より大きく 4 以下にしてください: {scale}")
    even = lambda v: max(16, 2 * int(round(v * scale / 2)))  # noqa: E731
    return even(data["output"]["width"]), even(data["output"]["height"])


class VideoShot:
    """動画のショットの描き手。frame(local_t) は出力の大きさの uint8 RGB（fx の静止画と同じ道筋）。"""

    def __init__(self, timeline, index, size):
        from . import camera
        from . import look as fxlook
        from .assets import CROP_WARN_FRACTION, plate_geometry

        shot = timeline.data["shots"][index]
        video, loop = shot["video"], shot["video"]["loop"]
        keep = KEEP_FRAMES if loop is None else max(KEEP_FRAMES, loop["frames"][1] - loop["frames"][0] + 2)
        self.frames = VideoFrames(timeline.resolve(video["path"]), keep)
        self.video, self.size = video, size
        self.look = None if shot.get("look") is None else fxlook.prepare(shot["look"], size, timeline.data["output"]["fps"], timeline.resolve)
        self.fps = video["fps"] or self.frames.fps
        width, height = self.frames.width, self.frames.height
        length = shot["end"] - shot["start"]
        tail, kind = _overlap_tail(timeline.data["shots"], index)        # 次の xfade・burn の間も、このショットを描き続ける
        self.warnings, self.faces = [], shot["faces"]
        self.box, self.plate_size, cover = plate_geometry(shot["camera"], (width, height), size)
        if shot["camera"]["frame"] == "source":     # 動画の全体が板（fx-shot の camera.frame: source と同じ）
            if cover > 1:
                self.warnings.append(f"動画 {width}x{height} は、zoom 1 の視野（出力 {size[0]}x{size[1]} の縦横比）でも出力より小さく、"
                                     f"{cover:.2f} 倍に拡大されます")
        else:
            cut = 1.0 - (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])
            if cut > CROP_WARN_FRACTION:
                axis = "左右" if self.box[0] > 0 else "上下"
                self.warnings.append(f"動画 {width}x{height} は出力 {size[0]}x{size[1]} と縦横比が違うため、cover で中央に合わせて{axis}を計 {cut * 100:.1f}% 切りました")
        self.path = camera.CameraPath(shot["camera"], length + tail, size, self.box, plate=self.plate_size,   # 視野の確かめも、次の xfade・burn の間まで見る
                                      pulse=shot_pulse(timeline.data, index))
        last = self.frames.count - 1
        if loop is not None and loop["frames"][1] > last:
            self.close()
            raise PipelineError(f"fx timeline: shots[{index}].video.loop の終わり {loop['frames'][1]} が、動画の最後のコマ {last} を越えています")
        if loop is None:
            end = (video["offset_s"] + (length + tail) * video["speed"]) * self.fps
            if video.get("timing") == "timestamps":
                end *= self.frames.count / max(self.frames.seconds() * self.fps, 1e-9)
            # end は描画範囲に含まない。等尺なら最後のコマ番号 + 1 で、素材不足ではない。
            if end > self.frames.count + 1e-6:
                held = (last / self.fps - video["offset_s"]) / video["speed"]
                self.warnings.append(f"動画の最後のコマ {last} を越えて描くため、ショットの {max(held, 0.0):.2f} 秒から後は最後のコマのままです"
                                     + (f"（次のショットの {kind} の間も描く分を含む）" if tail else ""))
        if video.get("timing") != "timestamps" and not self.frames.steady():
            self.warnings.append("動画のコマの間隔が一定でない（可変フレームレート）ため、コマの番号 ÷ fps で引くと時刻がずれます"
                                 "（video.timing を timestamps にするか、mv fx clips の normalize_bt709 で一定の fps に揃えてください）")
        bounds = self.path.out_of_bounds()
        if bounds:
            self.warnings.append(bounds)

    def source_frame(self, local_t):
        """カメラの前の動画の 1 コマ（uint8 RGB、動画の大きさ）。"""
        mode = self.video.get("interpolate", "blend")
        if self.video.get("timing") == "timestamps":
            return self.frames.at(self.frames.position(self.video["offset_s"] + local_t * self.video["speed"]), mode)
        positions = video_positions(self.video, local_t, self.fps)
        if self.video["loop"] is None:
            return self.frames.at(positions[0][0], mode)
        total = None
        for pos, weight in positions:
            part = self.frames.at(pos, mode).astype(np.float32)
            total = part * weight if total is None else total + part * weight
        if total is None:
            raise PipelineError("ループ動画の参照先が空です。video.loop の範囲を確認してください")
        return np.clip(total, 0, 255).astype(np.uint8)

    def frame(self, local_t, deep=False):
        from . import camera
        from . import look as fxlook
        from .assets import _crop_resize
        from .color import to_srgb8, to_srgb_float, video_to_linear
        plate = _crop_resize(self.source_frame(local_t), self.box, self.plate_size or self.size)
        matrix = self.path.matrix(local_t, 1.0)
        # 補間が無いコマでは RGB8 の全階調が往復しても変わらない。復号キャッシュは渡さない。
        if camera.can_skip_warp(plate, matrix, self.size) and self.look is None:
            return plate.astype(np.float32) if deep else plate.copy()
        linear = camera.warp(video_to_linear(plate), matrix, self.size, self.path.border)
        if self.look is not None:
            return (fxlook.apply_float if deep else fxlook.apply)(self.look, linear, local_t)
        return to_srgb_float(linear) * np.float32(255) if deep else to_srgb8(linear)

    def close(self):
        self.frames.close()


class Context:
    """timeline を描く状態。ショットの描き手（fx の Context か VideoShot）は初めて使うときに作り、新しい順に KEEP_SHOTS 個まで持つ
    （spec が同じ spec のショットは共有する）。描き終えたら close() で動画の読み手を閉じる。"""

    effects, floating = None, False            # 0.3 の項目（使わない timeline の値）

    def __init__(self, timeline, scale=1.0, hooks=None):
        from . import look as fxlook
        from . import render
        self.timeline, self.data = timeline, timeline.data
        self.size = output_size(self.data, scale)
        self.fps = self.data["output"]["fps"]
        self.look = None if self.data["look"] is None else fxlook.prepare(self.data["look"], self.size, self.fps, timeline.resolve)
        self.effects = sequence_effects.prepare(self.data, self.size, timeline.features) if self.data.get("effects") else None
        self.floating = self.data.get("precision") == "float"       # ショットの画を 8 bit に丸めずにつなぐ
        self.warnings = list(timeline.warnings)
        self._render, self._contexts, self._notes = render, OrderedDict(), {}      # _notes: ショットの名前 → その描き手の注意
        self._pulsed = OrderedDict()           # 拍の脈があるとき、spec のショットごとの写し（camera だけ違い、素材は共有）
        self._burns = OrderedDict()            # burn の場（ショットの番号 → 出力の大きさの N）。設定と大きさだけで決まる作り置き
        self.hooks = hooks                     # fx/hooks.py の Hooks か None（--hooks を渡したときだけ）
        if hooks is not None:
            hooks.prepare(self)

    def shot(self, index):
        shot = self.data["shots"][index]
        if shot["kind"] == "spec" and self.data["pulse"] is not None:
            # 脈はショットの時刻で決まるので、同じ spec のショットも camera だけショットごとに分ける
            ctx = self._shared(index)          # 写しがあっても、共有する描き手を「新しく使った」にする
            if index in self._pulsed:
                self._pulsed.move_to_end(index)
                return self._pulsed[index]
            self._pulsed[index] = replace(ctx, path=ctx.path.with_pulse(shot_pulse(self.data, index)))
            while len(self._pulsed) > KEEP_SHOTS:
                self._pulsed.popitem(last=False)
            return self._pulsed[index]
        return self._shared(index)

    def _name(self, index):
        shot = self.data["shots"][index]
        return shot["spec"] if shot["kind"] == "spec" else f"video:{index}"

    def _shared(self, index):
        shot, name = self.data["shots"][index], self._name(index)
        if name in self._contexts:
            self._contexts.move_to_end(name)
            return self._contexts[name]
        if shot["kind"] == "spec":
            ctx = self._render.prepare(self.timeline.specs[index], size=self.size)
        else:
            ctx = VideoShot(self.timeline, index, self.size)
        if name not in self._notes:
            self._notes[name] = [f"{shot_name(shot)}: {w}" for w in ctx.warnings]
            self.warnings += self._notes[name]
        self._contexts[name] = ctx
        while len(self._contexts) > KEEP_SHOTS:
            gone, old = self._contexts.popitem(last=False)
            for copy in [i for i in self._pulsed if self._name(i) == gone]:       # 閉じる読み手を共有する写しも捨てる
                del self._pulsed[copy]
            old.close()
        return ctx

    def notes(self, indexes):
        """ショット（番号の列）の注意と、hooks が足した注意。timeline の注意とほかのショットの注意は含まない。"""
        names = dict.fromkeys(self._name(index) for index in indexes)
        known = {*self.timeline.warnings, *(w for notes in self._notes.values() for w in notes)}
        return [w for name in names for w in self._notes.get(name, [])] + [w for w in self.warnings if w not in known]

    def image(self, index, local, t=None, deep=False):
        """ショット index の、ショットの中の時刻 local の画（出力の大きさ）。hooks の shot が無ければ uint8 RGB、あれば
        それを掛けた float32 の表示の値（t は timeline の時刻。hooks に渡す）。deep なら 8 bit に丸めない float32。"""
        shot = self.data["shots"][index]
        if shot["kind"] == "video":
            image = self.shot(index).frame(local, deep)
        else:
            ctx = self.shot(index)
            if self.timeline.features is not None and sequence_audio.listens(ctx.spec.data):
                ctx = replace(ctx, signals=sequence_audio.signals(self.timeline.features, shot["start"] - shot["offset_s"]))
            image = self._render.frame(ctx, local, shot["variant"], deep=deep)
        if self.hooks is not None and self.hooks.has("shot"):
            image = self.hooks.shot(image.astype(np.float32), t, self.view(index, local))
        return image

    def view(self, index, local):
        """ショット index の、ショットの中の時刻 local の見え方（hooks の shot に渡す fx/view.py の View）。"""
        from .view import View
        shot, ctx = self.data["shots"][index], self.shot(index)
        if shot["kind"] == "video":
            return View(ctx.path, ctx.box, ctx.plate_size, self.size, local, index, "video", shot["video"]["path"],
                        features=self.timeline.features)
        return View(ctx.path, ctx.assets.box, ctx.assets.plate_size, self.size, local, index, "spec", shot["spec"],
                    ctx.assets.depth, features=self.timeline.features)

    def burn_field(self, index):
        """ショット index の burn の場（float32 (H, W)、0..1）。初めて使うときに作り、新しい順に KEEP_SHOTS 個まで持つ。"""
        if index in self._burns:
            self._burns.move_to_end(index)
            return self._burns[index]
        from . import burn as fxburn
        self._burns[index] = fxburn.field(self.data["shots"][index]["transition_in"], self.size)
        while len(self._burns) > KEEP_SHOTS:
            self._burns.popitem(last=False)
        return self._burns[index]

    def view_at(self, t):
        """timeline の時刻 t のショット（xfade・burn の間は入ってくるショット）の見え方。hooks の final で、つないだ後の画に掛ける
        演出（空の奥の色の深度など）に使う。"""
        index = shot_index(self.data, t)
        shot = self.data["shots"][index]
        return self.view(index, shot["offset_s"] + (t - shot["start"]))

    def audio_at(self, t):
        """timeline の秒 → 結び付けた音の bass・mid・high・rms・onset の辞書。"""
        from .sequence_audio import audio_at
        return audio_at(self.timeline.features, t)

    def frame(self, t, deep=False):
        """timeline の時刻 t の 1 コマ。uint8 RGB、deep なら 16 bit（uint16、0..65535。10 bit 以上の形式へ書くとき）。"""
        layers, dim, flash = plan_frame(self.data, t)
        if self.effects is not None or self.floating or "compositing" in self.data:
            return self._frame_03(t, deep)
        burning = burn_at(self.data, t)
        burn = None if burning is None else (burning[1], burning[2], self.burn_field(burning[0]))
        images = [(self.image(i, local, t, deep), weight) for i, local, weight in layers]
        cues = self.data.get("cues")
        active = cues and sequence_cues.active_at(cues, t)
        if (len(images) == 1 and dim == 1.0 and flash is None and self.hooks is None and not active
                and images[0][0].dtype == np.uint8
                and (self.look is None or (self.look.grade is None and self.look.grain is None and not self.look.color))):
            return _single_rgb8(images[0][0], self.look)
        image = blend(images, dim, flash, burn)
        del images   # 合成した後は各ショットの画を保持しない
        if active:
            image = sequence_cues.apply(image, active, t)
        if self.hooks is not None and self.hooks.has("final"):
            image = self.hooks.final(image, t, self)
        return finish(image, self.look, t, deep)

    def _joined(self, t, deep):
        """時刻 t の、つないだ画（表示の値の float32。効果・cues・look の前）。"""
        layers, dim, flash = plan_frame(self.data, t)
        burning = burn_at(self.data, t)
        burn = None if burning is None else (burning[1], burning[2], self.burn_field(burning[0]))
        return blend([(self.image(i, local, t, deep), weight) for i, local, weight in layers], dim, flash, burn,
                     self.data.get("compositing", "display"))

    def _frame_03(self, t, deep):
        """0.3 の項目（effects・precision・compositing）を使う timeline の 1 コマ。"""
        fine = deep or self.floating
        image = self._joined(t, fine)
        if self.effects is not None:
            image = sequence_effects.apply(self.effects, lambda before: self._joined(before, fine), image, t, self.size[0])
        active = self.data.get("cues") and sequence_cues.active_at(self.data["cues"], t)
        if active:
            image = sequence_cues.apply(image, active, t)
        if self.hooks is not None and self.hooks.has("final"):
            image = self.hooks.final(image, t, self)
        return finish(image, self.look, t, deep, rounded=self.floating or self.effects is not None)

    def faces_at(self, t):
        """時刻 t のショット（xfade・burn の間は入ってくるショット）の顔の枠を、camera で画面の正規化座標へ写したもの。
        [{box, role, estimated}]。画面の外に出た所は切り、全部外なら入れない。深度視差は入れない（実制作と同じ）。"""
        from . import camera
        index = shot_index(self.data, t)
        shot = self.data["shots"][index]
        faces = self.timeline.specs[index].data["faces"] if shot["kind"] == "spec" else shot["faces"]
        if not faces:
            return []
        local, path, out = shot["offset_s"] + (t - shot["start"]), self.shot(index).path, []
        boxes = [camera.screen_box(path, local, face["box"]) for face in faces]
        if self.data.get("cues"):
            boxes = sequence_cues.move_boxes(boxes, self.data["cues"], self.size, t)
        for face, box in zip(faces, boxes, strict=True):
            box = [min(max(v, 0.0), 1.0) for v in box]
            if box[2] > box[0] and box[3] > box[1]:
                out.append({"box": [round(v, 5) for v in box], "role": face["role"], "estimated": face["estimated"]})
        return out

    def close(self):
        for ctx in self._contexts.values():
            ctx.close()
        self._contexts.clear()
        self._pulsed.clear()
        self._burns.clear()


def _single_rgb8(rgb, look):
    """単独ショットで周辺減光以外の演出が無いとき。入力は変えず、独立した画面を返す。"""
    if look is None or look.vignette is None:
        return rgb.copy()
    # 0..255 の整数は float32 の ÷255 → ×255 で元の整数に戻る。ゲインは 0..1 なので
    # 結果は常に範囲内。チャネルごとの乗算と切り捨てで全画面の float32 作業領域を省く。
    out = np.empty(rgb.shape, dtype=np.uint8)
    for c in range(3):
        np.multiply(rgb[..., c], look.vignette[..., 0], dtype=np.float32, out=out[..., c], casting="unsafe")
    return out


def timeline_record(timeline, size, start=0.0, duration=None, frames=None):
    """mv gate check が読む timeline.json（dance-timeline/0.1 の形 + seam_info・flash_info・beats。字幕は無い）。切れ目はショットの頭、フラッシュは flash のつなぎ。
    interval は描いた区間（dance の記録と同じく、長さは頼まれた長さ）。"""
    data = timeline.data
    fps, total, shots = data["output"]["fps"], data["duration_s"], data["shots"]
    length = total - start if duration is None else duration
    count = fxtimeline.frame_count(length, fps) if frames is None else frames
    flashes = [shot for shot in shots if shot["transition_in"]["type"] == "flash"]
    beats = data["beats"]
    return {"schema_version": RECORD_SCHEMA, "size": list(size), "fps": fps, "duration_s": total,
            "interval": {"start": start, "duration": length, "frames": count}, "lyric_fade": "inside", "lyrics": [],
            "ui_regions": [], "beats": None if beats is None else {"beats": beats["beats"], "downbeats": beats["downbeats"]},
            "clips": [{"path": shot_name(shot), "start": shot["start"], "end": shot["end"], "kind": "fx-shot" if shot["kind"] == "spec" else "video",
                       "transition_in": shot["transition_in"], "beat_exempt": shot["beat_exempt"]} for shot in shots],
            "seams": [shot["start"] for shot in shots[1:]], "flashes": [shot["start"] for shot in flashes],
            "seam_info": [{"t": shot["start"], "from": index, "to": index + 1, "kind": shot["transition_in"]["type"],
                           "beat_exempt": shot["beat_exempt"], "align": shot["align"]} for index, shot in enumerate(shots[1:])],
            "flash_info": [{"t": shot["start"], "strength": shot["transition_in"]["strength"], "decay_s": 1 / shot["transition_in"]["rate"],
                            "window_s": shot["transition_in"]["window_s"], "mode": "lerp_display", "beat_exempt": shot["beat_exempt"],
                            "align": shot["align"]} for shot in flashes],
            **({"cues": sequence_cues.events(data["cues"], start, count, fps)} if "cues" in data else {}),
            **({"x_inspect_stills": data["x_inspect_stills"]} if "x_inspect_stills" in data else {})}


def _describe_video(video):
    loop = video["loop"]
    text = f"video ×{video['speed']:g}" + (f" {video['fps']:g}fps" if video["fps"] else "")
    if loop is None:
        return text + (f" +{video['offset_s']:g}s" if video["offset_s"] else "")
    # 「〜」は cp932 でも書ける（Windows でパイプやファイルへ出すときの既定の符号化。「–」は書けずに止まる）
    return text + f" loop {loop['frames'][0]}〜{loop['frames'][1]}" + (f" mix {loop['mix']:g}" if loop["mix"] > 0 else "")


def plan_text(path):
    """`mv fx timeline plan`: ショットとつなぎの表（秒・いちばん近い拍）。描かない。"""
    timeline = load_timeline(path)
    data = timeline.data
    beats = data["beats"]["beats"] if data["beats"] else None

    def beat_of(t):
        if beats is None:
            return "-"
        index = int(np.argmin(np.abs(np.asarray(beats) - t)))
        return f"{index}{t - beats[index]:+.3f}"

    out, pulse = data["output"], data["pulse"]
    lines = [f"# {timeline.source_schema}  {out['width']}x{out['height']} {out['fps']:g}fps {data['duration_s']:g} 秒  ショット {len(data['shots'])}"
             f"  look {'あり' if data['look'] else 'なし'}  音声 {data['audio']['path'] if data['audio'] else 'mix' if 'mix' in data else 'なし'}"]
    if "mix" in data:
        lines += [f"mix {t['id']}: {t['path']} {t['start_s']:g} 秒から" + (f" {t['gain_db']:+g} dB" if t["gain_db"] else "")
                  + (f"（{'・'.join(t['duck']['by'])} の間 {t['duck']['db']:g} dB）" if t["duck"] else "") for t in data["mix"]["tracks"]]
    if "effects" in data:
        lines.append("effects: " + "、".join([*(e["preset"] or e["id"] for e in data["effects"].get("emitters", [])),
                                             *(k for k in ("echo", "bloom") if k in data["effects"])]))
    if timeline.features is not None:
        ref = timeline.features.record
        lines.append(f"features: {ref['path']} {ref['fps']:g}fps {ref['frames']} コマ offset {ref['offset_s']:g} 秒")
    if pulse is not None:
        where = "全体" if pulse["sections"] is None else "、".join(f"{a:.3f}-{b:.3f}" for a, b in pulse["sections"])
        lines.append(f"拍の脈: zoom +{pulse['amount'] * 100:g}%（減り方 {pulse['decay']:g}/秒）  区間 {where}")
    lines += ["", f"{'#':<3} {'start':>8} {'end':>8} {'拍':>10}  {'つなぎ':<18} {'offset':>7}  ショット"]
    for index, shot in enumerate(data["shots"]):
        transition = shot["transition_in"]
        text = transition["type"] + (f" {transition['duration_s']:g}s" if "duration_s" in transition else "") \
            + (f" {transition['strength']:g}" if transition["type"] == "flash" else "")
        moved = f"  (snap {shot['requested']:.3f}→)" if shot["snap"] and shot["start"] != shot["requested"] else ""
        name = shot["spec"] if shot["kind"] == "spec" else f"{shot['video']['path']}（{_describe_video(shot['video'])}）"
        lines.append(f"{index:<3} {shot['start']:>8.3f} {shot['end']:>8.3f} {beat_of(shot['start']):>10}  {text:<18} "
                     f"{shot['offset_s']:>7.3f}  {name}{moved}")
    lines += [f"注意: {w}" for w in timeline.warnings]
    for c in data.get("cues", []):
        lines.append(f"cue {c['kind']}  {c['at']:g} 秒（f{sequence_cues.first_frame(c['at'], 0, out['fps'])}）から {c['duration_s']:g} 秒")
    return "\n".join(lines)


def _meter(say, total):
    began, every = time.monotonic(), max(1, round(total / 20))

    def report(done):
        if say is not None and (done % every == 0 or done == total):
            spent = time.monotonic() - began
            say(f"[fx timeline] {done}/{total} コマ 経過 {spent:.1f} 秒 残り約 {spent / done * (total - done):.1f} 秒")
    return report


def _shot_records(timeline):
    from . import assets as fxassets
    from . import spec_layers
    records = []
    for shot, sp in zip(timeline.data["shots"], timeline.specs, strict=True):
        if sp is None:
            records.append({"video": shot["video"]["path"], "sha256": sha256(timeline.resolve(shot["video"]["path"]))})
            continue
        record = {"spec": shot["spec"], "sha256": sp.sha256, "assets": {role: item["sha256"] for role, item in fxassets.describe(sp).items()}}
        if sp.data["overlays"]:
            record["overlays"] = spec_layers.describe(sp)
        records.append(record)
    return records


def _render_timeline_session(session, timeline, shots, payload, out, size, start, length, n_frames, fps, scale,
                             audio_path, mixed, effects, output, hooks, jobs, reuse_shots, has_faces, libraries, quiet, say, began):
    from .. import fx
    from . import mixdown, outputs, runs, segments, sequence_segments

    data = timeline.data
    total = data["duration_s"]
    run = session.run
    shutil.copyfile(timeline.path, run.dir / "fx_timeline.json")
    run.manifest.update(
        timeline={"file": "fx_timeline.json", "sha256": timeline.sha256,
                  "normalized_sha256": hashlib.sha256(fxspec.canonical_json(data).encode("utf-8")).hexdigest()},
        shots=shots, engine=runs.engine_record(fx, "fx"), libraries=libraries,
        interval={"start": start, "duration": length, "fps": fps, "frames": n_frames},
        output={"size": list(size), "scale": float(scale), "crf": data["output"]["crf"]},
        look="applied" if data["look"] else "absent", faces=None, hooks=None if effects is None else effects.record,
        variants={}, grid=None, warnings=[], **({"features": data["features"]} if "features" in data else {}))
    run.save()
    run.log(f"timeline start key={run.manifest['key']} shots={len(data['shots'])} start={start:g} duration={length:g} frames={n_frames} "
            f"size={size[0]}x{size[1]}" + (f" hooks={effects.record['path']}" if effects else ""))
    deep = output is not None and output.deep
    drawer = None
    if jobs not in (None, 1) or reuse_shots:
        common = {k: payload[k] for k in ("engine", "size", "scale", "libraries")}
        chunks, keys = sequence_segments.plan(timeline, shots, start, n_frames, {**common, "deep": deep, "hooks": payload.get("hooks")})
        opener = ("mv_pipeline.fx.sequence_segments", "open_source",
                  {"path": str(timeline.path), "digests": sequence_segments.digests_of(timeline), "scale": scale,
                   "hooks": None if hooks is None else str(hooks), "start": start, "faces": has_faces, "deep": deep})
        drawer = segments.Segments(opener, chunks, keys, size, out, f"timeline:{timeline.path.name}", jobs=jobs, reuse=reuse_shots, deep=deep,
                                   say=lambda message: say(f"[fx timeline] {message}"))
    ctx = Context(timeline, scale, effects) if drawer is None else None
    audio = None if audio_path is None else {"path": audio_path, "start": data["audio"]["offset_s"] + start, "duration": n_frames / fps}
    if mixed is not None:
        record = mixdown.render(mixed, timeline.resolve, run.dir / "mix.wav", total)
        audio = {"path": run.dir / "mix.wav", "start": start, "duration": n_frames / fps}
        run.manifest["mix"] = {**{k: v for k, v in record.items() if k != "path"}, "file": "mix.wav"}
        say(f"[fx timeline] mix {record['measured']['lufs']} LUFS / {record['measured']['true_peak_db']} dBTP")
    meter = _meter(None if quiet else say, n_frames)
    faces = [] if has_faces else None

    def frames(current_ctx):
        for i in range(n_frames):
            t = fxtimeline.frame_time(i, fps, start)
            yield current_ctx.frame(t, deep=deep)
            if faces is not None:          # mv gate check の faces（[{start, end, box, role, estimated}]、box は画面の正規化座標）
                faces.extend(sequence_segments.face_rows(current_ctx, t, fps))
            meter(i + 1)

    try:
        stream = frames(ctx) if drawer is None else segments.metered(drawer.frames(), meter)
        item, _ = outputs.write(run, "timeline", stream, size, fps, data["output"]["crf"], n_frames, audio, output)
    finally:
        if ctx is not None:
            ctx.close()
    _finalize_timeline_run(session, run, timeline, item, ctx, drawer, faces, size, start, length, n_frames, say, began)


def _finalize_timeline_run(session, run, timeline, item, ctx, drawer, faces, size, start, length, n_frames, say, began):
    checks = item["checks"]
    warnings = [] if ctx is None else list(ctx.warnings)
    if drawer is not None:
        warnings = [*timeline.warnings, *drawer.warnings]
        run.manifest["segments"] = drawer.report
        if faces is not None:
            faces = [row for rows in drawer.extra for row in rows]
    warnings += [f"mix: {w}" for w in run.manifest.get("mix", {}).get("warnings", [])]
    record = timeline_record(timeline, size, start, length, n_frames)
    if faces is not None:
        (run.dir / "faces.json").write_text(json.dumps(faces, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        run.manifest["faces"] = "faces.json"
    (run.dir / "timeline.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    run.manifest["warnings"] = warnings
    for warning in warnings:
        run.log(f"warning: {warning}")
    run.manifest["variants"]["timeline"] = {**item, "timeline_json": "timeline.json"}
    run.save()
    run.log(f"timeline: {checks['frames']} frames technical_pass={checks['pass']} {checks['failures']}")
    say(f"[fx timeline] {checks['frames']} フレーム（{item['render_seconds']:.1f} 秒）technical_pass={checks['pass']}")
    if not checks["pass"]:
        message = f"技術検査に失敗しました（{json.dumps(checks['failures'], ensure_ascii=False)[:800]}）。詳細: {run.dir / 'manifest.json'}"
        run.finish(False, message)
        raise PipelineError(message)
    session.succeed()
    run.log(f"timeline done in {time.monotonic() - began:.1f}s")


def render_run(path, out=None, start=0.0, duration=None, scale=1.0, force=False, progress=None, quiet=False, hooks=None, *,
               jobs=1, reuse_shots=False, encoding=None):
    """timeline.mp4 と timeline.json を run として出す（fx の run と同じ記録・再利用・構造検査）。hooks は演出の hooks のパス
    （fx/hooks.py。明示したときだけ実行する。sha256 が key と manifest に入る）。
    jobs・reuse_shots は segments.py（どちらも画素は変わらない）、encoding は書き出しの形式（encode_formats。書いたものだけ output より優先）。"""
    from .. import encode_formats
    from . import mixdown, render, runs
    from .codeprint import drawing
    from .hooks import Hooks

    began = time.monotonic()
    say = progress or (lambda message: None)
    timeline = load_timeline(path)
    data = timeline.data
    fps, total = data["output"]["fps"], data["duration_s"]
    start = float(start)
    length = total - start if duration is None else float(duration)
    if not start >= 0:
        raise PipelineError(f"--start は 0 以上にしてください: {start}")
    if not length > 0 or start + length > total + 1e-6:
        raise PipelineError(f"区間 {start:g}〜{start + length:g} 秒が timeline の長さ 0〜{total:g} 秒に収まりません")
    n_frames = fxtimeline.frame_count(length, fps)
    size = output_size(data, scale)
    shots = _shot_records(timeline)
    output = encode_formats.resolve({**{k: data["output"][k] for k in encode_formats.DEFAULT if k in data["output"]}, **(encoding or {})})
    audio_path = timeline.resolve(data["audio"]["path"]) if data["audio"] else None
    mixed = data.get("mix")
    voices = {} if mixed is None else mixdown.digests(mixed, timeline.resolve)
    if audio_path is not None and not audio_path.is_file():
        raise PipelineError(f"音声が見つかりません: {data['audio']['path']}")
    libraries = render.library_versions()
    effects = None if hooks is None else Hooks(hooks)
    payload = {"timeline": data, "shots": shots, "engine": drawing("timeline", hooks is not None), "audio": sha256(audio_path) if audio_path else None,
               "start": start, "duration": length, "frames": n_frames, "size": list(size), "scale": float(scale), "libraries": libraries}
    if effects is not None:
        payload["hooks"] = effects.record["sha256"]
    if output is not None:
        payload["encoding"] = output.record()
    if mixed is not None:
        payload["mix"] = voices
    if timeline.features is not None and audio_path is not None and payload["audio"] != timeline.features.record["source_sha256"]:
        raise PipelineError("fx timeline: features の検証後に元音源が変わりました")
    key = runs.content_key_for("timeline", payload)
    out = (Path(out) if out else timeline.base_dir / "fx_runs").resolve()
    has_faces = any((sp.data["faces"] if sp is not None else shot["faces"]) for shot, sp in zip(data["shots"], timeline.specs, strict=True))

    def has_record(run_dir, manifest):
        """再利用は、timeline.json（と、顔の枠を書いた run なら faces.json）が残っているときだけ。"""
        return (Path(run_dir) / "timeline.json").is_file() and (not manifest.get("faces") or (Path(run_dir) / manifest["faces"]).is_file())

    with runs.Session(out, key, "timeline", "render.log", say=say, tag="[fx timeline]", force=force, accept_reuse=has_record) as session:
        if session.reused:
            return _summary(session.reused_dir, session.reused, reused=True)
        _render_timeline_session(
            session, timeline, shots, payload, out, size, start, length, n_frames, fps, scale,
            audio_path, mixed, effects, output, hooks, jobs, reuse_shots, has_faces, libraries, quiet, say, began)
        run = session.run
    summary = _summary(run.dir, run.manifest, reused=False)
    summary["seconds"] = round(time.monotonic() - began, 1)
    return summary


def _summary(run_dir, manifest, reused):
    run_dir = Path(run_dir)
    item = manifest["variants"]["timeline"]
    return {"run_id": manifest["run_id"], "run_dir": str(run_dir), "reused": reused, "status": manifest["status"],
            "technical_pass": manifest["technical_pass"], "interval": manifest["interval"], "size": manifest["output"]["size"],
            "look": manifest.get("look"), "video": str(run_dir / item["path"]), "timeline": str(run_dir / item["timeline_json"]),
            "faces": str(run_dir / manifest["faces"]) if manifest.get("faces") else None, "hooks": manifest.get("hooks"),
            "warnings": manifest["warnings"]}
